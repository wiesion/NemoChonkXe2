// Greedy text generation with the Phase 3 single-GPU engine.
//   nemo_run --model DIR [--prompt TEXT] [--n 64] [--ctx 8192] [--gpus 1|2] [--split B] [--cache-gb auto]
//            [--effort low|high|max] [--raw] [--alias-cache (benchmark only)]
//            [--topk-dump]   (print the top-5 logits after the prompt)
//            [--no-prefill | --prefill-chunk N] (token-by-token prompt / batched chunk size, default 1024)
//            [--no-graph]    (eager submission instead of per-token SYCL graphs)
//            [--bf16]        (BF16 dense weights instead of the default W8 repack; parity baseline)
//            [--fp8-ref]     (calibration: emulate the reference's FP8 weight+activation path, BF16 elsewhere)
//            [--parity-ref FILE] (write per-step logits if FILE is missing, else teacher-force and compare)
//            [--expert-profile FILE | --no-expert-profile] (usage profile for cache placement, default build/expert-profile.bin)
//            [--image PATH]...  (image input(s) before the prompt text, repeatable; loads the vision tower)
//            [--mtp D | --no-mtp] (MTP speculative decoding, max depth D (adaptive), default 3 with W8 + batched prefill)
//            [--tp]          (2 GPUs tensor-parallel decode instead of the layer split; no MTP/vision/batched prefill yet)
//            [--sessions N]  (multi-session benchmark: N different prompts prefilled, then decoded together in batched
//                             steps; with --parity-ref every session runs that prompt teacher-forced and each row is compared)
#include <sycl/sycl.hpp>

#include <algorithm>
#include <numeric>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine.hpp"
#include "kernels/spills.hpp"
#include "tokenizer/tekken.hpp"

int main(int argc, char** argv) {
    std::string model, prompt = "Write one sentence about the sea.", effort = "low";
    int n_gen = 64, n_gpus = 1;
    bool raw = false, topk_dump = false, mtp_set = false, chunk_set = false, no_pipeline = false;
    std::string parity_ref, dump_ids;
    std::vector<std::string> image_paths;  // write (if missing) or compare against (if present) per-step logits
    nemo::EngineOptions opt;
    opt.expert_profile = "build/expert-profile.bin";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--n") n_gen = std::stoi(next());
        else if (a == "--full-vram") opt.full_vram = true;
        else if (a == "--ssd-ram-gb") opt.ssd_ram_gb = std::stod(next());
        else if (a == "--static-cache") opt.static_cache = true;
        else if (a == "--ctx") opt.ctx = std::stoi(next());
        else if (a == "--cache-gb") opt.cache_gb = std::stod(next());
        else if (a == "--effort") effort = next();
        else if (a == "--raw") raw = true;
        else if (a == "--dump-ids") dump_ids = next();
        else if (a == "--image") { image_paths.push_back(next()); opt.vision = true; }
        else if (a == "--vision") opt.vision = true;
        else if (a == "--vision-w8") opt.vision_w8 = true;
        else if (a == "--alias-cache") opt.alias_cache = true;
        else if (a == "--gpus") n_gpus = std::stoi(next());
        else if (a == "--vram-gb") opt.vram_gb = std::stod(next());
        else if (a == "--mtp-cache-frac") opt.mtp_cache_frac = std::stod(next());
        else if (a == "--tp") { opt.tp = true; n_gpus = 2; }
        else if (a == "--sessions") opt.sessions = std::stoi(next());
        else if (a == "--no-pipeline") no_pipeline = true;
        else if (a == "--w8") opt.w8 = true;
        else if (a == "--bf16") opt.w8 = false;
        else if (a == "--no-graph") opt.graphs = false;
        else if (a == "--no-prefill") opt.prefill_chunk = 0;
        else if (a == "--prefill-chunk") { opt.prefill_chunk = std::stoi(next()); chunk_set = true; }
        else if (a == "--expert-profile") opt.expert_profile = next();
        else if (a == "--no-expert-profile") opt.expert_profile.clear();
        else if (a == "--fp8-ref") { opt.fp8_ref = true; opt.w8 = false; }
        else if (a == "--profile") opt.profile = true;
        else if (a == "--mtp") { opt.mtp = std::stoi(next()); mtp_set = true; }
        else if (a == "--no-mtp") { opt.mtp = 0; mtp_set = true; }
        else if (a == "--spills") {
            sycl::queue q{sycl::gpu_selector_v};
            return nemo::kernels::report_spills(q, true) ? 1 : 0;
        }
        else if (a == "--parity-ref") parity_ref = next();
        else if (a == "--split") opt.split = std::stoi(next());
        else if (a == "--topk-dump") topk_dump = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    // One GPU stages its uncached experts over PCIe per chunk: bigger chunks amortize the copies.
    if (!chunk_set && n_gpus == 1 && opt.prefill_chunk > 0) opt.prefill_chunk = 2048;
    if (opt.tp || opt.sessions > 1) mtp_set = true, opt.mtp = 0;
    if (!mtp_set) opt.mtp = (opt.w8 && !opt.fp8_ref && opt.prefill_chunk > 0 && parity_ref.empty()) ? 3 : 0;
    try {
        nemo::TekkenTokenizer tok(model + "/tekken.json");
        std::vector<int32_t> ids;
        std::vector<nemo::vision::ImageInput> images;
        if (raw) {
            ids.push_back(tok.bos());
            auto t = tok.encode(prompt);
            ids.insert(ids.end(), t.begin(), t.end());
        } else {
            // <s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]prompt[/INST]
            ids.push_back(tok.bos());
            ids.push_back(tok.special_id("[MODEL_SETTINGS]"));
            auto s = tok.encode("{\"reasoning_effort\": \"" + effort + "\"}");
            ids.insert(ids.end(), s.begin(), s.end());
            ids.push_back(tok.special_id("[/MODEL_SETTINGS]"));
            ids.push_back(tok.special_id("[INST]"));
            for (const auto& path : image_paths) {  // per image: [IMG] x w + [IMG_BREAK] per row, the last break -> [IMG_END]
                const auto cfg = nemo::load_model_config(model + "/params.json");
                images.push_back(nemo::vision::load_image(path, cfg.vision_max_image, cfg.vision_patch, cfg.vision_merge));
                const auto& image = images.back();
                for (int r = 0; r < image.h_tok; ++r) {
                    for (int c = 0; c < image.w_tok; ++c) ids.push_back(cfg.image_token_id);
                    ids.push_back(r + 1 < image.h_tok ? cfg.image_break_token_id : cfg.image_end_token_id);
                }
                std::fprintf(stderr, "image: %s -> %dx%d px, %dx%d tokens\n", path.c_str(), image.width, image.height, image.w_tok,
                             image.h_tok);
            }
            auto p = tok.encode(prompt);
            ids.insert(ids.end(), p.begin(), p.end());
            ids.push_back(tok.special_id("[/INST]"));
        }
        std::fprintf(stderr, "prompt: %zu tokens\n", ids.size());
        if (!dump_ids.empty()) {  // for offline references (tools/llama_ref)
            FILE* f = std::fopen(dump_ids.c_str(), "wb");
            if (!f || std::fwrite(ids.data(), 4, ids.size(), f) != ids.size()) throw std::runtime_error("cannot write " + dump_ids);
            std::fclose(f);
            std::fprintf(stderr, "wrote prompt ids to %s\n", dump_ids.c_str());
            return 0;
        }

        std::vector<sycl::device> gpus;
        for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        if (int(gpus.size()) < n_gpus) throw std::runtime_error("not enough Level Zero GPUs");
        gpus.resize(size_t(n_gpus));
        sycl::context ctx(gpus);
        std::vector<std::unique_ptr<sycl::queue>> qs;
        std::vector<sycl::queue*> qp;
        for (auto& d : gpus) {
            if (opt.profile)
                qs.push_back(std::make_unique<sycl::queue>(
                    ctx, d, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}));
            else
                qs.push_back(std::make_unique<sycl::queue>(ctx, d, sycl::property::queue::in_order{}));
            qp.push_back(qs.back().get());
            std::fprintf(stderr, "GPU%zu: %s\n", qp.size() - 1, d.get_info<sycl::info::device::name>().c_str());
        }
        nemo::Engine eng(qp, model, opt);
        auto report_cache = [&]() {
            const double hr = eng.save_expert_profile();
            if (eng.expert_cache_coverage() < 1.0)
                std::fprintf(stderr, "[cache] trunk expert-cache hit rate during decode %.1f%% (coverage %.1f%%, %ld dynamic swaps)%s%s\n",
                             100.0 * hr, 100.0 * eng.expert_cache_coverage(), eng.cache_swaps(),
                             opt.expert_profile.empty() ? "" : "; profile updated: ", opt.expert_profile.c_str());
            if (const std::string r = eng.cpu_miss_report(); !r.empty()) std::fprintf(stderr, "%s\n", r.c_str());
        };

        if (opt.sessions > 1) {
            const int S = opt.sessions;
            const int V = eng.config().vocab;
            auto chat = [&](const std::string& p) {
                std::vector<int32_t> v{tok.bos(), tok.special_id("[MODEL_SETTINGS]")};
                auto st = tok.encode("{\"reasoning_effort\": \"" + effort + "\"}");
                v.insert(v.end(), st.begin(), st.end());
                v.push_back(tok.special_id("[/MODEL_SETTINGS]"));
                v.push_back(tok.special_id("[INST]"));
                auto pt = tok.encode(p);
                v.insert(v.end(), pt.begin(), pt.end());
                v.push_back(tok.special_id("[/INST]"));
                return v;
            };
            static const char* topics[] = {"a lighthouse keeper", "a robot learning to paint", "the first city on Mars",
                                           "a forgotten library", "a chess match against time", "a river that flows uphill",
                                           "an old clockmaker", "a submarine crew", "a dragon who hates gold", "a night train",
                                           "a mountain village", "a lost satellite", "a jazz musician", "a desert oasis",
                                           "a time-traveling cat", "a glass forest"};
            std::vector<int> sess(S);
            std::vector<int32_t> cur(S);
            std::vector<std::string> text(S);
            const auto tp0 = std::chrono::steady_clock::now();
            size_t ptoks = 0;
            for (int s2 = 0; s2 < S; ++s2) {
                sess[size_t(s2)] = s2;
                eng.select_session(s2);
                const auto v = parity_ref.empty() ? chat(std::string("Write a short story about ") + topics[s2 % 16] + ".") : ids;
                ptoks += v.size();
                cur[size_t(s2)] = eng.prefill(v);
            }
            eng.select_session(0);
            const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            std::fprintf(stderr, "sessions: %d, prefill %zu tokens in %.0f ms\n", S, ptoks, pre_ms);
            if (!parity_ref.empty()) {  // teacher-forced: every row fed the reference token, compared per row
                FILE* f = std::fopen(parity_ref.c_str(), "rb");
                int32_t steps = 0, vv = 0;
                if (!f || std::fread(&steps, 4, 1, f) != 1 || std::fread(&vv, 4, 1, f) != 1 || vv != V) throw std::runtime_error("bad parity file");
                std::vector<float> ref(static_cast<size_t>(V)), lg;
                std::vector<int32_t> rtoks(static_cast<size_t>(steps));
                std::vector<std::vector<float>> refs;
                for (int s3 = 0; s3 < steps; ++s3) {
                    if (std::fread(&rtoks[size_t(s3)], 4, 1, f) != 1 || std::fread(ref.data(), 4, size_t(V), f) != size_t(V)) throw std::runtime_error("truncated");
                    refs.push_back(ref);
                }
                std::fclose(f);
                // step 0 = prefill logits (single-session path); steps >= 1 come from batched decode rows
                std::vector<double> kl(size_t(S), 0), klmax(size_t(S), 0);
                std::vector<int> agree(size_t(S), 0);
                auto klf = [&](const std::vector<float>& r, const std::vector<float>& m) {
                    double mr = -1e30, mm2 = -1e30, zr = 0, zm = 0, k2 = 0;
                    for (int i = 0; i < V; ++i) mr = std::max(mr, double(r[size_t(i)])), mm2 = std::max(mm2, double(m[size_t(i)]));
                    for (int i = 0; i < V; ++i) zr += std::exp(r[size_t(i)] - mr), zm += std::exp(m[size_t(i)] - mm2);
                    for (int i = 0; i < V; ++i) {
                        const double lp = r[size_t(i)] - mr - std::log(zr), lq = m[size_t(i)] - mm2 - std::log(zm), pp = std::exp(lp);
                        if (pp > 1e-12) k2 += pp * (lp - lq);
                    }
                    return k2;
                };
                for (int s3 = 1; s3 < steps; ++s3) {
                    std::vector<int32_t> feed(size_t(S), rtoks[size_t(s3 - 1)]);
                    const auto nx = eng.decode_batch(sess, feed);
                    for (int r = 0; r < S; ++r) {
                        eng.batch_logits(r, lg);
                        const double k2 = klf(refs[size_t(s3)], lg);
                        kl[size_t(r)] += k2;
                        klmax[size_t(r)] = std::max(klmax[size_t(r)], k2);
                        agree[size_t(r)] += nx[size_t(r)] == rtoks[size_t(s3)];
                    }
                }
                for (int r = 0; r < S; ++r)
                    std::printf("[parity] session %d: %d batched steps: top-1 %.1f%%, KL mean %.2e max %.2e\n", r, steps - 1,
                                100.0 * agree[size_t(r)] / (steps - 1), kl[size_t(r)] / (steps - 1), klmax[size_t(r)]);
                return 0;
            }
            eng.clear_profile();
            std::vector<double> ms;
            const bool pipe = n_gpus == 2 && S >= 2 && !no_pipeline && !opt.profile;
            if (pipe) {  // two micro-batches in flight: GPU0 runs one while GPU1 runs the other
                const int h = S / 2;
                std::vector<int> sa(sess.begin(), sess.begin() + h), sb(sess.begin() + h, sess.end());
                std::vector<int32_t> ca(cur.begin(), cur.begin() + h), cb(cur.begin() + h, cur.end());
                auto emit = [&](const std::vector<int>& ss, const std::vector<int32_t>& cc) {
                    for (size_t i = 0; i < ss.size(); ++i) text[size_t(ss[i])] += tok.token_bytes(cc[i]);
                };
                emit(sa, ca);
                emit(sb, cb);
                eng.mb_submit(0, sa, ca);
                eng.mb_submit(1, sb, cb);
                auto last = std::chrono::steady_clock::now();
                for (int g = 0; g < n_gen; ++g) {
                    ca = eng.mb_wait(0);
                    if (g + 1 < n_gen) eng.mb_submit(0, sa, ca);
                    cb = eng.mb_wait(1);
                    if (g + 1 < n_gen) eng.mb_submit(1, sb, cb);
                    if (g + 1 < n_gen) emit(sa, ca), emit(sb, cb);
                    const auto now = std::chrono::steady_clock::now();
                    ms.push_back(std::chrono::duration<double, std::milli>(now - last).count());
                    last = now;
                }
            } else {
                for (int g = 0; g < n_gen; ++g) {
                    for (int s2 = 0; s2 < S; ++s2) text[size_t(s2)] += tok.token_bytes(cur[size_t(s2)]);
                    const auto a = std::chrono::steady_clock::now();
                    cur = eng.decode_batch(sess, cur);
                    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
                }
            }
            std::vector<double> sorted = ms;
            std::sort(sorted.begin(), sorted.end());
            const double med = sorted[sorted.size() / 2];
            const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
            for (int s2 = 0; s2 < std::min(S, 4); ++s2)
                std::printf("--- session %d: %s\n", s2, text[size_t(s2)].substr(0, 300).c_str());
            std::printf("batched decode%s: %d sessions x %d steps: median %.2f ms/step (mean %.2f) -> aggregate %.1f tok/s, per session %.1f tok/s\n",
                        pipe ? " (2-GPU pipelined micro-batches)" : "", S, n_gen, med, mean, S * 1000.0 / mean, 1000.0 / mean);
            if (opt.profile) eng.print_profile();
            return 0;
        }

        if (!parity_ref.empty()) {
            // Reference file: int32 steps, int32 vocab, then per step: int32 token, float logits[vocab].
            // Step 0 = logits after the prompt; step s>0 = logits after feeding token s-1 of the reference.
            const int V = eng.config().vocab;
            FILE* f = std::fopen(parity_ref.c_str(), "rb");
            std::vector<float> logits;
            if (!f) {
                f = std::fopen(parity_ref.c_str(), "wb");
                if (!f) throw std::runtime_error("cannot write " + parity_ref);
                int32_t steps = n_gen, vv = V;
                std::fwrite(&steps, 4, 1, f);
                std::fwrite(&vv, 4, 1, f);
                int32_t next = 0;
                for (size_t i = 0; i + 1 < ids.size(); ++i) eng.step(ids[i]);
                next = eng.step(ids.back(), &logits);
                for (int s2 = 0; s2 < n_gen; ++s2) {
                    std::fwrite(&next, 4, 1, f);
                    std::fwrite(logits.data(), 4, size_t(V), f);
                    const std::string piece = tok.token_bytes(next);
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    if (s2 + 1 < n_gen) next = eng.step(next, &logits);
                }
                std::fclose(f);
                std::printf("\n[parity] wrote %d reference steps to %s\n", n_gen, parity_ref.c_str());
                return 0;
            }
            int32_t steps = 0, vv = 0;
            if (std::fread(&steps, 4, 1, f) != 1 || std::fread(&vv, 4, 1, f) != 1 || vv != V) throw std::runtime_error("bad parity file");
            std::vector<float> ref(static_cast<size_t>(V));
            int32_t mine = eng.prefill(ids, &logits);
            int agree = 0, top5 = 0;
            double kl_sum = 0, kl_max = 0;
            for (int s2 = 0; s2 < steps; ++s2) {
                int32_t rtok = 0;
                if (std::fread(&rtok, 4, 1, f) != 1 || std::fread(ref.data(), 4, size_t(V), f) != size_t(V))
                    throw std::runtime_error("truncated parity file");
                // KL(ref || mine) over softmax distributions (T = 1)
                double mr = -1e30, mm = -1e30;
                for (int i = 0; i < V; ++i) {
                    mr = std::max(mr, double(ref[i]));
                    mm = std::max(mm, double(logits[i]));
                }
                double zr = 0, zm = 0;
                for (int i = 0; i < V; ++i) {
                    zr += std::exp(ref[i] - mr);
                    zm += std::exp(logits[i] - mm);
                }
                double kl = 0;
                for (int i = 0; i < V; ++i) {
                    const double lp = ref[i] - mr - std::log(zr), lq = logits[i] - mm - std::log(zm);
                    const double p = std::exp(lp);
                    if (p > 1e-12) kl += p * (lp - lq);
                }
                kl_sum += kl;
                kl_max = std::max(kl_max, kl);
                agree += (mine == rtok);
                int rank = 0;
                for (int i = 0; i < V; ++i) rank += logits[i] > logits[rtok];
                top5 += rank < 5;
                if (s2 + 1 < steps) mine = eng.step(rtok, &logits);  // teacher forcing
            }
            std::fclose(f);
            std::printf("[parity] %d steps vs %s: top-1 agreement %.1f%% (%d/%d), ref token in my top-5 %.1f%%, KL mean %.2e max %.2e\n",
                        steps, parity_ref.c_str(), 100.0 * agree / steps, agree, steps, 100.0 * top5 / steps, kl_sum / steps, kl_max);
            return 0;
        }

        for (const auto& image : images) {
            double vms = 0;
            const int rows = eng.encode_image(image, &vms);
            std::fprintf(stderr, "vision: %d image tokens (%d patches) encoded in %.1f ms\n", rows, rows * 4, vms);
        }
        const auto t0 = std::chrono::steady_clock::now();
        int32_t next = 0;
        std::vector<float> logits;
        next = eng.prefill(ids, topk_dump ? &logits : nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double pre_s = std::chrono::duration<double>(t1 - t0).count();
        std::fprintf(stderr, "prefill: %zu tokens in %.1f ms = %.2f ms/token (%.0f tok/s)\n", ids.size(), pre_s * 1e3,
                     pre_s * 1e3 / ids.size(), ids.size() / pre_s);
        if (topk_dump) {
            std::vector<int> idx(logits.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = int(i);
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
            for (int i = 0; i < 5; ++i)
                std::fprintf(stderr, "  top%d id %6d logit %8.4f '%s'\n", i + 1, idx[i], logits[idx[i]],
                             tok.token_bytes(idx[i]).c_str());
        }
        std::vector<double> step_ms;
        std::string out;
        bool use_mtp = opt.mtp > 0;
        if (use_mtp && !mtp_set && eng.expert_cache_coverage() < 0.999) {
            // misses would be read once per verified token over PCIe: speculation loses there
            std::fprintf(stderr, "[mtp] expert cache coverage %.1f%% < 100%%: speculative decoding off (force with --mtp D)\n",
                         100.0 * eng.expert_cache_coverage());
            use_mtp = false;
        }
        if (use_mtp) {  // speculative decoding with the MTP head
            int produced = 0;
            const auto a = std::chrono::steady_clock::now();
            bool done = false;
            while (!done && produced < n_gen) {
                if (next == tok.eos()) break;
                const std::string piece = tok.token_bytes(next);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                ++produced;
                if (produced >= n_gen) break;
                auto toks = eng.spec_round(next);
                for (size_t i = 0; i + 1 < toks.size(); ++i) {
                    if (toks[i] == tok.eos() || produced >= n_gen) { done = true; break; }
                    const std::string p2 = tok.token_bytes(toks[i]);
                    std::fwrite(p2.data(), 1, p2.size(), stdout);
                    ++produced;
                }
                next = toks.back();
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
            const auto& st = eng.spec_stats();
            std::printf("\n");
            std::fprintf(stderr, "decode (MTP depth %d): %d tokens in %.1f ms = %.2f ms/token (%.1f tok/s); %ld rounds, "
                                 "accepted %.1f%% of drafts, %.2f tokens/round, draft %.2f ms + verify %.2f ms per round\n",
                         opt.mtp, produced, ms, ms / produced, 1e3 * produced / ms, st.rounds,
                         st.drafted ? 100.0 * st.accepted / st.drafted : 0.0, st.rounds ? double(st.emitted) / st.rounds : 0.0,
                         st.rounds ? st.ms_draft / st.rounds : 0.0, st.rounds ? st.ms_verify / st.rounds : 0.0);
            std::fprintf(stderr, "  rounds by depth: 1:%ld 2:%ld 3:%ld\n", st.depth_hist[0], st.depth_hist[1], st.depth_hist[2]);
            eng.print_profile();
            report_cache();
            return 0;
        }
        for (int g = 0; g < n_gen; ++g) {
            if (next == tok.eos()) break;
            const std::string piece = tok.token_bytes(next);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            const auto a = std::chrono::steady_clock::now();
            next = eng.step(next);
            step_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::printf("\n");
        if (!step_ms.empty()) {
            std::vector<double> s = step_ms;
            std::sort(s.begin(), s.end());
            const double mean = std::accumulate(s.begin(), s.end(), 0.0) / double(s.size());
            std::fprintf(stderr, "decode: %zu tokens, median %.2f ms/token (%.1f tok/s), mean %.2f ms (%.1f tok/s), min %.2f ms\n", s.size(),
                         s[s.size() / 2], 1e3 / s[s.size() / 2], mean, 1e3 / mean, s.front());
        }
        eng.print_profile();
        report_cache();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
