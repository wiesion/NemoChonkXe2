// Multi-session scheduler load test: a main agent with a long prompt plus K subagents with short
// prompts arriving staggered, all served by one Scheduler (continuous batching, chunked prefill,
// admission against the KV pool, preemption by recompute).
//
// nemo_loadtest --model DIR [--gpus 2] [--sessions 16] [--ctx 32768] [--kv-gb 0 (auto)]
//               [--main-file FILE] [--main-gen 256] [--subagents 8] [--sub-gen 200] [--stagger-ms 300]
#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "engine/engine.hpp"
#include "serve/scheduler.hpp"
#include "tokenizer/tekken.hpp"

int main(int argc, char** argv) {
    std::string model, main_file, effort = "low";
    bool main_last = false;
    int n_gpus = 2, main_gen = 256, subs = 8, sub_gen = 200, stagger = 300, show = 3;
    nemo::EngineOptions opt;
    opt.sessions = 16;
    opt.ctx = 32768;
    opt.mtp = 0;
    opt.expert_profile = "build/expert-profile.bin";  // expert placement by usage (1 GPU / partial coverage)
    nemo::SchedOptions so;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--gpus") n_gpus = std::stoi(next());
        else if (a == "--vram-gb") opt.vram_gb = std::stod(next());
        else if (a == "--pcie-share") so.pcie_share = std::stod(next());
        else if (a == "--split") opt.split = std::stoi(next());
        else if (a == "--mtp-cache-frac") opt.mtp_cache_frac = std::stod(next());
        else if (a == "--swap-gb") so.swap_gb = std::stod(next());
        else if (a == "--swap-min") so.swap_min_tokens = std::stoi(next());
        else if (a == "--static-cache") opt.static_cache = true;
        else if (a == "--ssd-ram-gb") opt.ssd_ram_gb = std::stod(next()), opt.mtp = 0, so.mtp = false;
        else if (a == "--no-mtp") opt.mtp = 0, so.mtp = false;
        else if (a == "--mtp") opt.mtp = std::stoi(next()), so.mtp_min_coverage = 0;
        else if (a == "--sessions") opt.sessions = std::stoi(next());
        else if (a == "--ctx") opt.ctx = std::stoi(next());
        else if (a == "--kv-gb") opt.kv_gb = std::stod(next());
        else if (a == "--main-file") main_file = next();
        else if (a == "--main-gen") main_gen = std::stoi(next());
        else if (a == "--subagents") subs = std::stoi(next());
        else if (a == "--sub-gen") sub_gen = std::stoi(next());
        else if (a == "--stagger-ms") stagger = std::stoi(next());
        else if (a == "--chunk-busy") so.chunk_busy = std::stoi(next());
        else if (a == "--max-prefills") so.max_prefills = std::stoi(next());
        else if (a == "--chunk-idle") so.chunk_idle = std::stoi(next());
        else if (a == "--headroom") so.headroom_tokens = std::stoi(next());
        else if (a == "--main-last") main_last = true;
        else if (a == "--no-pipeline") so.pipeline = false;
        else if (a == "--show") show = std::stoi(next());
        else if (a == "--effort") effort = next();
        else throw std::runtime_error("unknown option " + a);
    }
    if (model.empty()) throw std::runtime_error("--model required");
    try {
        nemo::TekkenTokenizer tok(model + "/tekken.json");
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
        std::vector<sycl::device> gpus;
        for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        if (int(gpus.size()) < n_gpus) throw std::runtime_error("not enough Level Zero GPUs");
        gpus.resize(size_t(n_gpus));
        sycl::context ctx(gpus);
        std::vector<std::unique_ptr<sycl::queue>> qs;
        std::vector<sycl::queue*> qp;
        for (auto& d : gpus) {
            qs.push_back(std::make_unique<sycl::queue>(ctx, d, sycl::property::queue::in_order{}));
            qp.push_back(qs.back().get());
        }
        nemo::Engine eng(qp, model, opt);
        std::fprintf(stderr, "KV pool: %d pages x 64 tokens = %d tokens (%d session slots, ctx %d)\n", eng.kv_pages_total(),
                     eng.kv_pages_total() * 64, opt.sessions, opt.ctx);

        struct Out {
            std::string name, text;
            nemo::GenResult res;
            bool done = false;
            std::chrono::steady_clock::time_point last{};
            double max_gap = 0;  // longest pause between two tokens (ms)
        };
        const int N = 1 + subs;
        std::vector<Out> outs(static_cast<size_t>(N));
        std::mutex mu;
        std::atomic<int> done{0};
        nemo::Scheduler sch(eng, so);
        sch.start();
        static const char* tasks[] = {
            "List five practical tips for writing unit tests in C++.", "Summarize the causes of the French Revolution in a paragraph.",
            "Write a haiku about GPUs.", "Explain what a hash map is to a beginner.", "Give a recipe for a quick tomato soup.",
            "What are the pros and cons of microservices?", "Translate 'good morning, how are you?' into French, German and Spanish.",
            "Explain the difference between TCP and UDP.", "Write a limerick about a cat who codes.", "How does public-key cryptography work?",
            "Suggest names for a bakery.", "Explain recursion with an example in Python.", "What is the boiling point of water at altitude, and why?",
            "Describe the water cycle.", "Give three arguments for learning Rust.", "What is a Fourier transform, intuitively?"};
        auto make = [&](int i, std::vector<int32_t> prompt, int gen, int prio, const std::string& name) {
            outs[size_t(i)].name = name;
            nemo::GenRequest g;
            g.prompt = std::move(prompt);
            g.max_tokens = gen;
            g.priority = prio;
            g.stop_tokens = {tok.eos()};
            g.on_token = [&, i](int32_t t) {
                Out& o = outs[size_t(i)];
                o.text += tok.token_bytes(t);
                const auto now = std::chrono::steady_clock::now();
                if (o.last.time_since_epoch().count()) o.max_gap = std::max(o.max_gap, std::chrono::duration<double, std::milli>(now - o.last).count());
                o.last = now;
            };
            g.on_done = [&, i](const nemo::GenResult& r) {
                std::lock_guard<std::mutex> lk(mu);
                outs[size_t(i)].res = r;
                outs[size_t(i)].done = true;
                ++done;
            };
            return g;
        };
        std::string main_text = "Summarize this text in a few sentences.";
        if (!main_file.empty()) {
            std::ifstream f(main_file);
            std::stringstream ss;
            ss << f.rdbuf();
            main_text = ss.str();
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!main_last) sch.submit(make(0, chat(main_text), main_gen, 1, "main"));
        for (int s = 0; s < subs; ++s) {
            if (s || !main_last) std::this_thread::sleep_for(std::chrono::milliseconds(stagger));
            sch.submit(make(1 + s, chat(tasks[s % 16]), sub_gen, 0, "sub" + std::to_string(s)));
        }
        if (main_last) {  // long prompt arriving while the subagents decode
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            sch.submit(make(0, chat(main_text), main_gen, 1, "main"));
        }
        while (done.load() < N) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        sch.stop();
        const auto st = sch.stats();
        if (st.swaps) std::printf("swaps: %lld of %lld preemptions to host memory\n", (long long)st.swaps, (long long)st.preemptions);
        if (st.spec_rounds) std::printf("mtp: %lld rounds, %lld/%lld drafts accepted (%.1f tokens per round)\n", (long long)st.spec_rounds, (long long)st.spec_accepted, (long long)st.spec_drafted, 1.0 + double(st.spec_accepted) / double(st.spec_rounds));
        long gen = 0;
        std::printf("%-6s %7s %6s %9s %10s %8s %8s %s\n", "req", "prompt", "gen", "ttft ms", "dec tok/s", "max gap", "preempt", "finish");
        for (auto& o : outs) {
            gen += o.res.completion_tokens;
            const double tps = o.res.decode_ms > 0 ? (o.res.completion_tokens - 1) * 1000.0 / o.res.decode_ms : 0;
            std::printf("%-6s %7d %6d %9.0f %10.1f %8.0f %8d %s\n", o.name.c_str(), o.res.prompt_tokens, o.res.completion_tokens, o.res.ttft_ms,
                        tps, o.max_gap, o.res.preemptions, o.res.finish.c_str());
        }
        std::printf("total: %ld generated tokens in %.2f s = %.1f tok/s aggregate; %ld decode rounds (%.1f rows avg), %ld prefill chunks "
                    "(%ld tokens), %ld preemptions\n",
                    gen, wall, gen / wall, long(st.decode_rounds), st.decode_rounds ? double(st.decode_tokens) / st.decode_rounds : 0.0,
                    long(st.prefill_chunks), long(st.prefill_tokens), long(st.preemptions));
        for (int i = 0; i < std::min(show, N); ++i) {
            std::string t = outs[size_t(i)].text.substr(0, 240);
            for (auto& c : t)
                if (c == '\n') c = ' ';
            std::printf("--- %s: %s\n", outs[size_t(i)].name.c_str(), t.c_str());
        }
        std::hash<std::string> h;
        for (auto& o : outs) std::printf("[hash] %s %016zx\n", o.name.c_str(), h(o.text));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
