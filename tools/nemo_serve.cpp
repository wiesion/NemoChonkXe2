// nemo_serve: OpenAI-compatible multi-session server (one process, C++ only).
//
//   /v1/chat/completions  (SSE streaming, tools / tool_calls, reasoning_effort, reasoning_content,
//                          images as base64 data URLs, json_schema response format)
//   /v1/completions       (raw text prompt)
//   /v1/models, /health
// Sampling: temperature (default 1.0), top_p, min_p (default 0.005), top_k, seed, stop strings,
// max_tokens / max_completion_tokens. Prefix caching: finished sessions stay resident, so the
// next turn of an agent only prefills its new tokens (usage.prompt_tokens_details.cached_tokens).
//
// nemo_serve --model DIR [--host 127.0.0.1] [--port 8000] [--gpus N (default: all, up to 4)] [--sessions 16]
//            [--ctx 131072] [--kv-gb (default: 1/8 of all VRAM)] [--vram-gb N] [--mtp D | --no-mtp] [--no-vision] [--served-name NAME]
//            [--no-prefix-cache] [--prefix-cache-gb 4] [--max-prefills 8] [--prefill-budget N] [--swap-gb 8] [--static-cache] [--full-vram] [--ssd-ram-gb G] [--vision-w8] [--threads N]
// Prefix cache: finished sessions stay resident (exact state at the end of their history), and a
// shared tree of KV pages + GDP checkpoints (pinned host memory, --prefix-cache-gb) lets any request
// fork from a cached prefix: the previous turn of an agent, or the system prompt + tools its
// sibling subagents share. GET /stats shows hit counts.
// Determinism: a request's tokens do not depend on what it is batched with. Below 100% expert-cache
// coverage the dynamic cache moves experts between the GPU and the CPU path (slightly different
// numerics), so a seed reproduces its output exactly only at 100% coverage or with --static-cache.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "../third_party/httplib.h"
#include "engine/engine.hpp"
#include "model/config.hpp"
#include "serve/chat.hpp"
#include "serve/scheduler.hpp"
#include "tokenizer/tekken.hpp"

using nemo::chat::ojson;

namespace {

std::string rand_id(int n, bool alnum_only = false) {
    static thread_local std::mt19937_64 g(std::random_device{}());
    static const char* hex = "0123456789abcdef";
    static const char* an = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s;
    for (int i = 0; i < n; ++i) s += alnum_only ? an[g() % 62] : hex[g() % 16];
    return s;
}

std::vector<uint8_t> b64decode(const std::string& in) {
    static int T[256];
    static bool init = false;
    if (!init) {
        for (int& t : T) t = -1;
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[uint8_t(a[i])] = i;
        T[uint8_t('-')] = 62;
        T[uint8_t('_')] = 63;
        init = true;
    }
    std::vector<uint8_t> out;
    int val = 0, bits = -8;
    for (unsigned char c : in) {
        if (T[c] < 0) continue;  // padding, whitespace
        val = (val << 6) + T[c];
        bits += 6;
        if (bits >= 0) {
            out.push_back(uint8_t((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Per-request channel between the scheduler thread (producer) and the HTTP thread.
struct Channel {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> toks;
    bool done = false;
    nemo::GenResult res;
};

struct Server {
    nemo::TekkenTokenizer* tok = nullptr;
    nemo::ModelConfig cfg;
    nemo::Scheduler* sch = nullptr;
    std::string name;
    int ctx = 0;
    bool vision = false;
    long created = 0;

    void fill_sampling(const ojson& b, nemo::GenRequest& g) const {
        auto num = [&](const char* k, double d) { return b.contains(k) && b[k].is_number() ? b[k].get<double>() : d; };
        g.sample.temperature = float(num("temperature", 1.0));
        g.sample.top_p = float(num("top_p", 1.0));
        g.sample.min_p = float(num("min_p", 0.005));
        g.sample.top_k = int(num("top_k", 0));
        if (g.sample.temperature < 0 || g.sample.top_p <= 0 || g.sample.top_p > 1 || g.sample.min_p < 0 || g.sample.min_p > 1)
            throw BadRequest("invalid sampling parameters");
        if (b.contains("seed") && b["seed"].is_number_integer()) {
            g.sample.has_seed = true;
            g.sample.seed = b["seed"].get<int64_t>();
        }
        if (b.contains("n") && b["n"].is_number() && b["n"].get<int>() != 1) throw BadRequest("only n = 1 is supported");
    }

    static std::vector<std::string> stops_of(const ojson& b) {
        std::vector<std::string> st;
        if (b.contains("stop")) {
            if (b["stop"].is_string()) st.push_back(b["stop"].get<std::string>());
            else if (b["stop"].is_array())
                for (auto& x : b["stop"])
                    if (x.is_string() && !x.get<std::string>().empty()) st.push_back(x.get<std::string>());
        }
        return st;
    }

    int max_tokens_of(const ojson& b, int prompt, int dflt) const {
        int mt = dflt;
        if (b.contains("max_completion_tokens") && b["max_completion_tokens"].is_number()) mt = b["max_completion_tokens"].get<int>();
        else if (b.contains("max_tokens") && b["max_tokens"].is_number()) mt = b["max_tokens"].get<int>();
        if (mt <= 0) throw BadRequest("max_tokens must be positive");
        if (prompt + 1 > ctx) throw BadRequest("prompt (" + std::to_string(prompt) + " tokens) exceeds the context (" + std::to_string(ctx) + ")");
        return std::min(mt, ctx - prompt);
    }

    // Renders the chat request into prompt tokens (images expanded) and the request.
    nemo::GenRequest chat_request(const ojson& b) const {
        if (!b.contains("messages")) throw BadRequest("missing messages");
        ojson tools = b.contains("tools") ? b["tools"] : ojson();
        if (b.contains("tool_choice") && b["tool_choice"].is_string() && b["tool_choice"].get<std::string>() == "none") tools = ojson();
        const std::string effort = b.contains("reasoning_effort") && b["reasoning_effort"].is_string() ? b["reasoning_effort"].get<std::string>() : "high";
        ojson schema;
        if (b.contains("response_format") && b["response_format"].is_object()) {
            const auto& rf = b["response_format"];
            if (rf.value("type", "") == "json_schema" && rf.contains("json_schema")) {
                const auto& js = rf["json_schema"];
                schema = js.contains("schema") ? js["schema"] : js;
            }
        }
        nemo::chat::Rendered rd;
        try {
            rd = nemo::chat::render(*tok, b["messages"], tools, effort, schema);
        } catch (const std::invalid_argument& e) {
            throw BadRequest(e.what());
        }
        nemo::GenRequest g;
        if (!rd.image_urls.empty() && !vision) throw BadRequest("image input needs the vision tower (server started with --no-vision)");
        // expand each [IMG] placeholder into the image's token grid
        size_t prev = 0;
        for (size_t i = 0; i < rd.image_urls.size(); ++i) {
            const std::string& url = rd.image_urls[i];
            const size_t comma = url.find(',');
            if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.find(";base64") > comma)
                throw BadRequest("only base64 data URLs are supported for images");
            const auto bytes = b64decode(url.substr(comma + 1));
            nemo::vision::ImageInput im;
            try {
                im = nemo::vision::load_image_memory(bytes.data(), bytes.size(), cfg.vision_max_image, cfg.vision_patch, cfg.vision_merge);
            } catch (const std::exception& e) {
                throw BadRequest(e.what());
            }
            g.prompt.insert(g.prompt.end(), rd.tokens.begin() + long(prev), rd.tokens.begin() + long(rd.image_pos[i]));
            for (int r = 0; r < im.h_tok; ++r) {
                for (int c = 0; c < im.w_tok; ++c) g.prompt.push_back(cfg.image_token_id);
                g.prompt.push_back(r + 1 < im.h_tok ? cfg.image_break_token_id : cfg.image_end_token_id);
            }
            g.images_end = int(g.prompt.size());
            g.images.push_back(std::move(im));
            prev = rd.image_pos[i] + 1;
        }
        g.prompt.insert(g.prompt.end(), rd.tokens.begin() + long(prev), rd.tokens.end());
        fill_sampling(b, g);
        g.max_tokens = max_tokens_of(b, int(g.prompt.size()), ctx);
        g.stop_tokens = {tok->eos()};
        {  // end of the system prompt + tools: subagents sharing them fork from a checkpoint there
            const int32_t ms = tok->special_id("[MODEL_SETTINGS]"), inst = tok->special_id("[INST]");
            for (size_t i = 0; i < g.prompt.size(); ++i)
                if (g.prompt[i] == ms || g.prompt[i] == inst) {
                    g.prefix_hint = int(i);
                    break;
                }
        }
        if (b.contains("priority") && b["priority"].is_number_integer()) g.priority = b["priority"].get<int>();
        return g;
    }

    static ojson usage(const nemo::GenResult& r) {
        ojson u;
        u["prompt_tokens"] = r.prompt_tokens;
        u["completion_tokens"] = r.completion_tokens;
        u["total_tokens"] = r.prompt_tokens + r.completion_tokens;
        u["prompt_tokens_details"] = {{"cached_tokens", r.cached_tokens}};
        return u;
    }
};

// Streams a request's tokens: text deltas (UTF-8 complete), stop strings with hold-back.
struct Generation {
    Server& S;
    std::shared_ptr<Channel> ch;
    uint64_t id = 0;
    nemo::chat::OutputParser parser;
    std::vector<std::string> stops;
    size_t hold = 0;
    std::string content, reasoning;  // full texts
    size_t content_sent = 0, reasoning_sent = 0;
    bool stopped = false, finished = false;
    std::string finish;
    nemo::GenResult res;

    Generation(Server& s, std::vector<std::string> st) : S(s), ch(std::make_shared<Channel>()), parser(*s.tok), stops(std::move(st)) {
        for (auto& x : stops) hold = std::max(hold, x.size());
    }
    uint64_t start(nemo::GenRequest g) {
        auto c = ch;
        g.on_token = [c](int32_t t) {
            std::lock_guard<std::mutex> lk(c->mu);
            c->toks.push_back(t);
            c->cv.notify_all();
        };
        g.on_done = [c](const nemo::GenResult& r) {
            std::fprintf(stderr, "[req] prompt %d cached %d gen %d ttft %.0f ms decode %.1f tok/s finish %s\n", r.prompt_tokens, r.cached_tokens,
                         r.completion_tokens, r.ttft_ms, r.decode_ms > 0 ? 1000.0 * (r.completion_tokens - 1) / r.decode_ms : 0.0, r.finish.c_str());
            std::lock_guard<std::mutex> lk(c->mu);
            c->res = r;
            c->done = true;
            c->cv.notify_all();
        };
        id = S.sch->submit(std::move(g));
        return id;
    }
    // Waits for progress; returns the new (reasoning, content) deltas. Sets finished at the end.
    std::pair<std::string, std::string> poll(int timeout_ms) {
        std::deque<int32_t> got;
        bool done = false;
        {
            std::unique_lock<std::mutex> lk(ch->mu);
            ch->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !ch->toks.empty() || ch->done; });
            got.swap(ch->toks);
            done = ch->done;
            if (done) res = ch->res;
        }
        for (int32_t t : got) {
            if (stopped) break;
            auto d = parser.push(t);
            reasoning += d.reasoning;
            content += d.content;
            check_stop();
        }
        if (done && !stopped) {
            auto d = parser.flush();
            reasoning += d.reasoning;
            content += d.content;
            check_stop();
        }
        if (done) {
            finished = true;
            if (stopped) finish = "stop";
            else if (res.finish == "length") finish = "length";
            else if (res.finish == "stop") finish = parser.tool_calls().empty() ? "stop" : "tool_calls";
            else if (res.finish.rfind("error", 0) == 0) finish = "error";
            else finish = res.finish;
        }
        std::string dr = reasoning.substr(reasoning_sent);
        reasoning_sent = reasoning.size();
        size_t upto = content.size();
        if (!finished && hold > 0) upto = upto > hold - 1 ? upto - (hold - 1) : 0;
        if (upto < content_sent) upto = content_sent;
        upto = content_sent + nemo::chat::utf8_complete(content.substr(content_sent, upto - content_sent));
        std::string dc = content.substr(content_sent, upto - content_sent);
        content_sent = upto;
        return {dr, dc};
    }
    void check_stop() {
        if (stopped || stops.empty()) return;
        const size_t from = content_sent > hold ? content_sent - hold : 0;
        size_t best = std::string::npos;
        for (auto& s : stops) {
            const size_t p = content.find(s, from);
            if (p != std::string::npos) best = std::min(best, p);
        }
        if (best != std::string::npos) {
            content.resize(best);
            stopped = true;
            S.sch->cancel(id);
        }
    }
    void abort() {
        if (!finished) S.sch->cancel(id);
    }
};

std::string sse(const ojson& j) { return "data: " + j.dump(-1, ' ', false, ojson::error_handler_t::replace) + "\n\n"; }

void json_reply(httplib::Response& res, int status, const ojson& j) {
    res.status = status;
    res.set_content(j.dump(-1, ' ', false, ojson::error_handler_t::replace), "application/json");
}

void error_reply(httplib::Response& res, int status, const std::string& msg, const char* type = "invalid_request_error") {
    json_reply(res, status, {{"error", {{"message", msg}, {"type", type}, {"code", status}}}});
}

ojson tool_calls_json(const std::vector<nemo::chat::OutputParser::ToolCall>& calls, bool with_index) {
    ojson arr = ojson::array();
    for (size_t i = 0; i < calls.size(); ++i) {
        ojson c;
        if (with_index) c["index"] = int(i);
        c["id"] = rand_id(9, true);
        c["type"] = "function";
        c["function"] = {{"name", calls[i].name}, {"arguments", calls[i].arguments}};
        arr.push_back(c);
    }
    return arr;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, host = "127.0.0.1", name = "NemoChonk-Nano-95B-A7B-Preview";
    int port = 8000, n_gpus = 0, threads = 0;  // 0 = every Level Zero GPU
    bool kv_set = false;
    nemo::EngineOptions opt;
    opt.sessions = 16;
    opt.ctx = 131072;
    opt.mtp = -1;  // auto: MTP for a session decoding alone when the GPUs cache ~all experts (>= 56 GB VRAM)
    opt.vision = true;
    opt.expert_profile = "build/expert-profile.bin";
    nemo::SchedOptions so;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "--model") model = next();
            else if (a == "--host") host = next();
            else if (a == "--port") port = std::stoi(next());
            else if (a == "--gpus") n_gpus = std::stoi(next());
            else if (a == "--sessions") opt.sessions = std::stoi(next());
            else if (a == "--ctx") opt.ctx = std::stoi(next());
            else if (a == "--kv-gb") opt.kv_gb = std::stod(next()), kv_set = true;
            else if (a == "--no-vision") opt.vision = false;
            else if (a == "--vram-gb") opt.vram_gb = std::stod(next());
            else if (a == "--split") opt.split = std::stoi(next());
            else if (a == "--mtp-cache-frac") opt.mtp_cache_frac = std::stod(next());
            else if (a == "--no-mtp") opt.mtp = 0, so.mtp = false;
            else if (a == "--mtp") opt.mtp = std::stoi(next()), so.mtp_min_coverage = 0;
            else if (a == "--served-name") name = next();
            else if (a == "--no-prefix-cache") so.prefix_cache = false;
            else if (a == "--prefix-cache-gb") so.prefix_gb = std::stod(next());
            else if (a == "--max-prefills") so.max_prefills = std::stoi(next());
            else if (a == "--prefill-budget") so.chunk_busy = std::stoi(next());
            else if (a == "--pcie-share") so.pcie_share = std::stod(next());
            else if (a == "--threads") threads = std::stoi(next());
            else if (a == "--expert-profile") opt.expert_profile = next();
            else if (a == "--swap-gb") so.swap_gb = std::stod(next());
            else if (a == "--full-vram") opt.full_vram = true;
            else if (a == "--vision-w8") opt.vision_w8 = true;
            else if (a == "--ssd-ram-gb") opt.ssd_ram_gb = std::stod(next());
            else if (a == "--static-cache") opt.static_cache = true;
            else throw std::runtime_error("unknown option " + a);
        }
        if (model.empty()) throw std::runtime_error("--model required");

        nemo::TekkenTokenizer tok(model + "/tekken.json");
        std::vector<sycl::device> gpus;
        for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        if (gpus.empty()) throw std::runtime_error("no Level Zero GPU found");
        if (n_gpus <= 0) n_gpus = int(std::min<size_t>(gpus.size(), 4));
        if (int(gpus.size()) < n_gpus) throw std::runtime_error("not enough Level Zero GPUs");
        gpus.resize(size_t(n_gpus));
        if (!kv_set) {  // KV pool = 1/8 of the VRAM of all GPUs (2x B70: 8.5 GB = 1.5M tokens; B50: 2 GB)
            double vram = 0;
            for (auto& d : gpus) {
                double t = double(d.get_info<sycl::info::device::global_mem_size>());
                if (opt.vram_gb > 0) t = std::min(t, opt.vram_gb * 1e9);
                vram += t;
            }
            opt.kv_gb = std::clamp(vram / 8.0 / 1e9, 1.0, 16.0);
        }
        if (opt.ssd_ram_gb > 0) opt.mtp = 0, so.mtp = false;
        if (opt.mtp < 0) {  // measured: +35% single-session decode at ~92-100% coverage, nothing at 1x B70 (34%)
            double vram = 0;
            for (auto& d : gpus) {
                double t = double(d.get_info<sycl::info::device::global_mem_size>());
                if (opt.vram_gb > 0) t = std::min(t, opt.vram_gb * 1e9);
                vram += t;
            }
            opt.mtp = vram >= 56e9 ? 3 : 0;
            if (!opt.mtp) so.mtp = false;
        }
        {  // a session never needs more context than the pool holds (FP8 KV: ~5.2 KB per token, + MTP layer)
            const long pool_tokens = long(opt.kv_gb * 1e9 / 5900.0);
            if (opt.ctx > pool_tokens) opt.ctx = int(std::max(4096L, pool_tokens / 64 * 64));
        }
        sycl::context ctx(gpus);
        std::vector<std::unique_ptr<sycl::queue>> qs;
        std::vector<sycl::queue*> qp;
        for (auto& d : gpus) {
            qs.push_back(std::make_unique<sycl::queue>(ctx, d, sycl::property::queue::in_order{}));
            qp.push_back(qs.back().get());
        }
        nemo::Engine eng(qp, model, opt);
        nemo::Scheduler sch(eng, so);
        Server S;
        S.tok = &tok;
        S.cfg = eng.config();
        S.sch = &sch;
        S.name = name;
        S.ctx = opt.ctx;
        S.vision = opt.vision;
        S.created = long(std::time(nullptr));
        std::fprintf(stderr, "[serve] KV pool %d pages (%d tokens), %d session slots, ctx %d, expert-cache coverage %.1f%% (%s), prefix cache %s\n",
                     eng.kv_pages_total(), eng.kv_pages_total() * 64, opt.sessions, opt.ctx, 100.0 * eng.expert_cache_coverage(),
                     eng.dynamic_cache() ? "dynamic" : "static", so.prefix_cache ? "on" : "off");
        sch.start();

        httplib::Server svr;
        const int nthr = threads > 0 ? threads : 2 * opt.sessions + 8;
        svr.new_task_queue = [nthr] { return new httplib::ThreadPool(size_t(nthr)); };
        svr.set_read_timeout(600);
        svr.set_write_timeout(600);
        svr.set_payload_max_length(size_t(256) << 20);

        svr.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.set_content("ok", "text/plain"); });
        svr.Get("/stats", [&](const httplib::Request&, httplib::Response& res) {
            const auto st = sch.stats();
            json_reply(res, 200,
                       {{"active", st.active}, {"waiting", st.waiting}, {"kv_free_pages", st.kv_free_pages}, {"kv_pages", st.kv_pages},
                        {"decode_tokens", st.decode_tokens}, {"prefill_tokens", st.prefill_tokens}, {"preemptions", st.preemptions},
                        {"requests", st.requests}, {"prompt_tokens", st.prompt_tokens}, {"cached_tokens", st.cached_tokens},
                        {"prefix_hit_rate", st.prompt_tokens ? double(st.cached_tokens) / double(st.prompt_tokens) : 0.0},
                        {"resident_hits", st.resident_hits}, {"tree_hits", st.tree_hits}, {"checkpoints_taken", st.ckpts_taken},
                        {"swaps", st.swaps}, {"spec_rounds", st.spec_rounds}, {"spec_drafted", st.spec_drafted}, {"spec_accepted", st.spec_accepted},
                        {"tree_nodes", st.tree_nodes}, {"tree_checkpoints", st.tree_ckpts}, {"tree_max_checkpoints", st.tree_max_ckpts},
                        {"expert_cache_coverage", eng.expert_cache_coverage()}, {"dynamic_expert_cache", eng.dynamic_cache()}});
        });
        svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
            json_reply(res, 200,
                       {{"object", "list"},
                        {"data", ojson::array({{{"id", S.name}, {"object", "model"}, {"created", S.created}, {"owned_by", "mistralai"},
                                                {"max_model_len", S.ctx}}})}});
        });

        auto handle = [&](const httplib::Request& req, httplib::Response& res, bool chat) {
            ojson b;
            try {
                b = ojson::parse(req.body);
            } catch (const std::exception& e) {
                return error_reply(res, 400, std::string("invalid JSON: ") + e.what());
            }
            nemo::GenRequest g;
            try {
                if (chat) {
                    g = S.chat_request(b);
                } else {
                    if (!b.contains("prompt") || !b["prompt"].is_string()) throw BadRequest("prompt must be a string");
                    g.prompt.push_back(tok.bos());
                    const auto t = tok.encode(b["prompt"].get<std::string>());
                    g.prompt.insert(g.prompt.end(), t.begin(), t.end());
                    S.fill_sampling(b, g);
                    g.max_tokens = S.max_tokens_of(b, int(g.prompt.size()), 16);
                    g.stop_tokens = {tok.eos()};
                }
            } catch (const BadRequest& e) {
                return error_reply(res, 400, e.what());
            }
            const bool stream = b.value("stream", false);
            const bool include_usage = b.contains("stream_options") && b["stream_options"].is_object() &&
                                       b["stream_options"].value("include_usage", false);
            const std::string rid = (chat ? "chatcmpl-" : "cmpl-") + rand_id(24);
            const long created = long(std::time(nullptr));
            auto gen = std::make_shared<Generation>(S, Server::stops_of(b));
            gen->start(std::move(g));
            const std::string obj = chat ? "chat.completion.chunk" : "text_completion";
            if (!stream) {
                while (!gen->finished) gen->poll(1000);
                if (gen->finish == "error") return error_reply(res, 500, gen->res.finish, "server_error");
                ojson choice = {{"index", 0}, {"logprobs", nullptr}, {"finish_reason", gen->finish}};
                if (chat) {
                    ojson msg = {{"role", "assistant"}, {"content", gen->content}};
                    if (!gen->reasoning.empty()) msg["reasoning_content"] = gen->reasoning;
                    if (!gen->parser.tool_calls().empty()) {
                        msg["tool_calls"] = tool_calls_json(gen->parser.tool_calls(), false);
                        if (gen->content.empty()) msg["content"] = nullptr;
                    }
                    choice["message"] = msg;
                } else {
                    choice["text"] = gen->content;
                }
                return json_reply(res, 200,
                                  {{"id", rid}, {"object", chat ? "chat.completion" : "text_completion"}, {"created", created}, {"model", S.name},
                                   {"choices", ojson::array({choice})}, {"usage", Server::usage(gen->res)}});
            }
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider(
                "text/event-stream",
                [&S, gen, rid, created, chat, obj, include_usage, first = true](size_t, httplib::DataSink& sink) mutable {
                    auto chunk = [&](const ojson& delta_or_text, const ojson& finish) {
                        ojson c = {{"index", 0}, {"logprobs", nullptr}, {"finish_reason", finish}};
                        if (chat) c["delta"] = delta_or_text;
                        else c["text"] = delta_or_text;
                        const std::string s = sse({{"id", rid}, {"object", obj}, {"created", created}, {"model", S.name}, {"choices", ojson::array({c})}});
                        return sink.write(s.data(), s.size());
                    };
                    if (first && chat) {
                        first = false;
                        if (!chunk({{"role", "assistant"}, {"content", ""}}, nullptr)) return gen->abort(), false;
                    }
                    auto [dr, dc] = gen->poll(200);
                    if (!dr.empty() && chat && !chunk({{"reasoning_content", dr}}, nullptr)) return gen->abort(), false;
                    if (!dc.empty() && !(chat ? chunk({{"content", dc}}, nullptr) : chunk(dc, nullptr))) return gen->abort(), false;
                    if (!sink.is_writable()) return gen->abort(), false;
                    if (!gen->finished) return true;
                    if (gen->finish == "error") {
                        const std::string s = sse({{"error", {{"message", gen->res.finish}, {"type", "server_error"}}}});
                        sink.write(s.data(), s.size());
                    } else {
                        if (chat && !gen->parser.tool_calls().empty()) chunk({{"tool_calls", tool_calls_json(gen->parser.tool_calls(), true)}}, nullptr);
                        chunk(chat ? ojson::object() : ojson(""), gen->finish);
                        if (include_usage) {
                            const std::string s = sse({{"id", rid}, {"object", obj}, {"created", created}, {"model", S.name},
                                                       {"choices", ojson::array()}, {"usage", Server::usage(gen->res)}});
                            sink.write(s.data(), s.size());
                        }
                    }
                    const std::string d = "data: [DONE]\n\n";
                    sink.write(d.data(), d.size());
                    sink.done();
                    return true;
                },
                [gen](bool) { gen->abort(); });
        };
        svr.Post("/v1/chat/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, true); });
        svr.Post("/v1/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, false); });

        static httplib::Server* g_svr = &svr;
        std::signal(SIGINT, [](int) { g_svr->stop(); });
        std::signal(SIGTERM, [](int) { g_svr->stop(); });
        std::fprintf(stderr, "[serve] listening on http://%s:%d (model id \"%s\")\n", host.c_str(), port, name.c_str());
        if (!svr.listen(host, port)) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port));
        sch.stop();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
