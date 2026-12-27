// dorycpu MODEL LOOPS MAXLOOPS TASKDIR OUTDIR SLOTS THREADS MAXTOK SEED [speed STEPS] : samples one answer per task with the unpatched llama.cpp fork, on the CPU.
// Dory's budget there is min(LOOPS, MAXLOOPS) / MAXLOOPS, so LOOPS 1, MAXLOOPS 1 is "1 loop told 4". The progress and budget that reach the conditioner are read back from the first graph and printed.
// TASKDIR/list.txt: one name a line, TASKDIR/NAME.txt: the raw prompt. OUTDIR/NAME.txt: the answer; OUTDIR/index.tsv: name, finish, prompt tokens, tokens, token ids. Finished answers are skipped.
// Sampling: temperature 1, top-p 0.95, a random generator of its own per task, seeded by SEED and the task's name: the same in every setting. Stops at tokens 2 and 11, as generation_config.json says.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>
#include <omp.h>
static int g_seen = 0, g_loops = 0;
static bool watch(ggml_tensor* t, bool ask, void*) {   // the conditioner's first matrix: 512 inputs = emb(progress), emb(budget), each cos then sin of 100 v f_i
    if (g_seen >= g_loops) return false;
    const bool hit = t->op == GGML_OP_MUL_MAT && t->src[0]->ne[0] == 512 && t->src[0]->ne[1] == 256 && ggml_nelements(t->src[1]) == 512;
    if (ask) return hit;
    if (!hit) return true;
    float x[512]; ggml_backend_tensor_get(t->src[1], x, 0, sizeof x); double got[2];
    for (int h = 0; h < 2; ++h) { double best = 1e9; for (int c = 1; c <= 1200; ++c) { const double v = c / 1200.0; double e = 0; for (int i = 0; i < 128; ++i) { const double a = 100 * v * std::exp(-std::log(100.0) * i / 128); e = std::max({e, std::fabs(std::cos(a) - x[h * 256 + i]), std::fabs(std::sin(a) - x[h * 256 + 128 + i])}); } if (e < best) { best = e; got[h] = v; } } if (best > 1e-3) got[h] = -best; }
    std::printf("CONDITION %d of %d: progress %.4f budget %.4f (read from the graph, %s)\n", ++g_seen, g_loops, got[0], got[1], t->src[0]->name); std::fflush(stdout); return true;
}
struct Job { std::string name; std::vector<int32_t> ids; };
struct Slot { int job = -1; int32_t next = 0; llama_pos pos = 0; int out = 0; std::vector<int32_t> got; std::mt19937_64 rng; };
static int32_t draw(const float* l, int V, std::mt19937_64& rng, std::vector<std::pair<float, int>>& c) {
    float m = l[0]; for (int i = 1; i < V; ++i) m = std::max(m, l[i]);
    double z = 0; for (int i = 0; i < V; ++i) z += std::exp(l[i] - m);
    for (float cut : {12.f, 1e9f}) { c.clear(); for (int i = 0; i < V; ++i) if (l[i] > m - cut) c.push_back({l[i], i}); double s = 0; for (auto& p : c) s += std::exp(p.first - m); if (s >= 0.951 * z) break; }
    std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    double s = 0; size_t n = 0; while (n < c.size() && s < 0.95 * z) s += std::exp(c[n++].first - m);
    double u = std::uniform_real_distribution<double>(0, s)(rng); for (size_t i = 0; i < n; ++i) if ((u -= std::exp(c[i].first - m)) <= 0) return c[i].second;
    return c[n - 1].second;
}
int main(int ac, char** av) {
    if (ac < 10) { std::fprintf(stderr, "see the head of dorycpu.cpp\n"); return 2; }
    const std::string in = av[4], out = av[5]; g_loops = std::atoi(av[2]); const int mx = std::atoi(av[3]), S = std::atoi(av[6]), th = std::atoi(av[7]), cap = std::atoi(av[8]); const uint64_t seed = std::strtoull(av[9], nullptr, 10); const int speed = ac > 11 ? std::atoi(av[11]) : 0;
    llama_backend_init(); llama_model_kv_override ov[3] = {}; ov[0].tag = ov[1].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(ov[0].key, "dory2.num_loops"); ov[0].val_i64 = g_loops; std::strcpy(ov[1].key, "dory2.loop_conditioning.max_loops"); ov[1].val_i64 = mx;
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; mp.kv_overrides = ov; llama_model* model = llama_model_load_from_file(av[1], mp); if (!model) return 1;
    const llama_vocab* vo = llama_model_get_vocab(model); const int V = llama_vocab_n_tokens(vo);
    std::vector<Job> jobs; { std::ifstream f(in + "/list.txt"); std::string n; while (f >> n) { struct stat st; if (!speed && !stat((out + "/" + n + ".txt").c_str(), &st)) continue; std::ifstream p(in + "/" + n + ".txt"); std::stringstream b; b << p.rdbuf(); const std::string t = b.str(); std::vector<int32_t> v(t.size() + 8); const int k = llama_tokenize(vo, t.data(), (int) t.size(), v.data(), (int) v.size(), false, true); if (k <= 0) return 1; v.resize(k); jobs.push_back({n, v}); } }
    size_t longest = 0; for (auto& j : jobs) longest = std::max(longest, j.ids.size()); const int per = ((int) longest + cap + 255) / 256 * 256;
    llama_context_params cp = llama_context_default_params(); cp.n_seq_max = S; cp.n_ctx = (uint32_t) per * S; cp.kv_unified = false; cp.n_batch = cp.n_ubatch = std::max(512, S); cp.type_k = cp.type_v = GGML_TYPE_F16; cp.n_threads = cp.n_threads_batch = th; cp.cb_eval = watch;
    llama_context* ctx = llama_init_from_model(model, cp); if (!ctx) return 1; std::printf("loops %d, max_loops %d, %zu tasks to do, %d at once, %d tokens each, %d threads\n", g_loops, mx, jobs.size(), S, per, th); std::fflush(stdout);
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; llama_batch_ext* b = llama_batch_ext_init(ctx); std::vector<Slot> sl(S); std::vector<llama_pos> idle(S, 0); size_t q = 0; long total = 0, steps = 0; double t0 = now(), tl = t0; long ll = 0; omp_set_num_threads(th); std::vector<std::vector<std::pair<float, int>>> tmp(th);
    auto finish = [&](int s, const char* why) { Slot& x = sl[s]; const Job& j = jobs[x.job]; std::vector<char> t(x.got.size() * 64 + 64); const int n = x.got.empty() ? 0 : llama_detokenize(vo, x.got.data(), (int) x.got.size(), t.data(), (int32_t) t.size(), false, true);
        if (!speed) { std::ofstream(out + "/" + j.name + ".part", std::ios::binary).write(t.data(), std::max(0, n)); std::ofstream i(out + "/index.tsv", std::ios::app); i << j.name << '\t' << why << '\t' << j.ids.size() << '\t' << x.out << '\t'; for (size_t k = 0; k < x.got.size(); ++k) i << (k ? " " : "") << x.got[k]; i << '\n'; i.close(); std::rename((out + "/" + j.name + ".part").c_str(), (out + "/" + j.name + ".txt").c_str()); }
        llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1); x.job = -1; };
    auto take = [&](int s, const float* l, int w) { Slot& x = sl[s]; x.next = draw(l, V, x.rng, tmp[w]); ++x.out; if (x.next != 2 && x.next != 11) x.got.push_back(x.next); };   // like the server, the end token counts as written
    auto over = [&](int s) { Slot& x = sl[s]; if (speed) return; if (x.next == 2 || x.next == 11) finish(s, "stop"); else if (x.out >= cap) finish(s, "length"); };
    for (;;) {
        for (int s = 0; s < S; ++s) while (sl[s].job < 0 && q < jobs.size()) {   // a new task: its prompt alone
            Slot& x = sl[s]; if (idle[s]) { llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1); idle[s] = 0; } x = Slot(); x.job = (int) q++; const Job& j = jobs[x.job]; uint64_t h = 1469598103934665603ull ^ seed; for (char c : j.name) h = (h ^ (unsigned char) c) * 1099511628211ull; x.rng.seed(h);
            for (size_t at = 0; at < j.ids.size();) { llama_batch_ext_clear(b); int32_t k = 0; const size_t e = std::min(j.ids.size(), at + 512); for (; at < e; ++at) { k = llama_batch_ext_add_token(b, s, j.ids[at]); const llama_pos p = (llama_pos) at; llama_batch_ext_set_pos(b, k, &p); } llama_batch_ext_set_output_logits(b, k, true); if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) return 1; if (at == j.ids.size()) take(s, llama_get_logits_ith(ctx, k), 0); }
            x.pos = (llama_pos) j.ids.size(); over(s); if (q == (size_t) S && steps == 0) { t0 = tl = now(); std::printf("prompts read\n"); std::fflush(stdout); } }
        std::vector<int> a; std::vector<int32_t> k; llama_batch_ext_clear(b); for (int s = 0; s < S; ++s) if (sl[s].job >= 0) { a.push_back(s); k.push_back(llama_batch_ext_add_token(b, s, sl[s].next)); llama_batch_ext_set_pos(b, k.back(), &sl[s].pos); llama_batch_ext_set_output_logits(b, k.back(), true); ++sl[s].pos; }
        // llama.cpp puts only neighbouring sequences into one pass, so a gap between running answers would cost a pass of its own: feed idle slots between them a dummy token.
        if (!a.empty()) for (int s = a.front(); s < a.back(); ++s) if (sl[s].job < 0) { if (idle[s] >= 256) { llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1); idle[s] = 0; } }
        if (!a.empty() && (int) a.size() != a.back() - a.front() + 1) { llama_batch_ext_clear(b); k.clear(); for (int s = a.front(); s <= a.back(); ++s) { const bool on = sl[s].job >= 0; const int32_t i = llama_batch_ext_add_token(b, s, on ? sl[s].next : 2); const llama_pos p = on ? sl[s].pos - 1 : idle[s]++; llama_batch_ext_set_pos(b, i, &p); if (on) { k.push_back(i); llama_batch_ext_set_output_logits(b, i, true); } } }
        if (a.empty()) break; if (const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { std::fprintf(stderr, "decode: %d\n", rc); return 1; }
        std::vector<const float*> l; for (int i : k) l.push_back(llama_get_logits_ith(ctx, i));
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < (int) a.size(); ++i) take(a[i], l[i], omp_get_thread_num());
        for (int s : a) over(s); total += (long) a.size(); ++steps; const double t = now();
        if (t - tl > (speed ? 5 : 60)) { std::printf("%.0f s, step %ld, %zu running, %zu waiting, %.1f tok/s\n", t - t0, steps, a.size(), jobs.size() - q, (total - ll) / (t - tl)); std::fflush(stdout); tl = t; ll = total; }
        if (speed && steps >= speed) break;
    }
    std::printf("DONE %ld tokens in %.0f s, %.1f tok/s\n", total, now() - t0, total / (now() - t0)); llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model); return 0;
}
