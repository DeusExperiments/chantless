// traj-kl: whole-trajectory KL tool.
//
// Each trajectory is evaluated in ONE forward pass at its full length, so no chunking.
// Only the listed target positions are scored: assistant-generated tokens, optionally subsampled.
//
//   base mode: run the source model and store full-vocabulary log-probs (fp16) for every scored target.
//   kl   mode: run a candidate and compute, per scored target,
//              KL(p_source || p_candidate) = sum_v p_s(v) * (log p_s(v) - log p_c(v)),
//              plus the NLL of the actual token under both models and top-1 agreement.
//
// Input traj file (little-endian):
//   char[4] "TRJ1"; uint32 n_traj;
//   per trajectory: uint32 n_tok; uint32 n_tgt; int32 tok[n_tok]; uint32 tgt[n_tgt]
//   A target t (1 <= t < n_tok) means "score the prediction of tok[t]", which is read from logits at t-1.
//
// Usage:
//   traj-kl --mode base|kl -m model.gguf --traj traj.bin --store DIR
//           [-ctk f16|q8_0|q4_0] [-ctv ...] [--ubatch 2048] [--out result.json] [--threads N]
//           [--flash-attn on|off|auto] [--probe-manifest probes.tsv]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// Exported by libllama (src/llama-model.cpp) — maps tensor name -> live ggml_tensor* in the loaded model.
extern const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

template <typename T, typename = void>
struct has_lazy_mode : std::false_type {};
template <typename T>
struct has_lazy_mode<T, std::void_t<decltype(std::declval<T &>().lazy_mode)>> : std::true_type {};

template <typename T>
static void enable_lazy_mode_auto(T & mp) {
    if constexpr (has_lazy_mode<T>::value) {
        mp.lazy_mode = static_cast<decltype(mp.lazy_mode)>(1); // LLAMA_LAZY_MODE_AUTO
    }
}

template <typename T, typename = void>
struct has_load_mode : std::false_type {};
template <typename T>
struct has_load_mode<T, std::void_t<decltype(std::declval<T &>().load_mode)>> : std::true_type {};

template <typename T, typename = void>
struct has_use_mmap : std::false_type {};
template <typename T>
struct has_use_mmap<T, std::void_t<decltype(std::declval<T &>().use_mmap)>> : std::true_type {};

template <typename T>
static void disable_mmap_for_hotswap(T & mp) {
    if constexpr (has_load_mode<T>::value) {
        mp.load_mode = static_cast<decltype(mp.load_mode)>(0); // LLAMA_LOAD_MODE_NONE (writable buffers)
    } else if constexpr (has_use_mmap<T>::value) {
        mp.use_mmap = false;
    }
    if constexpr (has_lazy_mode<T>::value) {
        mp.lazy_mode = static_cast<decltype(mp.lazy_mode)>(0); // LLAMA_LAZY_MODE_OFF (lazy requires mmap)
    }
}

struct Traj { std::vector<int32_t> tok; std::vector<uint32_t> tgt; };

static void die(const char * msg) { fprintf(stderr, "traj-kl: %s\n", msg); exit(1); }

static bool parse_int_exact(const char * s, int & out) {
    if (!s || !*s || (!std::isdigit((unsigned char) s[0]) && s[0] != '+' && s[0] != '-')) return false;
    errno = 0;
    char * end = nullptr;
    long v = strtol(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT_MIN || v > INT_MAX) return false;
    out = (int) v;
    return true;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if      (c == '"')  out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof buf, "\\u%04x", c);
            out += buf;
        } else {
            out += (char) c;
        }
    }
    return out;
}

static std::vector<Traj> read_trajs(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open traj file");
    char magic[4]; uint32_t n = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "TRJ1", 4) != 0) { fclose(f); die("bad magic"); }
    if (fread(&n, 4, 1, f) != 1) { fclose(f); die("bad header"); }
    std::vector<Traj> out(n);
    for (auto & t : out) {
        uint32_t nt = 0, ng = 0;
        if (fread(&nt, 4, 1, f) != 1 || fread(&ng, 4, 1, f) != 1) { fclose(f); die("truncated"); }
        t.tok.resize(nt); t.tgt.resize(ng);
        if ((nt && fread(t.tok.data(), 4, nt, f) != nt) || (ng && fread(t.tgt.data(), 4, ng, f) != ng)) { fclose(f); die("truncated"); }
        for (uint32_t g : t.tgt) if (g < 1 || g >= nt) { fclose(f); die("target out of range"); }
        if (!std::is_sorted(t.tgt.begin(), t.tgt.end())) { fclose(f); die("targets must be sorted"); }
    }
    fclose(f);
    return out;
}

static ggml_type parse_kv(const std::string & s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    die("unsupported KV type");
    return GGML_TYPE_F16;
}

static llama_flash_attn_type parse_fa(const std::string & s) {
    if (s == "on" || s == "1" || s == "true")   return LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (s == "off" || s == "0" || s == "false") return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (s == "auto" || s == "-1")               return LLAMA_FLASH_ATTN_TYPE_AUTO;
    die(("unsupported --flash-attn value: " + s).c_str());
    return LLAMA_FLASH_ATTN_TYPE_ENABLED;
}

// serial log-softmax (called from inside the row-parallel loop); returns false on NaN/+Inf logits
static bool log_softmax_serial(const float * logits, float * out, int n) {
    if (!logits || n <= 0) return false;
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) {
        if (std::isnan(logits[i]) || logits[i] == INFINITY) return false;
        if (logits[i] > mx) mx = logits[i];
    }
    if (!std::isfinite(mx)) return false;
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp((double) logits[i] - mx);
    if (!std::isfinite(s) || s <= 0.0) return false;
    const float lse = mx + (float) std::log(s);
    if (!std::isfinite(lse)) return false;
    for (int i = 0; i < n; ++i) out[i] = logits[i] - lse;
    return true;
}

struct MappedTier {
    gguf_context * gctx = nullptr;
    void * base = nullptr;
    size_t fsize = 0;
    size_t data_off = 0;
    int fd = -1;

    bool open(const std::string & path) {
        gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
        gctx = gguf_init_from_file(path.c_str(), gp);
        if (!gctx) return false;
        data_off = gguf_get_data_offset(gctx);
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) return false;
        fsize = (size_t) st.st_size;
        base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; return false; }
        return true;
    }

    ~MappedTier() {
        if (base) munmap(base, fsize);
        if (fd >= 0) ::close(fd);
        if (gctx) gguf_free(gctx);
    }
};

struct SavedTensor {
    ggml_tensor * t = nullptr;
    ggml_type orig_type = GGML_TYPE_F32;
    size_t orig_nb[GGML_MAX_DIMS] = {};
    void * orig_data = nullptr;
    bool is_host = false;
    std::vector<uint8_t> orig_bytes;
};

static void set_tensor_type_and_strides(ggml_tensor * t, ggml_type tp) {
    const size_t bs = (size_t) ggml_blck_size(tp);
    const size_t ts = ggml_type_size(tp);
    if (bs == 0 || (size_t) t->ne[0] % bs != 0) die("hot-swap: ne[0] not divisible by block size");
    t->type = tp;
    t->nb[0] = ts;
    t->nb[1] = ts * ((size_t) t->ne[0] / bs);
    for (int d = 2; d < GGML_MAX_DIMS; ++d) {
        t->nb[d] = t->nb[d - 1] * (size_t) t->ne[d - 1];
    }
}

static SavedTensor hot_swap_tensor(ggml_tensor * t, const MappedTier & tier, const std::string & name) {
    const int64_t tid = gguf_find_tensor(tier.gctx, name.c_str());
    if (tid < 0) die(("hot-swap: tensor not found in tier gguf: " + name).c_str());
    const ggml_type q_type = gguf_get_tensor_type(tier.gctx, tid);
    const size_t q_off = tier.data_off + gguf_get_tensor_offset(tier.gctx, tid);

    SavedTensor s;
    s.t = t;
    s.orig_type = t->type;
    memcpy(s.orig_nb, t->nb, sizeof(s.orig_nb));
    s.orig_data = t->data;
    s.is_host = (t->buffer == nullptr) || ggml_backend_buffer_is_host(t->buffer);

    const size_t orig_nbytes = ggml_nbytes(t);
    set_tensor_type_and_strides(t, q_type);
    const size_t q_nbytes = ggml_nbytes(t);
    if (q_off + q_nbytes > tier.fsize) die(("hot-swap: tensor out of bounds in tier gguf: " + name).c_str());

    if (s.is_host) {
        // Zero-copy pointer swap into read-only mmapped tier file (safe even for PROT_READ host mmaps).
        t->data = (void *) ((const uint8_t *) tier.base + q_off);
    } else {
        if (q_nbytes > orig_nbytes) die(("hot-swap: quantized tensor larger than base VRAM buffer: " + name).c_str());
        // Temporarily restore orig type/strides to read back exact original VRAM bytes cleanly.
        t->type = s.orig_type;
        memcpy(t->nb, s.orig_nb, sizeof(s.orig_nb));
        s.orig_bytes.resize(orig_nbytes);
        ggml_backend_tensor_get(t, s.orig_bytes.data(), 0, orig_nbytes);
        set_tensor_type_and_strides(t, q_type);
        ggml_backend_tensor_set(t, (const uint8_t *) tier.base + q_off, 0, q_nbytes);
    }
    return s;
}

static void restore_tensor(const SavedTensor & s) {
    ggml_tensor * t = s.t;
    t->type = s.orig_type;
    memcpy(t->nb, s.orig_nb, sizeof(s.orig_nb));
    if (s.is_host) {
        t->data = s.orig_data;
    } else {
        ggml_backend_tensor_set(t, s.orig_bytes.data(), 0, s.orig_bytes.size());
    }
}

struct ProbeSpec {
    std::string out_path;
    // list of (tier_gguf_path, tensor_name) pairs — supports single-tier AND multi-tier (e.g. pinned base + probe group)
    std::vector<std::pair<std::string, std::string>> swaps;
};

static std::vector<ProbeSpec> read_probe_manifest(const std::string & path) {
    std::ifstream in(path);
    if (!in) die(("cannot open probe manifest: " + path).c_str());
    std::vector<ProbeSpec> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) die("bad probe manifest line (missing tab)");
        ProbeSpec p;
        p.out_path = line.substr(0, t1);
        const size_t t2 = line.find('\t', t1 + 1);
        if (t2 != std::string::npos) {
            // Legacy 3-column single-tier format: out_path \t tier_path \t t1,t2,...
            std::string tier_path = line.substr(t1 + 1, t2 - t1 - 1);
            std::string names = line.substr(t2 + 1);
            std::stringstream ss(names);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) p.swaps.emplace_back(tier_path, tok);
            }
        } else {
            // Multi-tier 2-column format: out_path \t tier_path1|t1,t2;tier_path2|t3,...
            std::string groups = line.substr(t1 + 1);
            std::stringstream gss(groups);
            std::string seg;
            while (std::getline(gss, seg, ';')) {
                if (seg.empty()) continue;
                const size_t bar = seg.find('|');
                if (bar == std::string::npos) die("bad multi-tier probe segment (missing '|')");
                std::string tier_path = seg.substr(0, bar);
                std::string names = seg.substr(bar + 1);
                std::stringstream nss(names);
                std::string tok;
                while (std::getline(nss, tok, ',')) {
                    if (!tok.empty()) p.swaps.emplace_back(tier_path, tok);
                }
            }
        }
        out.push_back(std::move(p));
    }
    return out;
}

static std::string score_all_trajs(
    llama_context * ctx,
    const std::vector<Traj> & trajs,
    const std::string & mode,
    const std::string & model_path,
    const std::string & store,
    const std::string & ctk,
    const std::string & ctv,
    int n_vocab,
    int ubatch,
    bool verbose
) {
    double tot_kl = 0, tot_nll_c = 0, tot_nll_s = 0; long tot_n = 0, tot_top1 = 0;
    double t_decode = 0, t_post_total = 0;
    const auto t_start = std::chrono::steady_clock::now();
    std::string per_traj_json = "[";

    for (size_t ti = 0; ti < trajs.size(); ++ti) {
        const Traj & T = trajs[ti];
        llama_memory_clear(llama_get_memory(ctx), true);
        const std::string fpath = store + "/base_" + std::to_string(ti) + ".f16";
        FILE * fs = fopen(fpath.c_str(), mode == "base" ? "wb" : "rb");
        if (!fs) die("cannot open store file");

        std::vector<uint32_t> need(T.tgt.size());
        for (size_t k = 0; k < T.tgt.size(); ++k) need[k] = T.tgt[k] - 1;
        size_t nk = 0;
        double kl_sum = 0, nll_c = 0, nll_s = 0; long top1 = 0;

        llama_batch batch = llama_batch_init(ubatch, 0, 1);
        for (uint32_t p0 = 0; p0 < T.tok.size(); p0 += ubatch) {
            const uint32_t p1 = std::min<uint32_t>((uint32_t) T.tok.size(), p0 + ubatch);
            batch.n_tokens = 0;
            size_t k_first = nk;
            for (uint32_t p = p0; p < p1; ++p) {
                const int j = batch.n_tokens++;
                batch.token[j] = T.tok[p]; batch.pos[j] = p;
                batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0;
                batch.logits[j] = (nk < need.size() && need[nk] == p) ? 1 : 0;
                if (batch.logits[j]) ++nk;
            }
            auto t0 = std::chrono::steady_clock::now();
            if (llama_decode(ctx, batch) != 0) die("decode failed");
            llama_synchronize(ctx);
            auto t1 = std::chrono::steady_clock::now();
            t_decode += std::chrono::duration<double>(t1 - t0).count();
            const long nrows = (long) (nk - k_first);
            if (mode == "base") {
                std::vector<ggml_fp16_t> blk((size_t) nrows * n_vocab);
                double s_nll = 0; int bad_nan = 0;
                #pragma omp parallel for reduction(+:s_nll,bad_nan) schedule(dynamic, 4)
                for (long r = 0; r < nrows; ++r) {
                    const size_t k = k_first + r;
                    std::vector<float> ls(n_vocab);
                    const float * lg = llama_get_logits_ith(ctx, (int) (need[k] - p0));
                    if (!log_softmax_serial(lg, ls.data(), n_vocab)) { bad_nan += 1; continue; }
                    ggml_fp32_to_fp16_row(ls.data(), blk.data() + (size_t) r * n_vocab, n_vocab);
                    const double y_ls = (double) ls[T.tok[T.tgt[k]]];
                    if (!std::isfinite(y_ls)) { bad_nan += 1; continue; }
                    s_nll += -y_ls;
                }
                if (bad_nan) { fclose(fs); die("non-finite logits in base mode"); }
                if (fwrite(blk.data(), sizeof(ggml_fp16_t), blk.size(), fs) != blk.size()) { fclose(fs); die("write failed"); }
                nll_s += s_nll;
            } else {
                const int fd = fileno(fs);
                double s_kl = 0, s_nc = 0, s_ns = 0; long s_t1 = 0; int bad = 0, bad_nan = 0;
                #pragma omp parallel reduction(+:s_kl,s_nc,s_ns,s_t1,bad,bad_nan)
                {
                    std::vector<float> lc(n_vocab), lb(n_vocab);
                    std::vector<ggml_fp16_t> h(n_vocab);
                    #pragma omp for schedule(dynamic, 4)
                    for (long r = 0; r < nrows; ++r) {
                        const size_t k = k_first + r;
                        const off_t off = (off_t) k * n_vocab * sizeof(ggml_fp16_t);
                        if (pread(fd, h.data(), (size_t) n_vocab * sizeof(ggml_fp16_t), off) != (ssize_t) (n_vocab * sizeof(ggml_fp16_t))) { bad += 1; continue; }
                        ggml_fp16_to_fp32_row(h.data(), lb.data(), n_vocab);
                        const float * lg = llama_get_logits_ith(ctx, (int) (need[k] - p0));
                        if (!log_softmax_serial(lg, lc.data(), n_vocab)) { bad_nan += 1; continue; }
                        double kl = 0; int am_s = 0, am_c = 0;
                        for (int v = 0; v < n_vocab; ++v) {
                            const float ls = lb[v];
                            if (std::isnan(ls) || std::isnan(lc[v])) { bad_nan += 1; break; }
                            if (ls > -30.0f) kl += std::exp((double) ls) * ((double) ls - lc[v]);
                            if (ls > lb[am_s]) am_s = v;
                            if (lc[v] > lc[am_c]) am_c = v;
                        }
                        const int32_t y = T.tok[T.tgt[k]];
                        if (!std::isfinite(kl) || !std::isfinite(lc[y]) || !std::isfinite(lb[y])) { bad_nan += 1; continue; }
                        s_kl += std::max(0.0, kl); s_nc += -lc[y]; s_ns += -lb[y]; s_t1 += (am_s == am_c);
                    }
                }
                if (bad) { fclose(fs); die("store truncated"); }
                if (bad_nan) { fclose(fs); die("non-finite KL or NLL detected"); }
                kl_sum += s_kl; nll_c += s_nc; nll_s += s_ns; top1 += s_t1;
            }
        }
        llama_batch_free(batch);
        if (fclose(fs) != 0) die("store close failed");
        t_post_total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() - t_decode;

        const long n = (long) T.tgt.size();
        tot_n += n; tot_kl += kl_sum; tot_nll_c += nll_c; tot_nll_s += nll_s; tot_top1 += top1;
        char buf[320];
        snprintf(buf, sizeof buf, "%s{\"i\":%zu,\"n_tok\":%zu,\"n_tgt\":%ld,\"kl\":%.9g,\"nll_src\":%.9g,\"nll_cand\":%.9g,\"top1\":%.6g}",
                 ti ? "," : "", ti, T.tok.size(), n, n ? kl_sum / n : 0.0, n ? nll_s / n : 0.0, n ? nll_c / n : 0.0,
                 n ? (double) top1 / n : 0.0);
        per_traj_json += buf;
        if (verbose) {
            fprintf(stderr, "traj %zu/%zu: n_tok=%zu n_tgt=%ld kl=%.5f  [t_decode=%.1fs t_other=%.1fs]\n",
                    ti + 1, trajs.size(), T.tok.size(), n, n ? kl_sum / n : 0.0, t_decode, t_post_total);
        }
    }
    per_traj_json += "]";

    char head_num[256];
    snprintf(head_num, sizeof head_num,
             "\"n_tgt\":%ld,\"kl\":%.8g,\"nll_src\":%.8g,\"nll_cand\":%.8g,\"top1\":%.6g,\"trajs\":",
             tot_n, tot_n ? tot_kl / tot_n : 0.0, tot_n ? tot_nll_s / tot_n : 0.0,
             tot_n ? tot_nll_c / tot_n : 0.0, tot_n ? (double) tot_top1 / tot_n : 0.0);
    return std::string("{\"mode\":\"") + json_escape(mode) + "\",\"model\":\"" + json_escape(model_path) +
           "\",\"ctk\":\"" + json_escape(ctk) + "\",\"ctv\":\"" + json_escape(ctv) + "\"," +
           std::string(head_num) + per_traj_json + "}";
}

static void write_json_file(const std::string & path, const std::string & json) {
    const std::string tmp = path + ".part";
    FILE * fo = fopen(tmp.c_str(), "w");
    if (!fo) die(("cannot open output: " + tmp).c_str());
    if (fputs(json.c_str(), fo) == EOF || fputc('\n', fo) == EOF || fclose(fo) != 0) {
        unlink(tmp.c_str());
        die(("write failed: " + tmp).c_str());
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        die(("rename failed: " + path).c_str());
    }
}

int main(int argc, char ** argv) {
    std::string mode, model_path, traj_path, store, out_path, manifest_path, ctk = "f16", ctv = "f16";
    const char * env_fa = getenv("CHANTLESS_FLASH_ATTN");
    std::string flash_attn = (env_fa && *env_fa) ? std::string(env_fa) : "on";
    int ubatch = 2048, threads = 16;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) die("missing value"); return std::string(argv[++i]); };
        if      (a == "--mode")            mode = next();
        else if (a == "-m")                model_path = next();
        else if (a == "--traj")            traj_path = next();
        else if (a == "--store")           store = next();
        else if (a == "--out")             out_path = next();
        else if (a == "--probe-manifest")  manifest_path = next();
        else if (a == "-ctk")              ctk = next();
        else if (a == "-ctv")              ctv = next();
        else if (a == "--ubatch")          { auto s = next(); if (!parse_int_exact(s.c_str(), ubatch)) die("bad --ubatch"); }
        else if (a == "--threads")         { auto s = next(); if (!parse_int_exact(s.c_str(), threads)) die("bad --threads"); }
        else if (a == "--flash-attn" || a == "-fa") flash_attn = next();
        else die(("unknown arg " + a).c_str());
    }
    if ((mode != "base" && mode != "kl") || model_path.empty() || traj_path.empty() || store.empty() || ubatch <= 0 || threads <= 0) die("bad args");
    if (!manifest_path.empty() && mode != "kl") die("--probe-manifest requires --mode kl");

    auto trajs = read_trajs(traj_path);
    if (trajs.empty()) die("empty trajectory file (n_traj == 0)");
    uint32_t max_len = 0;
    size_t n_tgt_total = 0;
    for (auto & t : trajs) {
        max_len = std::max<uint32_t>(max_len, (uint32_t) t.tok.size());
        n_tgt_total += t.tgt.size();
    }
    if (n_tgt_total == 0) die("trajectory file has zero targets (n_tgt == 0)");

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    if (!manifest_path.empty()) {
        disable_mmap_for_hotswap(mp);
    } else {
        enable_lazy_mode_auto(mp);
    }
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("model load failed");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!vocab) die("null vocab");
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) die("bad vocab size");
    for (const auto & t : trajs) {
        for (int32_t tok : t.tok) {
            if (tok < 0 || tok >= n_vocab) die("trajectory token out of vocab range");
        }
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = max_len + 16;
    cp.n_batch = ubatch; cp.n_ubatch = ubatch; cp.n_seq_max = 1;
    cp.flash_attn_type = parse_fa(flash_attn);
    cp.type_k = parse_kv(ctk); cp.type_v = parse_kv(ctv);
    cp.n_threads = threads; cp.n_threads_batch = threads;

    if (manifest_path.empty()) {
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) die("context init failed");
        std::string json = score_all_trajs(ctx, trajs, mode, model_path, store, ctk, ctv, n_vocab, ubatch, true);
        if (!out_path.empty()) write_json_file(out_path, json);
        printf("%s\n", json.c_str());
        llama_free(ctx);
    } else {
        auto probes = read_probe_manifest(manifest_path);
        std::unordered_map<std::string, ggml_tensor *> live_tensors;
        for (const auto & kv : llama_internal_get_tensor_map(model)) {
            live_tensors[kv.first] = kv.second;
        }
        std::unordered_map<std::string, std::unique_ptr<MappedTier>> tiers;
        const auto t_batch0 = std::chrono::steady_clock::now();
        for (size_t pi = 0; pi < probes.size(); ++pi) {
            const auto & pr = probes[pi];
            const auto tp0 = std::chrono::steady_clock::now();
            std::vector<SavedTensor> saved;
            saved.reserve(pr.swaps.size());
            for (const auto & sw : pr.swaps) {
                const std::string & tier_path = sw.first;
                const std::string & tname = sw.second;
                auto & tier_ptr = tiers[tier_path];
                if (!tier_ptr) {
                    tier_ptr = std::make_unique<MappedTier>();
                    if (!tier_ptr->open(tier_path)) die(("cannot mmap tier gguf: " + tier_path).c_str());
                }
                auto it = live_tensors.find(tname);
                if (it == live_tensors.end() || !it->second) {
                    die(("hot-swap: live tensor not found in base model: " + tname).c_str());
                }
                saved.push_back(hot_swap_tensor(it->second, *tier_ptr, tname));
            }
            llama_context * ctx = llama_init_from_model(model, cp);
            if (!ctx) die("context init failed during hot-swap probe");
            std::string json = score_all_trajs(ctx, trajs, "kl", model_path, store, ctk, ctv, n_vocab, ubatch, false);
            llama_free(ctx);
            for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
                restore_tensor(*it);
            }
            write_json_file(pr.out_path, json);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_batch0).count();
            fprintf(stderr, "probe %zu/%zu: swapped=%zu dt=%.2fs elapsed=%.1fs out=%s\n",
                    pi + 1, probes.size(), pr.swaps.size(), dt, el, pr.out_path.c_str());
        }
    }

    llama_model_free(model); llama_backend_free();
    return 0;
}
