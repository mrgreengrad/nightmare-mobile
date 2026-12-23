// Nightmare dit/117 — Z-Image-Turbo DiT on HexAnima's v69 HMX kernels.
// Mirrors dit/109 (AnimaExtern) but for ZImageRunner: sd.cpp keeps the Qwen3-4B
// text encoder and the flow-Euler sampler; only the DiT forward goes to the
// child `zimagerun` process (a HexAnima runner, run through the system linker).
//
// Protocol (zimage/zimagerun/zimagerun.cpp):
//   env NM_ZIMAGE_EXTERN=/path/libzimagerun.so, NM_ZIMAGE_LINKER=/system/bin/linker64,
//       NM_ZIMAGE_PACK=/path/pack (dit/blk00..33.bin + glue.bin), NM_ZIMAGE_WORK=/path/work
//   stdin "load PACK" -> "loaded <s>"; request dir WORK/r*:
//     sd.cpp writes x.bin(+.shape [W,H,C]), t.bin (scalar 1000-t), ctx.bin(+.shape [T,2560]), ready
//     runner writes v.bin ([16,H,W] fp32 velocity) + done
//
// Enabled only when NM_ZIMAGE_EXTERN is set; otherwise the normal ggml graph runs.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <signal.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "core/util.h"

extern char** environ;

namespace ZImageExtern {

struct Req {
    std::string dir;
    FILE *to = nullptr, *from = nullptr;
    pid_t pid = -1;
    std::mutex mu;
};

static Req S;
static std::atomic<bool> S_live(false);

static inline std::string env(const char* k) { const char* v = getenv(k); return v ? v : ""; }
static inline bool enabled() { return !env("NM_ZIMAGE_EXTERN").empty(); }
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static bool writef(const std::string& p, const void* d, size_t n) {
    FILE* f = fopen(p.c_str(), "wb"); if (!f) return false;
    bool ok = fwrite(d, 1, n, f) == n; fclose(f); return ok;
}
static bool write_shape(const std::string& p, const std::vector<int64_t>& d) {
    FILE* f = fopen(p.c_str(), "w"); if (!f) return false;
    for (size_t i = 0; i < d.size(); i++) fprintf(f, "%lld%s", (long long)d[i], i + 1 == d.size() ? "" : " ");
    fclose(f); return true;
}
static std::string waitline(FILE* f, double timeout_ms = 60000) {
    std::string s; char b[512];
    double t0 = now_ms();
    while (now_ms() - t0 < timeout_ms) {
        if (!fgets(b, sizeof b, f)) break;
        s += b; if (s.find('\n') != std::string::npos) break;
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

// spawn zimagerun (through the linker) with the pack + ADSP env.
static bool spawn(Req& r) {
    const std::string exe = env("NM_ZIMAGE_EXTERN");
    const std::string linker = env("NM_ZIMAGE_LINKER");
    const std::string pack = env("NM_ZIMAGE_PACK");
    const std::string work = env("NM_ZIMAGE_WORK");
    const std::string adsp = env("NM_ZIMAGE_ADSP");
    if (exe.empty() || pack.empty() || work.empty()) {
        LOG_ERROR("zimage extern: NM_ZIMAGE_EXTERN/PACK/WORK must be set");
        return false;
    }
    r.dir = work;
    mkdir(work.c_str(), 0777);
    // clear old request dirs
    for (int i = 0; i < 64; i++) {
        char p[512]; snprintf(p, sizeof p, "%s/r%d", work.c_str(), i);
        // leave dirs; runner uses monotonic n inside ROOT
    }
    int pin[2], pout[2];
    if (pipe(pin) || pipe(pout)) return false;
    pid_t pid = fork();
    if (pid == 0) {
        dup2(pin[0], STDIN_FILENO); dup2(pout[1], STDOUT_FILENO); dup2(pout[1], STDERR_FILENO);
        close(pin[0]); close(pin[1]); close(pout[0]); close(pout[1]);
        if (!adsp.empty()) setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
        std::vector<char*> av;
        if (!linker.empty()) av.push_back((char*)linker.c_str());
        av.push_back((char*)exe.c_str());
        av.push_back((char*)pack.c_str());
        av.push_back((char*)"--serve");
        av.push_back((char*)work.c_str());
        av.push_back(nullptr);
        execve(av[0], av.data(), environ);
        _exit(127);
    }
    close(pin[0]); close(pout[1]);
    r.to = fdopen(pin[1], "w"); r.from = fdopen(pout[0], "r"); r.pid = pid;
    setvbuf(r.to, nullptr, _IOLBF, 0);
    std::string line = waitline(r.from);
    if (line.find("ready") == std::string::npos) {
        LOG_ERROR("zimage extern: runner did not start (%s)", line.c_str());
        kill(pid, SIGKILL); return false;
    }
    return true;
}

// Anima/MOSS dit/109: the v69 DSP/HMX state is per-process and leaks across images when the
// child runner is reused -- the 2nd image of the same backend process came out deterministic
// QR noise (identical v_rms 18.6->53.7). Kill the child at the start of every new image so
// mega_open / HMX pool / VTCM tables start clean (~0.3s, negligible vs ~76s render).
static void stop_runner() {
    std::lock_guard<std::mutex> lk(S.mu);
    if (S.pid > 0) {
        kill(S.pid, SIGKILL);
        waitpid(S.pid, nullptr, 0);
        S.pid = -1;
    }
    if (S.to) { fclose(S.to); S.to = nullptr; }
    if (S.from) { fclose(S.from); S.from = nullptr; }
    S_live = false;
}

static bool ensure_runner() {    std::lock_guard<std::mutex> lk(S.mu);
    if (S_live && S.pid > 0 && kill(S.pid, 0) == 0) return true;
    S_live = false;
    if (!spawn(S)) return false;
    S_live = true;
    return true;
}

// One DiT call: write inputs, wait for v.bin, return velocity.
// x: [C,H,W] fp32 (ggml order [W,H,C] in ne[0..2]); timesteps: 1 scalar (1000-t);
// context: [T,2560] fp32 (Qwen3-4B hidden, already cap-normalized? no — raw).
static bool call_dit(const sd::Tensor<float>& x, const sd::Tensor<float>& timesteps,
                     const sd::Tensor<float>& context, sd::Tensor<float>& out) {
    if (!ensure_runner()) return false;
    const auto& xs = x.shape();
    const auto& cs = context.shape();
    const int W = (int)xs[0], H = (int)(xs.size() > 1 ? xs[1] : 1), C = (int)(xs.size() > 2 ? xs[2] : 1);
    const int T = (int)(cs.size() > 1 ? cs[1] : cs[0]);
    const std::string d = S.dir;
    if (!writef(d + "/x.bin", x.data(), (size_t)x.numel() * 4) ||
        !write_shape(d + "/x.shape", {W, H, C}) ||
        !writef(d + "/t.bin", timesteps.data(), (size_t)timesteps.numel() * 4) ||
        !writef(d + "/ctx.bin", context.data(), (size_t)context.numel() * 4) ||
        !write_shape(d + "/ctx.shape", {T, 2560})) {
        LOG_ERROR("zimage extern: cannot write inputs to %s", d.c_str()); return false;
    }
    // clear previous outputs and signal ready
    unlink((d + "/v.bin").c_str()); unlink((d + "/done").c_str());
    FILE* rd = fopen((d + "/ready").c_str(), "w"); if (rd) fclose(rd);
    // wait for done
    double t0 = now_ms();
    while (access((d + "/done").c_str(), F_OK) != 0) {
        if (now_ms() - t0 > 600000) { LOG_ERROR("zimage extern: DiT timed out"); return false; }
        usleep(2000);
    }
    FILE* f = fopen((d + "/v.bin").c_str(), "rb");
    if (!f) { LOG_ERROR("zimage extern: no velocity"); return false; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n != (long)C * H * W * 4) { fclose(f); LOG_ERROR("zimage extern: short velocity %ld", n); return false; }
    // ⚠ Match x's EXACT shape (Z-Image latent is [W,H,C,1], 4-D ggml order). The runner writes
    // velocity C-first [C][H][W] (same layout as AnimaExtern's v), which is contiguous and
    // identical to x's element order — just give it x's shape, like dit/109 does.
    out = sd::Tensor<float>(xs);
    size_t got = fread(out.data(), 4, (size_t)C * H * W, f); fclose(f);
    unlink((d + "/done").c_str()); unlink((d + "/ready").c_str());
    return got == (size_t)C * H * W;
}

// Entry point called from ZImageRunner::compute — signature matches the ggml path.
inline sd::Tensor<float> compute(const sd::Tensor<float>& x,
                                 const sd::Tensor<float>& timesteps,
                                 const sd::Tensor<float>& context) {
    // First DiT step of a new image has sigma=0 (or 1000-sigma=1000); intermediate steps are 52..997.
    if (timesteps.numel() > 0 && (timesteps.data()[0] < 1.f || timesteps.data()[0] > 999.f)) stop_runner();
    sd::Tensor<float> out;
    if (!call_dit(x, timesteps, context, out)) {
        LOG_ERROR("zimage extern: DiT call failed; killing runner for a clean retry next picture");
        if (S.pid > 0) kill(S.pid, SIGKILL);
        S_live = false;
    }
    return out;
}

}  // namespace ZImageExtern
