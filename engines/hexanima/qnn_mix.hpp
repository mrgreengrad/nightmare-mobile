#pragma once
// qnn_mix.hpp -- QNN HTP W8A8 bridge for the Z-Image runner on SM7475 / v69.
//
// Adapted to THIS device's measured constraints (not copied from any upstream sample):
//   * Android's linker ignores LD_LIBRARY_PATH for app processes, so libQnnHtpV69Stub.so
//     and libcdsprpc.so are preloaded by ABSOLUTE path with RTLD_GLOBAL before backendCreate.
//   * ADSP_LIBRARY_PATH uses ';' (not ':') so fastrpc finds libQnnHtpV69Skel.so.
//   * Buckets are fixed-shape (seq=384 / 1152), one context per (block, bucket).
//   * Activation bridge between our pinned DDR blob and QNN uses the exact crouton fp16
//     tile layout of kern.c::k_rmsmod_s: [ns][NCB=120][1024 u16], tile = [p=16][r=2][c=32].
#ifndef ZIMAGE_QNN_MIX_HPP
#define ZIMAGE_QNN_MIX_HPP

#include <dlfcn.h>
#include <dirent.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

namespace zqnn {

static QNN_INTERFACE_VER_TYPE qi;
static QNN_SYSTEM_INTERFACE_VER_TYPE qsi;

static void qnnLogCb(const char *fmt, QnnLog_Level_t level, uint64_t ts, va_list va) {
  (void)level; (void)ts;
  vfprintf(stderr, fmt, va);
  fflush(stderr);
}
static Qnn_LogHandle_t g_logh = nullptr;
static uint32_t elems(const Qnn_Tensor_t &t) {
  uint32_t rank = t.version == QNN_TENSOR_VERSION_1 ? t.v1.rank : t.v2.rank;
  const uint32_t *d = t.version == QNN_TENSOR_VERSION_1 ? t.v1.dimensions : t.v2.dimensions;
  uint32_t n = 1; for (uint32_t i = 0; i < rank; i++) n *= d[i]; return n;
}
static uint32_t dtype(const Qnn_Tensor_t &t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType;
}
static void setBuf(Qnn_Tensor_t &t, void *p, uint32_t bytes) {
  if (t.version == QNN_TENSOR_VERSION_1) {
    t.v1.memType = QNN_TENSORMEMTYPE_RAW; t.v1.clientBuf.data = p; t.v1.clientBuf.dataSize = bytes;
  } else {
    t.v2.memType = QNN_TENSORMEMTYPE_RAW; t.v2.clientBuf.data = p; t.v2.clientBuf.dataSize = bytes;
  }
}
static std::vector<uint8_t> readFile(const std::string &p) {
  FILE *f = fopen(p.c_str(), "rb"); std::vector<uint8_t> v;
  if (!f) return v;
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  v.resize(n);
  if (fread(v.data(), 1, n, f) != (size_t)n) v.clear();
  fclose(f); return v;
}
static inline float f16_to_f32(uint16_t h) {
  uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  uint32_t u;
  if (e == 0) {
    if (!m) { u = s; }
    else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu;
           u = s | ((e + 112u) << 23) | (m << 13); }
  } else if (e == 31) { u = s | 0x7f800000u | (m << 13); }
  else { u = s | ((e + 112u) << 23) | (m << 13); }
  float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_f16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000u, e = (u >> 23) & 0xffu, m = u & 0x7fffffu;
  if (e == 255) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
  int ne = (int)e - 112;
  if (ne >= 31) return (uint16_t)(s | 0x7c00u);
  if (ne <= 0) {
    if (ne < -10) return (uint16_t)s;
    m |= 0x800000u; int sh = 14 - ne;
    return (uint16_t)(s | ((m >> sh) + ((m >> (sh - 1)) & 1u)));
  }
  uint16_t r = (uint16_t)(s | ((uint32_t)ne << 10) | (m >> 13));
  if (m & 0x1000u) r++;
  return r;
}

// crouton fp16 [ns][NCB=120][1024 u16] -> row-major fp32 [T][DIM=3840]
static void crouton_to_rows(const uint16_t *src, float *dst, int T, int NCB = 120, int DIM = 3840) {
  const int ns = T / 32;
  for (int s = 0; s < ns; s++)
    for (int cb = 0; cb < NCB; cb++)
      for (int p = 0; p < 16; p++) {
        const uint16_t *v = src + ((size_t)s * NCB + cb) * 1024 + p * 64;
        for (int c = 0; c < 32; c++) {
          dst[(s * 32 + 2 * p) * DIM + cb * 32 + c] = f16_to_f32(v[c]);
          dst[(s * 32 + 2 * p + 1) * DIM + cb * 32 + c] = f16_to_f32(v[32 + c]);
        }
      }
}
// row-major fp32 [T][DIM=3840] -> crouton fp16 [ns][NCB=120][1024 u16]
static void rows_to_crouton(const float *src, uint16_t *dst, int T, int NCB = 120, int DIM = 3840) {
  const int ns = T / 32;
  for (int s = 0; s < ns; s++)
    for (int cb = 0; cb < NCB; cb++)
      for (int p = 0; p < 16; p++) {
        uint16_t *v = dst + ((size_t)s * NCB + cb) * 1024 + p * 64;
        for (int c = 0; c < 32; c++) {
          v[c] = f32_to_f16(src[(s * 32 + 2 * p) * DIM + cb * 32 + c]);
          v[32 + c] = f32_to_f16(src[(s * 32 + 2 * p + 1) * DIM + cb * 32 + c]);
        }
      }
}

typedef std::unordered_map<std::string, struct Graph> QnnGraphMap;

struct Graph {
  Qnn_ContextHandle_t ctx = nullptr;
  Qnn_GraphHandle_t graph = nullptr;
  std::vector<Qnn_Tensor_t> in, out;
  std::vector<std::vector<uint32_t>> dims;  // backing storage for reconstructed dynamic IO dims
  std::vector<std::vector<uint8_t>> ibuf, obuf;
  bool ready = false;
};

class Mix {
 public:
  bool ready = false;
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;
  std::string runtimeDir, backendPath, systemPath;

  bool init(const std::string &rt, const std::string &be, const std::string &sy) {
    if (ready) return true;
    runtimeDir = rt; backendPath = be; systemPath = sy;
    // ADSP_LIBRARY_PATH: ';' separated, fastrpc reads it once per process.
    std::string adsp = rt + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
    setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
    for (const char *c : {"libcdsprpc.so", "/vendor/lib64/libcdsprpc.so",
                          "libadsprpc.so", "/vendor/lib64/libadsprpc.so"})
      if (dlopen(c, RTLD_NOW | RTLD_GLOBAL)) break;
    DIR *d = opendir(rt.c_str());
    if (d) {
      struct dirent *e;
      while ((e = readdir(d))) {
        std::string n = e->d_name;
        if (n.rfind("libQnnHtpV", 0) != 0 || n.find("Skel") != std::string::npos) continue;
        dlopen((rt + "/" + n).c_str(), RTLD_NOW | RTLD_GLOBAL);
      }
      closedir(d);
    }
    void *hb = dlopen(be.c_str(), RTLD_NOW | RTLD_LOCAL);
    void *hs = dlopen(sy.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!hb || !hs) { fprintf(stderr, "QNNMIX dlopen failed: %s\n", dlerror()); return false; }
    typedef Qnn_ErrorHandle_t (*GetP)(const QnnInterface_t ***, uint32_t *);
    typedef Qnn_ErrorHandle_t (*GetSP)(const QnnSystemInterface_t ***, uint32_t *);
    const QnnInterface_t **provs = nullptr; uint32_t np = 0;
    if (((GetP)dlsym(hb, "QnnInterface_getProviders"))(&provs, &np) != QNN_SUCCESS || !np) return false;
    qi = provs[0]->QNN_INTERFACE_VER_NAME;
    const QnnSystemInterface_t **sprovs = nullptr; uint32_t nsp = 0;
    if (((GetSP)dlsym(hs, "QnnSystemInterface_getProviders"))(&sprovs, &nsp) != QNN_SUCCESS || !nsp) return false;
    qsi = sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
    if (qi.logCreate) { if (qi.logCreate(qnnLogCb, QNN_LOG_LEVEL_INFO, &g_logh) != QNN_SUCCESS) g_logh = nullptr; }
    Qnn_ErrorHandle_t bcr = qi.backendCreate(g_logh, nullptr, &backend);
    if (bcr != QNN_SUCCESS) { fprintf(stderr, "QNNMIX backendCreate fail 0x%lx\n", (unsigned long)bcr); return false; }
    if (qi.deviceCreate(nullptr, nullptr, &device) != QNN_SUCCESS) return false;
    QnnDevice_Infrastructure_t infra = nullptr;
    if (qi.deviceGetInfrastructure && qi.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
      auto *hi = (QnnHtpDevice_Infrastructure_t *)infra;
      uint32_t pid = 0;
      if (hi->perfInfra.createPowerConfigId(0, 0, &pid) == QNN_SUCCESS) {
        QnnHtpPerfInfrastructure_PowerConfig_t dc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        dc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        auto &cfg = dc.dcvsV3Config;
        cfg.contextId = pid; cfg.setDcvsEnable = 1; cfg.dcvsEnable = 0;
        cfg.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
        cfg.setSleepLatency = 1; cfg.sleepLatency = 40; cfg.setSleepDisable = 1; cfg.sleepDisable = 1;
        cfg.setBusParams = 1; cfg.busVoltageCornerMin = cfg.busVoltageCornerTarget = cfg.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        cfg.setCoreParams = 1; cfg.coreVoltageCornerMin = cfg.coreVoltageCornerTarget = cfg.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
        QnnHtpPerfInfrastructure_PowerConfig_t rc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        rc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
        rc.rpcControlLatencyConfig = 100;
        const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs[] = {&dc, &rc, nullptr};
        hi->perfInfra.setPowerConfig(pid, cfgs);
      }
    }
    ready = true;
    return true;
  }

  bool load(const std::string &path, Graph &g) {
    if (!ready) return false;
    auto bin = readFile(path);
    if (bin.empty()) { fprintf(stderr, "QNNMIX cannot read %s\n", path.c_str()); return false; }
    QnnSystemContext_Handle_t sh = nullptr;
    if (qsi.systemContextCreate(&sh) != QNN_SUCCESS) { fprintf(stderr, "QNNMIX sysCreate fail\n"); return false; }
    const QnnSystemContext_BinaryInfo_t *bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
    auto sgr = qsi.systemContextGetBinaryInfo(sh, bin.data(), bin.size(), &bi, &bis);
    if (sgr != QNN_SUCCESS) { fprintf(stderr, "QNNMIX getBinaryInfo fail 0x%lx size=%zu\n", (unsigned long)sgr, bin.size()); return false; }
    const QnnSystemContext_GraphInfo_t *gi = nullptr;
    if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) gi = bi->contextBinaryInfoV1.graphs;
    else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) gi = bi->contextBinaryInfoV2.graphs;
    else gi = bi->contextBinaryInfoV3.graphs;
    const char *gname; uint32_t nin, nout; Qnn_Tensor_t *gin, *gout;
    if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) { auto &v = gi->graphInfoV1; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
    else if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) { auto &v = gi->graphInfoV2; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
    else { auto &v = gi->graphInfoV3; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
    auto ccr2 = qi.contextCreateFromBinary(backend, device, nullptr, bin.data(), bin.size(), &g.ctx, nullptr);
    if (ccr2 != QNN_SUCCESS) { fprintf(stderr, "QNNMIX single contextCreateFromBinary fail 0x%lx size=%zu\n", (unsigned long)ccr2, bin.size()); return false; }
    auto grr = qi.graphRetrieve(g.ctx, gname, &g.graph);
    if (grr != QNN_SUCCESS) { fprintf(stderr, "QNNMIX graphRetrieve %s fail 0x%lx\n", gname, (unsigned long)grr); return false; }
    g.in.assign(gin, gin + nin); g.out.assign(gout, gout + nout);
    g.ibuf.resize(nin); g.obuf.resize(nout);
    for (uint32_t i = 0; i < nin; i++) {
      uint32_t bytes = elems(g.in[i]) * (dtype(g.in[i]) == QNN_DATATYPE_FLOAT_16 ? 2 : 4);
      g.ibuf[i].resize(bytes); setBuf(g.in[i], g.ibuf[i].data(), bytes);
    }
    for (uint32_t i = 0; i < nout; i++) {
      uint32_t bytes = elems(g.out[i]) * (dtype(g.out[i]) == QNN_DATATYPE_FLOAT_16 ? 2 : 4);
      g.obuf[i].resize(bytes); setBuf(g.out[i], g.obuf[i].data(), bytes);
    }
    g.ready = true;
    fprintf(stderr, "QNNMIX loaded %s graph=%s in=%u out=%u\n", path.c_str(), gname, nin, nout);
    return true;
  }

  // Full teardown: release QNN contexts, device and backend so the CDSP HMX
  // resources are free for the unsigned mega skel (v69 mutual exclusion).
  void releaseAll(Graph *pre, Graph *post, int n, Graph *extra = nullptr) {
    auto drop = [&](Graph *g) {
      if (g->ctx && qi.contextFree) qi.contextFree(g->ctx, nullptr);
      g->ctx = nullptr; g->graph = nullptr; g->ready = false;
      g->in.clear(); g->out.clear(); g->ibuf.clear(); g->obuf.clear();
    };
    for (int i = 0; i < n; i++) { drop(&pre[i]); drop(&post[i]); }
    if (extra) drop(extra);
    if (device && qi.deviceFree) qi.deviceFree(device);
    if (backend && qi.backendFree) qi.backendFree(backend);
    device = nullptr; backend = nullptr; ready = false;
    fprintf(stderr, "QNNMIX teardown done\n");
  }

  // ins/outs are fp32 row-major; QNN tensor IO is fp32 (preserve_io_datatype).
  bool run(Graph &g, const std::vector<const float *> &ins, std::vector<float *> &outs, double *ms = nullptr) {
    if (!g.ready || ins.size() != g.in.size() || outs.size() != g.out.size()) {
      fprintf(stderr, "QNNMIX run mismatch ready=%d in=%zu/%zu out=%zu/%zu\n",
              (int)g.ready, ins.size(), g.in.size(), outs.size(), g.out.size());
      return false;
    }
    for (size_t i = 0; i < ins.size(); i++)
      memcpy(g.ibuf[i].data(), ins[i], g.ibuf[i].size());
    auto t0 = std::chrono::steady_clock::now();
    Qnn_ErrorHandle_t er = qi.graphExecute(g.graph, g.in.data(), (uint32_t)g.in.size(),
                                           g.out.data(), (uint32_t)g.out.size(), nullptr, nullptr);
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (er != QNN_SUCCESS) {
      fprintf(stderr, "QNNMIX graphExecute 0x%lx nin=%zu nout=%zu in0bytes=%u out0bytes=%u\n",
              (unsigned long)er, g.in.size(), g.out.size(),
              g.in.empty() ? 0u : (uint32_t)g.ibuf[0].size(), g.out.empty() ? 0u : (uint32_t)g.obuf[0].size());
      return false;
    }
    for (size_t i = 0; i < outs.size(); i++)
      memcpy(outs[i], g.obuf[i].data(), g.obuf[i].size());
    return true;
  }

  // Load ONE context binary containing multiple graphs (shared weights across
  // shape buckets / blocks), retrieving every graph by name.
  bool loadGroup(const std::string &path, QnnGraphMap &gm) {
    if (!ready) return false;
    auto bin = readFile(path);
    if (bin.empty()) { fprintf(stderr, "QNNMIX cannot read %s\n", path.c_str()); return false; }
    QnnSystemContext_Handle_t sh = nullptr;
    if (qsi.systemContextCreate(&sh) != QNN_SUCCESS) return false;
    const QnnSystemContext_BinaryInfo_t *bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
    if (qsi.systemContextGetBinaryInfo(sh, bin.data(), bin.size(), &bi, &bis) != QNN_SUCCESS) return false;
    uint32_t ng = 0;
    const QnnSystemContext_GraphInfo_t *gi = nullptr;
    if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) { ng = bi->contextBinaryInfoV1.numGraphs; gi = bi->contextBinaryInfoV1.graphs; }
    else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) { ng = bi->contextBinaryInfoV2.numGraphs; gi = bi->contextBinaryInfoV2.graphs; }
    else { ng = bi->contextBinaryInfoV3.numGraphs; gi = bi->contextBinaryInfoV3.graphs; }
    if (!gi || !ng) { fprintf(stderr, "QNNMIX no graphs in %s\n", path.c_str()); return false; }
    Qnn_ContextHandle_t ctx = nullptr;
    auto ccr = qi.contextCreateFromBinary(backend, device, nullptr, bin.data(), bin.size(), &ctx, nullptr);
    if (ccr != QNN_SUCCESS) { fprintf(stderr, "QNNMIX contextCreateFromBinary group fail 0x%lx size=%zu graphs=%u\n", (unsigned long)ccr, bin.size(), ng); return false; }
    int ok = 0;
    for (uint32_t k = 0; k < ng; k++) {
      const char *gname; uint32_t nin, nout; Qnn_Tensor_t *gin, *gout;
      if (gi[k].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) { auto &v = gi[k].graphInfoV1; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
      else if (gi[k].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) { auto &v = gi[k].graphInfoV2; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
      else { auto &v = gi[k].graphInfoV3; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
      Graph g; g.ctx = ctx;
      if (qi.graphRetrieve(ctx, gname, &g.graph) != QNN_SUCCESS) { fprintf(stderr, "QNNMIX graphRetrieve %s failed\n", gname); continue; }
      g.in.assign(gin, gin + nin); g.out.assign(gout, gout + nout);
      // QAIRT 2.50 context binary graphInfo reports only the primary input (x),
      // though gray1 dynamic graphs have 4 inputs: x[1,S,3840] mod[23040]
      // cos[1,S,30,64] sin[1,S,30,64]. Reconstruct the missing 3 tensor descriptors.
      if (nin == 1 && gname[0] == 'b' && g.in[0].version == QNN_TENSOR_VERSION_1) {
        uint32_t S = g.in[0].v1.rank >= 2 ? g.in[0].v1.dimensions[1] : 1152;
        g.dims = {{1, S, 3840}, {23040}, {1, S, 30, 64}, {1, S, 30, 64}};
        const char *names[4] = {"x", "mod", "cos", "sin"};
        Qnn_Tensor_t base = g.in[0];
        g.in.clear();
        for (int k = 0; k < 4; k++) {
          Qnn_Tensor_t t = base;
          t.v1.name = names[k];
          t.v1.dimensions = g.dims[k].data();
          t.v1.rank = (uint32_t)g.dims[k].size();
          g.in.push_back(t);
        }
        nin = 4;
      }
      g.ibuf.resize(nin); g.obuf.resize(nout);
      for (uint32_t i = 0; i < nin; i++) {
        g.ibuf[i].resize(elems(g.in[i]) * (dtype(g.in[i]) == QNN_DATATYPE_FLOAT_16 ? 2 : 4));
        setBuf(g.in[i], g.ibuf[i].data(), g.ibuf[i].size());
      }
      for (uint32_t i = 0; i < nout; i++) {
        g.obuf[i].resize(elems(g.out[i]) * (dtype(g.out[i]) == QNN_DATATYPE_FLOAT_16 ? 2 : 4));
        setBuf(g.out[i], g.obuf[i].data(), g.obuf[i].size());
      }
      g.ready = true;
      fprintf(stderr, "QNNMIX graph %s in=%u out=%u\n", gname, nin, nout);
      gm[gname] = std::move(g);
      ok++;
    }
    fprintf(stderr, "QNNMIX loaded group %s graphs=%d/%u\n", path.c_str(), ok, ng);
    return ok > 0;
  }

  bool runNamed(const std::string &name, const std::vector<const float *> &ins,
                std::vector<float *> &outs, double *ms = nullptr) {
    auto it = gm_lookup_->find(name);
    if (it == gm_lookup_->end()) {
      fprintf(stderr, "QNNMIX runNamed miss %s (n=%zu)\n", name.c_str(), gm_lookup_->size());
      return false;
    }
    return run(it->second, ins, outs, ms);
  }
  QnnGraphMap *gm_lookup_ = nullptr;
  void releaseGroup(QnnGraphMap &gm) {
    if (!gm.empty()) {
      Qnn_ContextHandle_t ctx = gm.begin()->second.ctx;
      if (ctx && qi.contextFree) qi.contextFree(ctx, nullptr);
      gm.clear();
    }
    if (device && qi.deviceFree) qi.deviceFree(device);
    if (backend && qi.backendFree) qi.backendFree(backend);
    device = nullptr; backend = nullptr; ready = false; gm_lookup_ = nullptr;
  }
};

}  // namespace zqnn
#endif
