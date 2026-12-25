// qnnprobe: minimal single-input/single-output QNN HTP context runner for the
// Level-0 MatMul probe (adapted from vaetile16.cpp, no tiling, no blending).
// usage: qnnprobe BACKEND.so SYSTEM.so CONTEXT.bin
// stdin: "run IN OUT" (fp32 raw in/out) -> prints "done <ms>"; "quit".
#include <dlfcn.h>
#include <dirent.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"

static QNN_INTERFACE_VER_TYPE qi;
static QNN_SYSTEM_INTERFACE_VER_TYPE qsi;

static bool check(Qnn_ErrorHandle_t e, const char* what) {
  if (e != QNN_SUCCESS) { fprintf(stderr, "ERROR %s: 0x%lx\n", what, (unsigned long)e); return false; }
  return true;
}
static std::vector<uint8_t> readFile(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb"); std::vector<uint8_t> v;
  if (!f) return v;
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  v.resize(n);
  if (fread(v.data(), 1, n, f) != (size_t)n) v.clear();
  fclose(f); return v;
}
static void setBuf(Qnn_Tensor_t& t, void* data, uint32_t bytes) {
  if (t.version == QNN_TENSOR_VERSION_1) {
    t.v1.memType = QNN_TENSORMEMTYPE_RAW; t.v1.clientBuf.data = data; t.v1.clientBuf.dataSize = bytes;
  } else {
    t.v2.memType = QNN_TENSORMEMTYPE_RAW; t.v2.clientBuf.data = data; t.v2.clientBuf.dataSize = bytes;
  }
}
static uint32_t tElems(const Qnn_Tensor_t& t) {
  uint32_t rank = t.version == QNN_TENSOR_VERSION_1 ? t.v1.rank : t.v2.rank;
  const uint32_t* d = t.version == QNN_TENSOR_VERSION_1 ? t.v1.dimensions : t.v2.dimensions;
  uint32_t n = 1; for (uint32_t i = 0; i < rank; i++) n *= d[i]; return n;
}
static uint32_t tType(const Qnn_Tensor_t& t) {
  return t.version == QNN_TENSOR_VERSION_1 ? t.v1.dataType : t.v2.dataType;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: qnnprobe BACKEND SYSTEM CONTEXT.bin [RUNTIME_DIR]\n"); return 2; }
  // ⚠ Android's linker ignores LD_LIBRARY_PATH for app processes: libQnnHtp.so
  // dlopens libQnnHtpV<arch>Stub.so by BARE name. Preload the host-side stub and
  // fastrpc client by ABSOLUTE path before dlopen'ing the backend (nmqnn.cpp lesson).
  std::string rt = argc > 4 ? argv[4] : "";
  if (rt.empty()) {
    std::string b = argv[1]; auto p = b.find_last_of('/');
    if (p != std::string::npos) rt = b.substr(0, p);
  }
  if (!rt.empty()) {
    std::string adsp = rt + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
    setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1);
    for (const char* c : {"libcdsprpc.so", "/vendor/lib64/libcdsprpc.so",
                          "libadsprpc.so", "/vendor/lib64/libadsprpc.so"})
      if (dlopen(c, RTLD_NOW | RTLD_GLOBAL)) break;
    DIR* d = opendir(rt.c_str());
    if (d) {
      struct dirent* e;
      while ((e = readdir(d))) {
        std::string n = e->d_name;
        if (n.rfind("libQnnHtpV", 0) != 0 || n.find("Skel") != std::string::npos) continue;
        if (!dlopen((rt + "/" + n).c_str(), RTLD_NOW | RTLD_GLOBAL))
          fprintf(stderr, "preload skipped %s: %s\n", n.c_str(), dlerror());
      }
      closedir(d);
    }
  }
  void* hb = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  void* hs = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!hb || !hs) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
  typedef Qnn_ErrorHandle_t (*GetP)(const QnnInterface_t***, uint32_t*);
  typedef Qnn_ErrorHandle_t (*GetSP)(const QnnSystemInterface_t***, uint32_t*);
  const QnnInterface_t** provs = nullptr; uint32_t np = 0;
  if (!check(((GetP)dlsym(hb, "QnnInterface_getProviders"))(&provs, &np), "getProviders")) return 1;
  qi = provs[0]->QNN_INTERFACE_VER_NAME;
  const QnnSystemInterface_t** sprovs = nullptr; uint32_t nsp = 0;
  if (!check(((GetSP)dlsym(hs, "QnnSystemInterface_getProviders"))(&sprovs, &nsp), "getSystemProviders")) return 1;
  qsi = sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  Qnn_BackendHandle_t backend = nullptr;
  if (!check(qi.backendCreate(nullptr, nullptr, &backend), "backendCreate")) return 1;
  Qnn_DeviceHandle_t device = nullptr;
  if (!check(qi.deviceCreate(nullptr, nullptr, &device), "deviceCreate")) return 1;
  QnnDevice_Infrastructure_t infra = nullptr;
  if (qi.deviceGetInfrastructure && qi.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
    auto* hi = (QnnHtpDevice_Infrastructure_t*)infra;
    uint32_t pid = 0;
    if (hi->perfInfra.createPowerConfigId(0, 0, &pid) == QNN_SUCCESS) {
      QnnHtpPerfInfrastructure_PowerConfig_t dc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
      dc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
      auto& d = dc.dcvsV3Config;
      d.contextId = pid; d.setDcvsEnable = 1; d.dcvsEnable = 0;
      d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
      d.setSleepLatency = 1; d.sleepLatency = 40; d.setSleepDisable = 1; d.sleepDisable = 1;
      d.setBusParams = 1; d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      d.setCoreParams = 1; d.coreVoltageCornerMin = d.coreVoltageCornerTarget = d.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
      QnnHtpPerfInfrastructure_PowerConfig_t rc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
      rc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
      rc.rpcControlLatencyConfig = 100;
      const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dc, &rc, nullptr};
      hi->perfInfra.setPowerConfig(pid, cfgs);
    }
  }
  std::vector<uint8_t> bin = readFile(argv[3]);
  if (bin.empty()) { fprintf(stderr, "cannot read %s\n", argv[3]); return 1; }
  QnnSystemContext_Handle_t sh = nullptr;
  if (!check(qsi.systemContextCreate(&sh), "systemContextCreate")) return 1;
  const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
  if (!check(qsi.systemContextGetBinaryInfo(sh, bin.data(), bin.size(), &bi, &bis), "getBinaryInfo")) return 1;
  const QnnSystemContext_GraphInfo_t* g = nullptr;
  if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) g = bi->contextBinaryInfoV1.graphs;
  else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) g = bi->contextBinaryInfoV2.graphs;
  else g = bi->contextBinaryInfoV3.graphs;
  const char* gname; uint32_t nin, nout; Qnn_Tensor_t *gin, *gout;
  if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) { auto& v = g->graphInfoV1; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
  else if (g->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) { auto& v = g->graphInfoV2; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
  else { auto& v = g->graphInfoV3; gname = v.graphName; nin = v.numGraphInputs; gin = v.graphInputs; nout = v.numGraphOutputs; gout = v.graphOutputs; }
  Qnn_ContextHandle_t ctx = nullptr; Qnn_GraphHandle_t graph = nullptr;
  if (!check(qi.contextCreateFromBinary(backend, device, nullptr, bin.data(), bin.size(), &ctx, nullptr), "contextCreateFromBinary")) return 1;
  if (!check(qi.graphRetrieve(ctx, gname, &graph), "graphRetrieve")) return 1;
  if (nin != 1 || nout != 1) { fprintf(stderr, "expected 1 input and 1 output\n"); return 1; }
  Qnn_Tensor_t tin = gin[0], tout = gout[0];
  uint32_t ni = tElems(tin), no = tElems(tout);
  bool in16 = tType(tin) == QNN_DATATYPE_FLOAT_16, out16 = tType(tout) == QNN_DATATYPE_FLOAT_16;
  std::vector<uint8_t> ibuf(ni * (in16 ? 2 : 4)), obuf(no * (out16 ? 2 : 4));
  setBuf(tin, ibuf.data(), ibuf.size()); setBuf(tout, obuf.data(), obuf.size());
  fprintf(stderr, "qnnprobe: graph=%s in=%u (%s) out=%u (%s)\n", gname, ni, in16 ? "fp16" : "fp32", no, out16 ? "fp16" : "fp32");
  // Derive the probe input/output from the context path (probe_S.bin -> input_S.bin / out_S.bin),
  // so the binary can ride on vaetile16's app-spawned protocol: "run Z W H OUT".
  std::string ctxpath = argv[3], derivedIn = ctxpath, derivedOut;
  auto pslash = derivedIn.find_last_of('/');
  std::string dir = pslash == std::string::npos ? "" : derivedIn.substr(0, pslash + 1);
  std::string base = pslash == std::string::npos ? derivedIn : derivedIn.substr(pslash + 1);
  if (base.rfind("probe_", 0) == 0) {
    auto dot = base.find('.');
    std::string tag = base.substr(6, dot == std::string::npos ? dot : dot - 6);
    // probe_<tag>.bin -> input_<tag>.bin / out_<tag>.bin (L0, L1a, L1b all share this rule)
    derivedIn  = dir + "input_" + tag + ".bin";
    derivedOut = dir + "out_" + tag + ".bin";
  }
  printf("ready\n"); fflush(stdout);
  // Self-test immediately after ready: 5 graphExecute calls, timings + output to
  // stderr (vaetile16.log), immune to the parent's stdin command timing.
  {
    auto b = readFile(derivedIn);
    if (b.size() != (size_t)ni * 4) {
      fprintf(stderr, "SELFTEST bad input %s size=%zu need=%u\n", derivedIn.c_str(), b.size(), ni * 4);
    } else {
      const float* fp = (const float*)b.data();
      if (in16) { __fp16* d = (__fp16*)ibuf.data(); for (uint32_t i = 0; i < ni; i++) d[i] = (__fp16)fp[i]; }
      else memcpy(ibuf.data(), b.data(), (size_t)ni * 4);
      for (int it = 0; it < 5; ++it) {
        auto s0 = std::chrono::steady_clock::now();
        Qnn_ErrorHandle_t er = qi.graphExecute(graph, &tin, 1, &tout, 1, nullptr, nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        fprintf(stderr, "QNNPROBE_SELFTEST it=%d ms=%.2f rc=0x%lx\n", it, ms, (unsigned long)er);
        if (er != QNN_SUCCESS) break;
        if (it == 0) {
          std::vector<float> o(no);
          if (out16) { const __fp16* sp = (const __fp16*)obuf.data(); for (uint32_t i = 0; i < no; i++) o[i] = (float)sp[i]; }
          else memcpy(o.data(), obuf.data(), (size_t)no * 4);
          double ss = 0; for (uint32_t i = 0; i < no; i++) ss += (double)o[i] * o[i];
          FILE* f = fopen(derivedOut.c_str(), "wb"); if (f) { fwrite(o.data(), 4, no, f); fclose(f); }
          fprintf(stderr, "QNNPROBE_SELFTEST wrote %s rms=%.3f\n", derivedOut.c_str(), sqrt(ss / no));
        }
      }
      fflush(stderr);
    }
  }
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream ss(line); std::string cmd, a1, a2, a3, a4;
    ss >> cmd >> a1 >> a2 >> a3 >> a4;
    if (cmd == "quit") break;
    if (cmd != "run") continue;
    // "run IN OUT" (standalone) or "run Z W H OUT" (vaetile16 protocol)
    std::string fi = a4.empty() ? a1 : derivedIn;
    std::string fo = a4.empty() ? a2 : (derivedIn.rfind("input_", 0) == 0
        ? derivedIn.substr(0, derivedIn.find_last_of('/') + 1) + "out_" + derivedIn.substr(6) : a4);
    auto b = readFile(fi);
    if (b.size() != (size_t)ni * 4) { fprintf(stderr, "bad input size %zu (need %u)\n", b.size(), ni * 4); printf("error\n"); fflush(stdout); continue; }
    const float* fp = (const float*)b.data();
    if (in16) { __fp16* d = (__fp16*)ibuf.data(); for (uint32_t i = 0; i < ni; i++) d[i] = (__fp16)fp[i]; }
    else memcpy(ibuf.data(), b.data(), (size_t)ni * 4);
    auto s0 = std::chrono::steady_clock::now();
    Qnn_ErrorHandle_t er = qi.graphExecute(graph, &tin, 1, &tout, 1, nullptr, nullptr);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
    if (er != QNN_SUCCESS) { fprintf(stderr, "execute error 0x%lx\n", (unsigned long)er); printf("error\n"); fflush(stdout); continue; }
    std::vector<float> o(no);
    if (out16) { const __fp16* sp = (const __fp16*)obuf.data(); for (uint32_t i = 0; i < no; i++) o[i] = (float)sp[i]; }
    else memcpy(o.data(), obuf.data(), (size_t)no * 4);
    FILE* f = fopen(fo.c_str(), "wb"); fwrite(o.data(), 4, no, f); fclose(f);
    if (!a4.empty()) {  // vaetile16 caller expects a [3,H,W] fp32 image at a4
      size_t dummy = (size_t)3 * atoi(a2.c_str()) * atoi(a3.c_str());
      std::vector<float> z(dummy, 0.f);
      FILE* g = fopen(a4.c_str(), "wb"); if (g) { fwrite(z.data(), 4, dummy, g); fclose(g); }
    }
    printf("done %.2f\n", ms); fflush(stdout);
  }
  return 0;
}
