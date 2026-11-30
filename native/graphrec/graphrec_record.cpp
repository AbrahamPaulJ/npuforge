// graphrec_record: run a QNN model library's QnnModel_composeGraphs against a fake
// QNN interface and write every graph, tensor (with its static bytes) and node to a
// recording that graphrec_replay can feed to any real backend, on any CPU arch.
//
// usage: graphrec_record <model.so> <out.qgr>
//   The model lib runs exactly as under qnn-context-binary-generator: npuforge
//   template libs read their weights from $QNN_TPL_PACK while composing.
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/time.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <unordered_map>
#include <vector>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "graphrec_format.hpp"

using namespace graphrec;

typedef struct GraphInfo {
  Qnn_GraphHandle_t graph;
  char* graphName;
  Qnn_Tensor_t* inputTensors;
  uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors;
  uint32_t numOutputTensors;
} GraphInfo_t;
typedef struct GraphConfigInfo {
  char* graphName;
  const QnnGraph_Config_t** graphConfigs;
} GraphConfigInfo_t;
typedef int (*ComposeFn)(Qnn_BackendHandle_t, QNN_INTERFACE_VER_TYPE, Qnn_ContextHandle_t,
                         const GraphConfigInfo_t**, const uint32_t, GraphInfo_t***, uint32_t*,
                         bool, QnnLog_Callback_t, QnnLog_Level_t);

[[noreturn]] static void die(const char* fmt, ...) {
  va_list a;
  va_start(a, fmt);
  fprintf(stderr, "[graphrec] FATAL: ");
  vfprintf(stderr, fmt, a);
  fprintf(stderr, "\n");
  va_end(a);
  exit(1);
}

// ---------------------------------------------------------------- output
struct Buf {
  std::vector<uint8_t> b;
  void raw(const void* p, size_t n) {
    const uint8_t* c = (const uint8_t*)p;
    b.insert(b.end(), c, c + n);
  }
  void pad8() {
    while (b.size() % 8) b.push_back(0);
  }
  void u32(uint32_t v) { raw(&v, 4); }
  void i32(int32_t v) { raw(&v, 4); }
  void u64(uint64_t v) { raw(&v, 8); }
  void f32(float v) { raw(&v, 4); }
  void arr(const void* p, size_t n) {
    pad8();
    if (n) raw(p, n);
    pad8();
  }
  void str(const char* s) {
    if (!s) {
      u32(kNullStr);
      return;
    }
    uint32_t n = (uint32_t)strlen(s);
    u32(n);
    pad8();
    raw(s, n + 1);
    pad8();
  }
};

static FILE* g_out = nullptr;
static uint64_t g_pos = 0;
static void outRaw(const void* p, size_t n) {
  if (n && fwrite(p, 1, n, g_out) != n) die("write failed at offset %llu", (unsigned long long)g_pos);
  g_pos += n;
}
static void outPad(size_t align) {
  static const uint8_t zeros[64] = {0};
  size_t r = g_pos % align;
  if (r) outRaw(zeros, align - r);
}
// Every flush ends on an 8-byte boundary, so each Buf starts 8-aligned in the file and
// its internal padding is absolute. The reader re-aligns to 8 after each DATA section.
static void flush(Buf& b) {
  outRaw(b.b.data(), b.b.size());
  b.b.clear();
  outPad(8);
}

// ---------------------------------------------------------------- tensors
struct Created {
  std::vector<uint8_t> meta;  // META bytes at creation
  const void* data = nullptr;
  uint32_t dataSize = 0;
};
static std::unordered_map<uint32_t, Created> g_created;  // recId -> creation
static uint32_t g_nextId = 1;
static uint64_t g_numTensors = 0, g_numNodes = 0, g_staticBytes = 0;
static std::vector<std::string> g_graphNames;
static bool g_pendingValidate = false;
static std::map<int, uint64_t> g_encodings;  // created tensors per quantization encoding (summary only)

static Qnn_TensorV2_t& tv(Qnn_Tensor_t& t) {
  // V1 is a layout prefix of V2; v2-only fields are touched only for version 2.
  if (t.version != QNN_TENSOR_VERSION_1 && t.version != QNN_TENSOR_VERSION_2)
    die("tensor version %d not supported", (int)t.version);
  return t.v2;
}

static uint64_t countBlocks(const Qnn_TensorV2_t& v, const uint32_t* blockSize) {
  uint64_t n = 1;
  for (uint32_t i = 0; i < v.rank; i++) {
    uint32_t bs = blockSize[i] ? blockSize[i] : 1;
    n *= (v.dimensions[i] + bs - 1) / bs;
  }
  return n;
}

static void writeQuant(Buf& b, const Qnn_TensorV2_t& v) {
  const Qnn_QuantizeParams_t& q = v.quantizeParams;
  b.u32((uint32_t)q.encodingDefinition);
  b.u32((uint32_t)q.quantizationEncoding);
  switch (q.quantizationEncoding) {
    case QNN_QUANTIZATION_ENCODING_UNDEFINED:
      break;
    case QNN_QUANTIZATION_ENCODING_SCALE_OFFSET:
      b.f32(q.scaleOffsetEncoding.scale);
      b.i32(q.scaleOffsetEncoding.offset);
      break;
    case QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET: {
      const Qnn_AxisScaleOffset_t& a = q.axisScaleOffsetEncoding;
      b.i32(a.axis);
      b.u32(a.numScaleOffsets);
      b.arr(a.scaleOffset, (size_t)a.numScaleOffsets * sizeof(Qnn_ScaleOffset_t));
      break;
    }
    case QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET:
      b.u32(q.bwScaleOffsetEncoding.bitwidth);
      b.f32(q.bwScaleOffsetEncoding.scale);
      b.i32(q.bwScaleOffsetEncoding.offset);
      break;
    case QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET: {
      const Qnn_BwAxisScaleOffset_t& a = q.bwAxisScaleOffsetEncoding;
      b.u32(a.bitwidth);
      b.i32(a.axis);
      b.u32(a.numElements);
      b.arr(a.scales, (size_t)a.numElements * 4);
      b.u32(a.offsets ? 1 : 0);
      if (a.offsets) b.arr(a.offsets, (size_t)a.numElements * 4);
      break;
    }
    case QNN_QUANTIZATION_ENCODING_BLOCK: {
      const Qnn_BlockEncoding_t& e = q.blockEncoding;
      b.arr(e.blockSize, (size_t)v.rank * 4);
      uint64_t n = countBlocks(v, e.blockSize);
      b.u32((uint32_t)n);
      b.arr(e.scaleOffset, n * sizeof(Qnn_ScaleOffset_t));
      break;
    }
    case QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION: {
      const Qnn_BlockwiseExpansion_t* e = q.blockwiseExpansion;
      if (!e) die("tensor %s: blockwise expansion without data", v.name);
      if ((uint32_t)e->axis >= v.rank) die("tensor %s: blockwise axis out of range", v.name);
      uint32_t nso = v.dimensions[e->axis];
      b.i32(e->axis);
      b.u32(nso);
      b.arr(e->scaleOffsets, (size_t)nso * sizeof(Qnn_ScaleOffset_t));
      b.u32(e->numBlocksPerAxis);
      b.u32(e->blockScaleBitwidth);
      b.u32((uint32_t)e->blockScaleStorageType);
      uint64_t ns = (uint64_t)nso * e->numBlocksPerAxis;
      b.u32((uint32_t)ns);
      size_t es = e->blockScaleStorageType == QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_16 ? 2 : 1;
      b.arr(e->blocksScale8, ns * es);
      break;
    }
    default:
      die("tensor %s: quantization encoding %d is not supported by graphrec", v.name,
          (int)q.quantizationEncoding);
  }
}

static void writeMeta(Buf& b, Qnn_Tensor_t& t) {
  Qnn_TensorV2_t& v = tv(t);
  b.u32((uint32_t)t.version);
  b.str(v.name);
  b.u32((uint32_t)v.type);
  b.u32((uint32_t)v.dataFormat);
  b.u32((uint32_t)v.dataType);
  b.u32(v.rank);
  b.arr(v.dimensions, (size_t)v.rank * 4);
  writeQuant(b, v);
  b.u32((uint32_t)v.memType);
  if (t.version == QNN_TENSOR_VERSION_2) {
    b.u32(v.isDynamicDimensions ? 1 : 0);
    if (v.isDynamicDimensions) b.arr(v.isDynamicDimensions, v.rank);
    b.u32((uint32_t)v.sparseParams.type);
    b.u32(v.sparseParams.hybridCoo.numSpecifiedElements);
    b.u32(v.sparseParams.hybridCoo.numSparseDimensions);
    b.u32(v.isProduced);
  } else {
    b.u32(0);
  }
}

// DATA section. Inline data is streamed straight from the source pointer.
static void writeData(Buf& b, Qnn_Tensor_t& t, const Created* created, uint32_t recId) {
  Qnn_TensorV2_t& v = tv(t);
  if (v.memType != QNN_TENSORMEMTYPE_RAW) die("tensor %s: memType %d not supported", v.name, (int)v.memType);
  uint32_t size = v.clientBuf.dataSize;
  const void* data = v.clientBuf.data;
  b.u64(size);
  if (!data) {
    b.u32(DATA_NULL);
    flush(b);
    return;
  }
  if (created && created->data == data && created->dataSize == size) {
    b.u32(DATA_SAME_AS_CREATED);
    b.u32(recId);
    flush(b);
    return;
  }
  b.u32(DATA_INLINE);
  flush(b);
  outPad(64);
  outRaw(data, size);
  outPad(8);
  g_staticBytes += size;
}

static uint32_t& idRef(Qnn_Tensor_t& t) { return tv(t).id; }

static void writeNodeTensor(Buf& b, Qnn_Tensor_t& t) {
  uint32_t id = idRef(t);
  auto it = g_created.find(id);
  if (it == g_created.end()) die("node references tensor %s with unknown id %u", tv(t).name, id);
  Buf m;
  writeMeta(m, t);
  b.u32(id);
  b.u32(id);
  bool same = m.b == it->second.meta;
  b.u32(same ? 1 : 0);
  if (!same) {
    b.pad8();  // META starts 8-aligned
    b.raw(m.b.data(), m.b.size());
  }
  writeData(b, t, &it->second, id);
}

// ---------------------------------------------------------------- fake interface
#define GR_GRAPH_BASE ((uintptr_t)0x47520000)
static uint32_t graphIndex(Qnn_GraphHandle_t g) {
  uintptr_t v = (uintptr_t)g;
  if (v < GR_GRAPH_BASE || v >= GR_GRAPH_BASE + g_graphNames.size()) die("unknown graph handle %p", g);
  return (uint32_t)(v - GR_GRAPH_BASE);
}

static Qnn_ErrorHandle_t fGraphCreate(Qnn_ContextHandle_t, const char* name, const QnnGraph_Config_t** cfg,
                                      Qnn_GraphHandle_t* out) {
  uint32_t n = 0;
  while (cfg && cfg[n]) n++;
  if (n) fprintf(stderr, "[graphrec] warning: graph %s created with %u configs; not recorded (the replay applies its own)\n", name, n);
  Buf b;
  b.u32(TAG_GRAPH);
  b.str(name);
  b.u32(n);
  flush(b);
  g_graphNames.push_back(name ? name : "");
  *out = (Qnn_GraphHandle_t)(GR_GRAPH_BASE + g_graphNames.size() - 1);
  fprintf(stderr, "[graphrec] graph %s\n", name);
  return QNN_SUCCESS;
}

static Qnn_ErrorHandle_t createTensor(uint32_t graph, Qnn_Tensor_t* t) {
  if (!t) return QNN_COMMON_ERROR_INVALID_ARGUMENT;
  Qnn_TensorV2_t& v = tv(*t);
  uint32_t passed = v.id;
  uint32_t id = g_nextId++;
  Buf meta;
  writeMeta(meta, *t);
  Buf b;
  b.u32(TAG_TENSOR);
  b.u32(graph);
  b.u32(passed);
  b.u32(id);
  b.pad8();  // META starts 8-aligned
  b.raw(meta.b.data(), meta.b.size());
  writeData(b, *t, nullptr, id);
  Created c;
  c.meta = std::move(meta.b);
  c.data = v.clientBuf.data;
  c.dataSize = v.clientBuf.dataSize;
  g_created.emplace(id, std::move(c));
  v.id = id;  // a real backend writes the id back
  g_encodings[(int)v.quantizeParams.quantizationEncoding]++;
  g_numTensors++;
  if (g_numTensors % 1000 == 0)
    fprintf(stderr, "[graphrec] %llu tensors, %.1f MB static\n", (unsigned long long)g_numTensors, g_staticBytes / 1048576.0);
  return QNN_SUCCESS;
}
static Qnn_ErrorHandle_t fTensorCreateGraphTensor(Qnn_GraphHandle_t g, Qnn_Tensor_t* t) {
  return createTensor(graphIndex(g), t);
}
static Qnn_ErrorHandle_t fTensorCreateContextTensor(Qnn_ContextHandle_t, Qnn_Tensor_t* t) {
  return createTensor(kContextGraph, t);
}

static Qnn_ErrorHandle_t fValidate(Qnn_BackendHandle_t, Qnn_OpConfig_t) {
  g_pendingValidate = true;
  return QNN_SUCCESS;
}

static Qnn_ErrorHandle_t fGraphAddNode(Qnn_GraphHandle_t g, Qnn_OpConfig_t op) {
  if (op.version != QNN_OPCONFIG_VERSION_1) die("op config version %d not supported", (int)op.version);
  Qnn_OpConfigV1_t& o = op.v1;
  Buf b;
  b.u32(TAG_NODE);
  b.u32(graphIndex(g));
  b.u32(g_pendingValidate ? 1 : 0);
  g_pendingValidate = false;
  b.u32((uint32_t)op.version);
  b.str(o.name);
  b.str(o.packageName);
  b.str(o.typeName);
  b.u32(o.numOfParams);
  for (uint32_t i = 0; i < o.numOfParams; i++) {
    Qnn_Param_t& p = o.params[i];
    b.u32((uint32_t)p.paramType);
    b.str(p.name);
    if (p.paramType == QNN_PARAMTYPE_SCALAR) {
      b.u32((uint32_t)p.scalarParam.dataType);
      if (p.scalarParam.dataType == QNN_DATATYPE_STRING) {
        b.str(p.scalarParam.stringValue);
      } else {
        uint64_t raw = 0;
        memcpy(&raw, &p.scalarParam.uint64Value, 8);
        b.u64(raw);
      }
    } else if (p.paramType == QNN_PARAMTYPE_TENSOR) {
      writeNodeTensor(b, p.tensorParam);
    } else {
      die("node %s: param %s has type %d", o.name, p.name, (int)p.paramType);
    }
  }
  b.u32(o.numOfInputs);
  for (uint32_t i = 0; i < o.numOfInputs; i++) writeNodeTensor(b, o.inputTensors[i]);
  b.u32(o.numOfOutputs);
  for (uint32_t i = 0; i < o.numOfOutputs; i++) writeNodeTensor(b, o.outputTensors[i]);
  flush(b);
  g_numNodes++;
  return QNN_SUCCESS;
}

static Qnn_ErrorHandle_t fHasCapability(QnnProperty_Key_t key) {
  fprintf(stderr, "[graphrec] propertyHasCapability(%u) -> not supported\n", (unsigned)key);
  return QNN_PROPERTY_NOT_SUPPORTED;
}

// Every other slot: log the name, return NOT_SUPPORTED.
static const char* const kNames[] = {
    "propertyHasCapability", "backendCreate", "backendSetConfig", "backendGetApiVersion",
    "backendGetBuildId", "backendRegisterOpPackage", "backendGetSupportedOperations",
    "backendValidateOpConfig", "backendFree", "contextCreate", "contextSetConfig",
    "contextGetBinarySize", "contextGetBinary", "contextCreateFromBinary", "contextFree",
    "graphCreate", "graphCreateSubgraph", "graphSetConfig", "graphAddNode", "graphFinalize",
    "graphRetrieve", "graphExecute", "graphExecuteAsync", "tensorCreateContextTensor",
    "tensorCreateGraphTensor", "logCreate", "logSetLogLevel", "logFree", "profileCreate",
    "profileSetConfig", "profileGetEvents", "profileGetSubEvents", "profileGetEventData",
    "profileGetExtendedEventData", "profileFree", "memRegister", "memDeRegister",
    "deviceGetPlatformInfo", "deviceFreePlatformInfo", "deviceGetInfrastructure", "deviceCreate",
    "deviceSetConfig", "deviceGetInfo", "deviceFree", "signalCreate", "signalSetConfig",
    "signalTrigger", "signalFree", "errorGetMessage", "errorGetVerboseMessage",
    "errorFreeVerboseMessage", "graphPrepareExecutionEnvironment",
    "graphReleaseExecutionEnvironment", "graphGetProperty", "contextValidateBinary",
    "contextCreateFromBinaryWithSignal", "contextCreateFromBinaryListAsync",
    "tensorUpdateGraphTensors", "tensorUpdateContextTensors", "contextGetBinarySectionSize",
    "contextGetBinarySection", "contextApplyBinarySection", "backendGetProperty",
    "contextGetProperty", "contextGetIncrementalBinary", "contextReleaseIncrementalBinary",
    "contextFinalize", "globalConfigSet", "contextCreateFromBinaryWithCallback",
    "contextGetBinarySectionUpdate", "contextFreeBinarySectionUpdate", "contextAddToDlc",
    "graphValidate", "graphFreeValidationResult", "backendRegisterOpPackageFromBinary"};
static const size_t kNumSlots = sizeof(kNames) / sizeof(kNames[0]);
static_assert(sizeof(QNN_INTERFACE_VER_TYPE) == kNumSlots * sizeof(void*),
              "interface slot table does not match QnnInterface.h");

template <int N>
static Qnn_ErrorHandle_t stub() {
  fprintf(stderr, "[graphrec] unexpected call: %s -> NOT_SUPPORTED\n", kNames[N]);
  return QNN_COMMON_ERROR_NOT_SUPPORTED;
}
template <int... I>
struct Seq {};
template <int N, int... I>
struct MakeSeq : MakeSeq<N - 1, N - 1, I...> {};
template <int... I>
struct MakeSeq<0, I...> {
  typedef Seq<I...> type;
};
template <int... I>
static void fillStubs(void** slots, Seq<I...>) {
  void* fns[] = {(void*)&stub<I>...};
  for (size_t i = 0; i < sizeof...(I); i++) slots[i] = fns[i];
}

static QNN_INTERFACE_VER_TYPE makeInterface() {
  QNN_INTERFACE_VER_TYPE q;
  fillStubs((void**)&q, typename MakeSeq<(int)kNumSlots>::type());
  q.propertyHasCapability = fHasCapability;
  q.backendValidateOpConfig = fValidate;
  q.graphCreate = fGraphCreate;
  q.graphAddNode = fGraphAddNode;
  q.tensorCreateGraphTensor = fTensorCreateGraphTensor;
  q.tensorCreateContextTensor = fTensorCreateContextTensor;
  return q;
}

// QnnModel_composeGraphs takes the interface struct BY VALUE. AArch64 passes a struct
// this large by reference, so a lib built against an older (shorter) QnnInterface.h
// reads the right arguments. x86-64 copies it onto the stack instead, and the lib then
// reads `debug`, the log callback and the log level at the offsets of ITS struct size:
// a QAIRT 2.49 x86 lib called with the 2.50 struct reads debug = true and composes every
// activation as an app-readable output. GRAPHREC_IFACE_SLOTS=<n> passes the first n
// slots only (the lib's own struct size); it changes nothing on AArch64.
static void logcb(const char* fmt, QnnLog_Level_t lvl, uint64_t, va_list args);
template <int N>
struct IfaceN {
  void* s[N];
};
typedef int (*AnyCompose)();
template <int N>
static int composeN(AnyCompose fn, const QNN_INTERFACE_VER_TYPE& q, GraphInfo_t*** graphs, uint32_t* n) {
  typedef int (*F)(Qnn_BackendHandle_t, IfaceN<N>, Qnn_ContextHandle_t, const GraphConfigInfo_t**, const uint32_t,
                   GraphInfo_t***, uint32_t*, bool, QnnLog_Callback_t, QnnLog_Level_t);
  IfaceN<N> x;
  memcpy(&x, &q, sizeof x);
  return ((F)fn)((Qnn_BackendHandle_t)0x42, x, (Qnn_ContextHandle_t)0x43, nullptr, 0, graphs, n, false, logcb,
                 QNN_LOG_LEVEL_WARN);
}
typedef int (*ComposeN)(AnyCompose, const QNN_INTERFACE_VER_TYPE&, GraphInfo_t***, uint32_t*);
template <int... I>
static ComposeN pickCompose(int slots, Seq<I...>) {
  ComposeN fns[] = {&composeN<I + 1>...};
  return slots >= 1 && slots <= (int)sizeof...(I) ? fns[slots - 1] : nullptr;
}

static void logcb(const char* fmt, QnnLog_Level_t lvl, uint64_t, va_list args) {
  fprintf(stderr, "[model %d] ", (int)lvl);
  vfprintf(stderr, fmt, args);
  fprintf(stderr, "\n");
}

static double now() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s <model.so> <out.qgr>\n", argv[0]);
    return 2;
  }
  double t0 = now();
  void* ml = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!ml) die("dlopen %s: %s", argv[1], dlerror());
  ComposeFn compose = (ComposeFn)dlsym(ml, "QnnModel_composeGraphs");
  if (!compose) die("%s has no QnnModel_composeGraphs", argv[1]);
  const char** sdk = (const char**)dlsym(ml, "QNN_SDK_VERSION");
  if (sdk && *sdk) fprintf(stderr, "[graphrec] model lib built with %s\n", *sdk);

  std::string tmp = std::string(argv[2]) + ".part";
  g_out = fopen(tmp.c_str(), "wb");
  if (!g_out) die("cannot create %s", tmp.c_str());
  static char iobuf[4 << 20];
  setvbuf(g_out, iobuf, _IOFBF, sizeof iobuf);
  Buf h;
  h.raw(kMagic, 8);
  h.u32(kFormatVersion);
  h.u32(0);
  flush(h);

  QNN_INTERFACE_VER_TYPE q = makeInterface();
  GraphInfo_t** graphs = nullptr;
  uint32_t ngraphs = 0;
  int rc;
  const char* slotsEnv = getenv("GRAPHREC_IFACE_SLOTS");
  if (slotsEnv) {
    ComposeN c = pickCompose(atoi(slotsEnv), typename MakeSeq<(int)kNumSlots>::type());
    if (!c) die("GRAPHREC_IFACE_SLOTS must be 1..%zu", kNumSlots);
    fprintf(stderr, "[graphrec] passing the first %s interface slots\n", slotsEnv);
    rc = c((AnyCompose)compose, q, &graphs, &ngraphs);
  } else {
    rc = compose((Qnn_BackendHandle_t)0x42, q, (Qnn_ContextHandle_t)0x43, nullptr, 0, &graphs, &ngraphs, false,
                 logcb, QNN_LOG_LEVEL_WARN);
  }
  if (rc != 0) die("QnnModel_composeGraphs returned %d", rc);
  if (ngraphs != g_graphNames.size())
    die("compose reported %u graphs, recorded %zu", ngraphs, g_graphNames.size());

  Buf e;
  e.u32(TAG_END);
  e.u64(g_numTensors);
  e.u64(g_numNodes);
  e.u64(g_staticBytes);
  flush(e);
  if (fclose(g_out) != 0) die("close failed");
  if (rename(tmp.c_str(), argv[2]) != 0) die("rename to %s failed", argv[2]);

  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  fprintf(stderr,
          "[graphrec] recorded %u graph(s), %llu tensors, %llu nodes, %.1f MB static data, file %.1f MB, "
          "%.2f s, peak RSS %ld MB\n",
          ngraphs, (unsigned long long)g_numTensors, (unsigned long long)g_numNodes, g_staticBytes / 1048576.0,
          g_pos / 1048576.0, now() - t0, ru.ru_maxrss / 1024);
  for (uint32_t i = 0; i < ngraphs; i++)
    fprintf(stderr, "[graphrec] graph %u: %s, %u inputs, %u outputs\n", i, graphs[i]->graphName,
            graphs[i]->numInputTensors, graphs[i]->numOutputTensors);
  std::string enc;
  for (auto& kv : g_encodings) enc += " " + std::to_string(kv.first) + ":" + std::to_string(kv.second);
  fprintf(stderr, "[graphrec] created tensors by quantization encoding (enum:count):%s\n", enc.c_str());
  return 0;
}
