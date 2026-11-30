// graphrec_replay: a QNN model library that replays a graphrec recording.
//
// Build it for the CPU the compiler runs on (x86_64 Linux for QAIRT's offline
// x86 HTP backend, aarch64 Android for the on-device one) and hand it to the
// stock qnn-context-binary-generator in place of the original model lib:
//
//   GRAPHREC_FILE=/path/model.qgr qnn-context-binary-generator
//       --model libgraphrec_replay.so --backend libQnnHtp.so --config_file ...
//
// The generator then does everything exactly as for the original lib (backend
// extensions, device/platform info, graph configs, finalize, getBinary), and this
// lib reissues the recorded graphCreate / tensorCreate* / backendValidateOpConfig /
// graphAddNode calls in their original order. Static data and every pointer field
// point into a private read-only mapping of the recording, so nothing is copied.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "graphrec_format.hpp"

using namespace graphrec;

extern "C" {
typedef struct GraphInfo {
  Qnn_GraphHandle_t graph;
  char* graphName;
  Qnn_Tensor_t* inputTensors;
  uint32_t numInputTensors;
  Qnn_Tensor_t* outputTensors;
  uint32_t numOutputTensors;
} GraphInfo_t;
typedef GraphInfo_t* GraphInfoPtr_t;
typedef struct GraphConfigInfo {
  char* graphName;
  const QnnGraph_Config_t** graphConfigs;
} GraphConfigInfo_t;
}

// Same values as qnn_wrapper_api::ModelError_t.
enum { MODEL_NO_ERROR = 0, MODEL_TENSOR_ERROR = 1, MODEL_GRAPH_ERROR = 4, MODEL_INVALID_ARGUMENT_ERROR = 9,
       MODEL_FILE_ERROR = 10, MODEL_GRAPH_OP_VALIDATION_ERROR = 11 };

namespace {

struct Fail {
  int code;
};
[[noreturn]] void fail(int code, const char* fmt, ...) {
  va_list a;
  va_start(a, fmt);
  fprintf(stderr, "[graphrec-replay] ERROR: ");
  vfprintf(stderr, fmt, a);
  fprintf(stderr, "\n");
  va_end(a);
  throw Fail{code};
}

struct Rd {
  const uint8_t* base = nullptr;
  size_t size = 0, pos = 0;
  void need(size_t n) {
    if (pos + n > size) fail(MODEL_FILE_ERROR, "recording truncated at offset %zu", pos);
  }
  void align(size_t a) { pos = (pos + a - 1) / a * a; }
  uint32_t u32() {
    need(4);
    uint32_t v;
    memcpy(&v, base + pos, 4);
    pos += 4;
    return v;
  }
  int32_t i32() { return (int32_t)u32(); }
  float f32() {
    uint32_t u = u32();
    float f;
    memcpy(&f, &u, 4);
    return f;
  }
  uint64_t u64() {
    need(8);
    uint64_t v;
    memcpy(&v, base + pos, 8);
    pos += 8;
    return v;
  }
  void* arr(size_t n) {
    align(8);
    need(n);
    void* p = n ? (void*)(base + pos) : nullptr;
    pos += n;
    align(8);
    return p;
  }
  const char* str() {
    uint32_t n = u32();
    if (n == kNullStr) return nullptr;
    align(8);
    need((size_t)n + 1);
    const char* p = (const char*)(base + pos);
    pos += n + 1;
    align(8);
    return p;
  }
};

struct Rec {
  size_t metaOffset = 0;
  void* data = nullptr;
  uint32_t dataSize = 0;
  uint32_t newId = 0;
};

struct State {
  Rd file;
  std::vector<Rec> recs;  // by recorded id
  std::deque<Qnn_BlockwiseExpansion_t> blockwise;
  bool debug = false;
};
State* g = nullptr;

void readQuant(Rd& r, Qnn_TensorV2_t& v) {
  Qnn_QuantizeParams_t& q = v.quantizeParams;
  q.encodingDefinition = (Qnn_Definition_t)r.u32();
  q.quantizationEncoding = (Qnn_QuantizationEncoding_t)r.u32();
  switch (q.quantizationEncoding) {
    case QNN_QUANTIZATION_ENCODING_UNDEFINED:
      break;
    case QNN_QUANTIZATION_ENCODING_SCALE_OFFSET:
      q.scaleOffsetEncoding.scale = r.f32();
      q.scaleOffsetEncoding.offset = r.i32();
      break;
    case QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET: {
      Qnn_AxisScaleOffset_t& a = q.axisScaleOffsetEncoding;
      a.axis = r.i32();
      a.numScaleOffsets = r.u32();
      a.scaleOffset = (Qnn_ScaleOffset_t*)r.arr((size_t)a.numScaleOffsets * sizeof(Qnn_ScaleOffset_t));
      break;
    }
    case QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET:
      q.bwScaleOffsetEncoding.bitwidth = r.u32();
      q.bwScaleOffsetEncoding.scale = r.f32();
      q.bwScaleOffsetEncoding.offset = r.i32();
      break;
    case QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET: {
      Qnn_BwAxisScaleOffset_t& a = q.bwAxisScaleOffsetEncoding;
      a.bitwidth = r.u32();
      a.axis = r.i32();
      a.numElements = r.u32();
      a.scales = (float*)r.arr((size_t)a.numElements * 4);
      a.offsets = r.u32() ? (int32_t*)r.arr((size_t)a.numElements * 4) : nullptr;
      break;
    }
    case QNN_QUANTIZATION_ENCODING_BLOCK: {
      Qnn_BlockEncoding_t& e = q.blockEncoding;
      e.blockSize = (uint32_t*)r.arr((size_t)v.rank * 4);
      uint32_t n = r.u32();
      e.scaleOffset = (Qnn_ScaleOffset_t*)r.arr((size_t)n * sizeof(Qnn_ScaleOffset_t));
      break;
    }
    case QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION: {
      g->blockwise.emplace_back();
      Qnn_BlockwiseExpansion_t& e = g->blockwise.back();
      e.axis = r.i32();
      uint32_t nso = r.u32();
      e.scaleOffsets = (Qnn_ScaleOffset_t*)r.arr((size_t)nso * sizeof(Qnn_ScaleOffset_t));
      e.numBlocksPerAxis = r.u32();
      e.blockScaleBitwidth = r.u32();
      e.blockScaleStorageType = (Qnn_BlockwiseExpansionBlockScaleStorageType_t)r.u32();
      uint32_t ns = r.u32();
      size_t es = e.blockScaleStorageType == QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_16 ? 2 : 1;
      e.blocksScale8 = (uint8_t*)r.arr(ns * es);
      q.blockwiseExpansion = &e;
      break;
    }
    default:
      fail(MODEL_FILE_ERROR, "quantization encoding %d in recording is not supported", (int)q.quantizationEncoding);
  }
}

// META -> tensor struct (rank arrays and names point into the mapping).
void readMeta(Rd& r, Qnn_Tensor_t& t) {
  r.align(8);
  memset(&t, 0, sizeof t);
  t.version = (Qnn_TensorVersion_t)r.u32();
  if (t.version != QNN_TENSOR_VERSION_1 && t.version != QNN_TENSOR_VERSION_2)
    fail(MODEL_FILE_ERROR, "tensor version %d in recording", (int)t.version);
  if (t.version == QNN_TENSOR_VERSION_2) {
    Qnn_TensorV2_t v2 = QNN_TENSOR_V2_INIT;
    t.v2 = v2;
  }
  Qnn_TensorV2_t& v = t.v2;  // V1 is a layout prefix of V2
  v.name = r.str();
  v.type = (Qnn_TensorType_t)r.u32();
  v.dataFormat = (Qnn_TensorDataFormat_t)r.u32();
  v.dataType = (Qnn_DataType_t)r.u32();
  v.rank = r.u32();
  v.dimensions = (uint32_t*)r.arr((size_t)v.rank * 4);
  readQuant(r, v);
  v.memType = (Qnn_TensorMemType_t)r.u32();
  uint32_t hasDyn = r.u32();
  if (t.version == QNN_TENSOR_VERSION_2) {
    v.isDynamicDimensions = hasDyn ? (uint8_t*)r.arr(v.rank) : nullptr;
    v.sparseParams.type = (Qnn_SparseLayoutType_t)r.u32();
    v.sparseParams.hybridCoo.numSpecifiedElements = r.u32();
    v.sparseParams.hybridCoo.numSparseDimensions = r.u32();
    v.isProduced = (uint8_t)r.u32();
  }
  if (g->debug) {
    // QnnModel::addTensor makes every native tensor app-readable in debug mode.
    if (v.type == QNN_TENSOR_TYPE_NATIVE) v.type = QNN_TENSOR_TYPE_APP_READ;
    else if (v.type == QNN_TENSOR_TYPE_UPDATEABLE_NATIVE) v.type = QNN_TENSOR_TYPE_UPDATEABLE_APP_READ;
  }
}

}  // namespace

namespace {

// Drop the pages of a large static tensor once the backend has copied it
// (QnnTensor.h: static data is copied at creation). The mapping is file-backed and
// unmodified, so a later reference simply faults the bytes back in from the file.
void dropPages(const void* p, size_t n) {
  if (n < (1u << 20)) return;
  static const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
  uintptr_t a = ((uintptr_t)p + page - 1) & ~(page - 1);
  uintptr_t b = ((uintptr_t)p + n) & ~(page - 1);
  if (b > a) madvise((void*)a, b - a, MADV_DONTNEED);
}

void readData(Rd& r, Qnn_Tensor_t& t) {
  Qnn_TensorV2_t& v = t.v2;
  uint64_t size = r.u64();
  uint32_t mode = r.u32();
  v.clientBuf.dataSize = (uint32_t)size;
  if (mode == DATA_NULL) {
    v.clientBuf.data = nullptr;
    r.align(8);
  } else if (mode == DATA_SAME_AS_CREATED) {
    uint32_t id = r.u32();
    if (id >= g->recs.size() || !g->recs[id].metaOffset)
      fail(MODEL_FILE_ERROR, "data reference to unknown tensor %u", id);
    v.clientBuf.data = g->recs[id].data;
    r.align(8);
  } else if (mode == DATA_INLINE) {
    r.align(64);
    r.need(size);
    v.clientBuf.data = (void*)(r.base + r.pos);
    r.pos += size;
    r.align(8);
  } else {
    fail(MODEL_FILE_ERROR, "data mode %u", mode);
  }
}

// NODETENSOR -> tensor struct carrying the id the backend gave this run.
void readNodeTensor(Rd& r, Qnn_Tensor_t& t) {
  uint32_t recId = r.u32();
  (void)r.u32();  // id as passed (== recId)
  uint32_t same = r.u32();
  if (recId >= g->recs.size() || !g->recs[recId].metaOffset)
    fail(MODEL_FILE_ERROR, "node references unknown tensor %u", recId);
  if (same) {
    Rd m = r;
    m.pos = g->recs[recId].metaOffset;
    readMeta(m, t);
  } else {
    readMeta(r, t);
  }
  readData(r, t);
  t.v2.id = g->recs[recId].newId;
}

bool isInput(Qnn_TensorType_t t) {
  return t == QNN_TENSOR_TYPE_APP_WRITE || t == QNN_TENSOR_TYPE_UPDATEABLE_APP_WRITE;
}
bool isOutput(Qnn_TensorType_t t) {
  return t == QNN_TENSOR_TYPE_APP_READ || t == QNN_TENSOR_TYPE_UPDATEABLE_APP_READ;
}

void* heapCopy(const void* p, size_t n) {
  if (!p || !n) return nullptr;
  void* d = malloc(n);
  memcpy(d, p, n);
  return d;
}

// Graph input/output tensors handed back to the caller are owned by it: the stock
// generator frees name, dims, isDynamicDimensions and per-axis encodings itself,
// exactly as qnn_wrapper_api::deepCopyQnnTensors allocates them.
Qnn_Tensor_t deepCopyIo(const Qnn_Tensor_t& src) {
  Qnn_Tensor_t t = src;
  Qnn_TensorV2_t& v = t.v2;
  v.name = v.name ? strdup(v.name) : nullptr;
  v.clientBuf.data = nullptr;
  v.clientBuf.dataSize = 0;
  v.dimensions = (uint32_t*)heapCopy(src.v2.dimensions, (size_t)v.rank * 4);
  if (t.version == QNN_TENSOR_VERSION_2)
    v.isDynamicDimensions = (uint8_t*)heapCopy(src.v2.isDynamicDimensions, v.rank);
  Qnn_QuantizeParams_t& q = v.quantizeParams;
  if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
    q.axisScaleOffsetEncoding.scaleOffset = (Qnn_ScaleOffset_t*)heapCopy(
        q.axisScaleOffsetEncoding.scaleOffset, (size_t)q.axisScaleOffsetEncoding.numScaleOffsets * sizeof(Qnn_ScaleOffset_t));
  } else if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET) {
    size_t n = (size_t)q.bwAxisScaleOffsetEncoding.numElements * 4;
    q.bwAxisScaleOffsetEncoding.scales = (float*)heapCopy(q.bwAxisScaleOffsetEncoding.scales, n);
    q.bwAxisScaleOffsetEncoding.offsets = (int32_t*)heapCopy(q.bwAxisScaleOffsetEncoding.offsets, n);
  }
  return t;
}

void freeIo(Qnn_Tensor_t& t) {
  Qnn_TensorV2_t& v = t.v2;
  free((void*)v.name);
  free(v.dimensions);
  if (t.version == QNN_TENSOR_VERSION_2) free(v.isDynamicDimensions);
  Qnn_QuantizeParams_t& q = v.quantizeParams;
  if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
    free(q.axisScaleOffsetEncoding.scaleOffset);
  } else if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET) {
    free(q.bwAxisScaleOffsetEncoding.scales);
    free(q.bwAxisScaleOffsetEncoding.offsets);
  }
}

struct GraphOut {
  Qnn_GraphHandle_t handle = nullptr;
  std::string name;
  std::vector<Qnn_Tensor_t> inputs, outputs;
};

// Same rules as qnn_wrapper_api::getQnnGraphConfigFromInfo.
const QnnGraph_Config_t** configsFor(const char* name, const GraphConfigInfo_t** info, uint32_t n) {
  if (!info || n == 0) return nullptr;
  const QnnGraph_Config_t** found = nullptr;
  int count = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (!info[i]) fail(MODEL_INVALID_ARGUMENT_ERROR, "graph config info %u is NULL", i);
    if (strcmp(info[i]->graphName, name) == 0) {
      found = info[i]->graphConfigs;
      count++;
    }
  }
  if (count == 0) fail(MODEL_INVALID_ARGUMENT_ERROR, "no graph config entry for graph %s", name);
  if (count > 1) fail(MODEL_INVALID_ARGUMENT_ERROR, "duplicate graph config entries for graph %s", name);
  return found;
}

void replay(Qnn_BackendHandle_t backend, const QNN_INTERFACE_VER_TYPE& q, Qnn_ContextHandle_t context,
            const GraphConfigInfo_t** cfgInfo, uint32_t numCfgInfo, std::vector<GraphOut>& graphs) {
  Rd& r = g->file;
  if (r.size < 16 || memcmp(r.base, kMagic, 8) != 0) fail(MODEL_FILE_ERROR, "not a graphrec recording");
  r.pos = 8;
  uint32_t ver = r.u32();
  if (ver != kFormatVersion) fail(MODEL_FILE_ERROR, "recording format %u, this replayer reads %u", ver, kFormatVersion);
  r.u32();
  uint64_t nT = 0, nN = 0;
  std::vector<Qnn_Tensor_t> ins, outs;
  std::vector<Qnn_Param_t> params;
  for (;;) {
    r.align(8);
    uint32_t tag = r.u32();
    if (tag == TAG_END) {
      uint64_t wantT = r.u64(), wantN = r.u64();
      r.u64();
      if (wantT != nT || wantN != nN)
        fail(MODEL_FILE_ERROR, "replayed %llu tensors / %llu nodes, recording says %llu / %llu",
             (unsigned long long)nT, (unsigned long long)nN, (unsigned long long)wantT, (unsigned long long)wantN);
      break;
    }
    if (tag == TAG_GRAPH) {
      const char* name = r.str();
      uint32_t ncfg = r.u32();
      if (ncfg) fprintf(stderr, "[graphrec-replay] note: graph %s was recorded with %u configs (not replayed)\n", name, ncfg);
      GraphOut go;
      go.name = name ? name : "";
      const QnnGraph_Config_t** cfgs = configsFor(go.name.c_str(), cfgInfo, numCfgInfo);
      Qnn_ErrorHandle_t e = q.graphCreate(context, go.name.c_str(), cfgs, &go.handle);
      if (e != QNN_SUCCESS || !go.handle) fail(MODEL_GRAPH_ERROR, "graphCreate(%s) -> %lu", name, (unsigned long)e);
      fprintf(stderr, "[graphrec-replay] graph %s created\n", name);
      graphs.push_back(std::move(go));
    } else if (tag == TAG_TENSOR) {
      uint32_t gi = r.u32();
      uint32_t passed = r.u32();
      uint32_t recId = r.u32();
      if (recId >= g->recs.size()) g->recs.resize((size_t)recId + 1024);
      r.align(8);
      g->recs[recId].metaOffset = r.pos;
      Qnn_Tensor_t t;
      readMeta(r, t);
      readData(r, t);
      t.v2.id = passed;
      g->recs[recId].data = t.v2.clientBuf.data;
      g->recs[recId].dataSize = t.v2.clientBuf.dataSize;
      Qnn_ErrorHandle_t e;
      if (gi == kContextGraph) {
        e = q.tensorCreateContextTensor(context, &t);
      } else {
        if (gi >= graphs.size()) fail(MODEL_FILE_ERROR, "tensor for unknown graph %u", gi);
        e = q.tensorCreateGraphTensor(graphs[gi].handle, &t);
      }
      if (e != QNN_SUCCESS) fail(MODEL_TENSOR_ERROR, "tensorCreate(%s) -> %lu", t.v2.name, (unsigned long)e);
      g->recs[recId].newId = t.v2.id;
      if (gi != kContextGraph) {
        if (isInput(t.v2.type)) graphs[gi].inputs.push_back(deepCopyIo(t));
        if (isOutput(t.v2.type)) graphs[gi].outputs.push_back(deepCopyIo(t));
      }
      if (t.v2.clientBuf.data) dropPages(t.v2.clientBuf.data, t.v2.clientBuf.dataSize);
      if (++nT % 1000 == 0) fprintf(stderr, "[graphrec-replay] %llu tensors\n", (unsigned long long)nT);
    } else if (tag == TAG_NODE) {
      uint32_t gi = r.u32();
      uint32_t validated = r.u32();
      Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
      op.version = (Qnn_OpConfigVersion_t)r.u32();
      if (op.version != QNN_OPCONFIG_VERSION_1) fail(MODEL_FILE_ERROR, "op config version %d", (int)op.version);
      Qnn_OpConfigV1_t& o = op.v1;
      o.name = r.str();
      o.packageName = r.str();
      o.typeName = r.str();
      o.numOfParams = r.u32();
      params.assign(o.numOfParams, Qnn_Param_t());
      for (uint32_t i = 0; i < o.numOfParams; i++) {
        Qnn_Param_t& p = params[i];
        memset(&p, 0, sizeof p);
        p.paramType = (Qnn_ParamType_t)r.u32();
        p.name = r.str();
        if (p.paramType == QNN_PARAMTYPE_SCALAR) {
          p.scalarParam.dataType = (Qnn_DataType_t)r.u32();
          if (p.scalarParam.dataType == QNN_DATATYPE_STRING) {
            p.scalarParam.stringValue = r.str();
          } else {
            uint64_t raw = r.u64();
            memcpy(&p.scalarParam.uint64Value, &raw, 8);
          }
        } else {
          readNodeTensor(r, p.tensorParam);
        }
      }
      o.params = o.numOfParams ? params.data() : nullptr;
      o.numOfInputs = r.u32();
      ins.assign(o.numOfInputs, Qnn_Tensor_t());
      for (uint32_t i = 0; i < o.numOfInputs; i++) readNodeTensor(r, ins[i]);
      o.inputTensors = o.numOfInputs ? ins.data() : nullptr;
      o.numOfOutputs = r.u32();
      outs.assign(o.numOfOutputs, Qnn_Tensor_t());
      for (uint32_t i = 0; i < o.numOfOutputs; i++) readNodeTensor(r, outs[i]);
      o.outputTensors = o.numOfOutputs ? outs.data() : nullptr;
      if (gi >= graphs.size()) fail(MODEL_FILE_ERROR, "node for unknown graph %u", gi);
      if (validated) {
        Qnn_ErrorHandle_t v = q.backendValidateOpConfig(backend, op);
        if (v != QNN_SUCCESS && v != QNN_BACKEND_ERROR_NOT_SUPPORTED)
          fail(MODEL_GRAPH_OP_VALIDATION_ERROR, "validating node %s (%s) failed: %lu", o.name, o.typeName,
               (unsigned long)v);
      }
      Qnn_ErrorHandle_t e = q.graphAddNode(graphs[gi].handle, op);
      if (e != QNN_SUCCESS) fail(MODEL_GRAPH_ERROR, "graphAddNode(%s) -> %lu", o.name, (unsigned long)e);
      nN++;
    } else {
      fail(MODEL_FILE_ERROR, "unknown record tag %u at offset %zu", tag, r.pos - 4);
    }
  }
  fprintf(stderr, "[graphrec-replay] replayed %zu graph(s), %llu tensors, %llu nodes\n", graphs.size(),
          (unsigned long long)nT, (unsigned long long)nN);
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) const char* QNN_SDK_VERSION = "graphrec-replay";

__attribute__((visibility("default"))) int QnnModel_composeGraphs(
    Qnn_BackendHandle_t backendHandle, QNN_INTERFACE_VER_TYPE interface, Qnn_ContextHandle_t contextHandle,
    const GraphConfigInfo_t** graphsConfigInfo, const uint32_t numGraphsConfigInfo, GraphInfoPtr_t** graphsInfo,
    uint32_t* numGraphsInfo, bool debug, QnnLog_Callback_t, QnnLog_Level_t) {
  try {
    if (!backendHandle || !contextHandle) fail(MODEL_INVALID_ARGUMENT_ERROR, "NULL backend or context handle");
    const char* path = getenv("GRAPHREC_FILE");
    if (!path) fail(MODEL_FILE_ERROR, "GRAPHREC_FILE is not set");
    int fd = open(path, O_RDONLY);
    if (fd < 0) fail(MODEL_FILE_ERROR, "cannot open %s", path);
    struct stat st;
    fstat(fd, &st);
    // PROT_WRITE + MAP_PRIVATE only because QNN structs take non-const pointers;
    // nothing writes, so every page stays file-backed and reclaimable.
    void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) fail(MODEL_FILE_ERROR, "mmap %s failed", path);
    g = new State();
    g->file.base = (const uint8_t*)m;
    g->file.size = (size_t)st.st_size;
    g->debug = debug;
    fprintf(stderr, "[graphrec-replay] %s: %.1f MB\n", path, st.st_size / 1048576.0);

    std::vector<GraphOut> graphs;
    replay(backendHandle, interface, contextHandle, graphsConfigInfo, numGraphsConfigInfo, graphs);

    GraphInfo_t** arr = (GraphInfo_t**)malloc(graphs.size() * sizeof(GraphInfo_t*));
    GraphInfo_t* gi = (GraphInfo_t*)malloc(graphs.size() * sizeof(GraphInfo_t));
    for (size_t i = 0; i < graphs.size(); i++) {
      gi[i].graph = graphs[i].handle;
      gi[i].graphName = strdup(graphs[i].name.c_str());
      gi[i].numInputTensors = (uint32_t)graphs[i].inputs.size();
      gi[i].inputTensors = (Qnn_Tensor_t*)malloc(graphs[i].inputs.size() * sizeof(Qnn_Tensor_t) + 1);
      memcpy(gi[i].inputTensors, graphs[i].inputs.data(), graphs[i].inputs.size() * sizeof(Qnn_Tensor_t));
      gi[i].numOutputTensors = (uint32_t)graphs[i].outputs.size();
      gi[i].outputTensors = (Qnn_Tensor_t*)malloc(graphs[i].outputs.size() * sizeof(Qnn_Tensor_t) + 1);
      memcpy(gi[i].outputTensors, graphs[i].outputs.data(), graphs[i].outputs.size() * sizeof(Qnn_Tensor_t));
      arr[i] = gi + i;
    }
    *graphsInfo = arr;
    *numGraphsInfo = (uint32_t)graphs.size();
    return MODEL_NO_ERROR;
  } catch (const Fail& f) {
    return f.code;
  }
}

__attribute__((visibility("default"))) int QnnModel_freeGraphsInfo(GraphInfoPtr_t** graphsInfo,
                                                                   uint32_t numGraphsInfo) {
  if (!graphsInfo || !*graphsInfo) return MODEL_TENSOR_ERROR;
  for (uint32_t i = 0; i < numGraphsInfo; i++) {
    GraphInfo_t* gi = (*graphsInfo)[i];
    free(gi->graphName);
    for (uint32_t k = 0; k < gi->numInputTensors; k++) freeIo(gi->inputTensors[k]);
    for (uint32_t k = 0; k < gi->numOutputTensors; k++) freeIo(gi->outputTensors[k]);
    free(gi->inputTensors);
    free(gi->outputTensors);
  }
  free(**graphsInfo);
  free(*graphsInfo);
  *graphsInfo = nullptr;
  return MODEL_NO_ERROR;
}

}  // extern "C"
