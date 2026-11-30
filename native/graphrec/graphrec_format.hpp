// graphrec: record the QNN graph a model library composes, replay it elsewhere.
//
// File format "QGRREC01" (little-endian, LP64 on both ends). Every string and
// array starts on an 8-byte boundary (static data on a 64-byte boundary) so the
// replayer can point QNN structs straight into a read-only mapping of the file.
//
//   header : "QGRREC01" u32 formatVersion(1) u32 reserved
//   records: u32 tag, then the body for that tag, then padding to 8
//     TAG_GRAPH   str name, u32 numGraphConfigs (always 0 when recorded by graphrec_record)
//     TAG_TENSOR  u32 graphIndex (0xFFFFFFFF = context tensor), u32 idAsPassed, u32 recId,
//                 META, DATA
//     TAG_NODE    u32 graphIndex, u32 validated, u32 opConfigVersion, str name,
//                 str packageName, str typeName,
//                 u32 numParams, numParams x PARAM, u32 numIn, numIn x NODETENSOR,
//                 u32 numOut, numOut x NODETENSOR
//     TAG_END     u64 numTensors, u64 numNodes, u64 staticBytes
//   META   : u32 version, str name, u32 type, u32 dataFormat, u32 dataType,
//            u32 rank, arr dims[rank] (u32), QUANT, u32 memType,
//            u32 hasDynDims, [arr isDynamicDimensions[rank] (u8)],
//            v2 only: u32 sparseType, u32 numSpecifiedElements, u32 numSparseDimensions,
//                     u32 isProduced
//   QUANT  : u32 encodingDefinition, u32 quantizationEncoding, payload:
//            SCALE_OFFSET            f32 scale, i32 offset
//            AXIS_SCALE_OFFSET       i32 axis, u32 n, arr n x {f32,i32}
//            BW_SCALE_OFFSET         u32 bitwidth, f32 scale, i32 offset
//            BW_AXIS_SCALE_OFFSET    u32 bw, i32 axis, u32 n, arr scales[n], u32 hasOffsets, [arr offsets[n]]
//            BLOCK                   arr blockSize[rank], u32 nBlocks, arr nBlocks x {f32,i32}
//            BLOCKWISE_EXPANSION     i32 axis, u32 nScaleOffsets, arr scaleOffsets, u32 numBlocksPerAxis,
//                                    u32 blockScaleBitwidth, u32 storageType, u32 nScales, arr blockScales
//            UNDEFINED               nothing
//   DATA   : u64 dataSize, u32 mode: 0 = data pointer NULL, 1 = inline arr (64-aligned),
//            2 = same bytes as the creation of tensor recId (u32 recId follows)
//   NODETENSOR: u32 recId, u32 id as passed, u32 sameMeta (1 = META equals the creation META), [META], DATA
//   PARAM  : u32 paramType, str name, then SCALAR (u32 dataType, u64 raw bits | str for STRING)
//            or NODETENSOR
//   str    : u32 len (0xFFFFFFFF = NULL pointer), arr bytes + NUL
//   arr    : padded to 8 (64 for static data), raw bytes, padded to 8
#pragma once
#include <cstdint>

namespace graphrec {
static const char kMagic[8] = {'Q', 'G', 'R', 'R', 'E', 'C', '0', '1'};
static const uint32_t kFormatVersion = 1;
enum Tag : uint32_t { TAG_END = 0, TAG_GRAPH = 1, TAG_TENSOR = 2, TAG_NODE = 3 };
enum DataMode : uint32_t { DATA_NULL = 0, DATA_INLINE = 1, DATA_SAME_AS_CREATED = 2 };
static const uint32_t kNullStr = 0xFFFFFFFFu;
static const uint32_t kContextGraph = 0xFFFFFFFFu;
}  // namespace graphrec
