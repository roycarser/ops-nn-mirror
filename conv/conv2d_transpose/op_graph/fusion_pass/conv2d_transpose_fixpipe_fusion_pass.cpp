/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_transpose_fixpipe_fusion_pass.cpp
 * \brief conv2dtranspose to extendconvtranspose fusion pass
 * (conv2dtranspose -> postcube ===> extendConvTranspose, 2D input expand to 3D, 3D output squeeze to 2D,
 * A16W8 weight rearranged by the RearrangeA16W8WeightFzOp host node before ExtendConvTranspose)
 */
#include "conv2d_transpose_fixpipe_fusion_pass.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "conv/common/op_host/conv_npu_arch_resolver.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "version/ge-compiler_version.h"

namespace ge {
namespace fusion {
// Weak mirror of ge/fusion/graph_rewriter.h, equals the pattern of conv_fusion_base_pass.cpp:
// only the two overloads actually used in this file are declared; the runtime libge without
// the ctx-aware Replace still loads this plugin, the nullptr probe below falls back to the
// ctx-free overload instead of crashing at dlopen
class SubgraphRewriter {
public:
    static Status Replace(const SubgraphBoundary& subgraph, const Graph& replacement);
#if GE_COMPILER_VERSION_NUM >= 90100000U
    static Status Replace(const SubgraphBoundary& subgraph, const Graph& replacement, CustomPassContext& ctx)
        __attribute__((weak));
#endif
};
} // namespace fusion
} // namespace ge

namespace ops {
using namespace Conv2DTransposeFixpipeFusion;
using namespace ConvBackpropFusionUtils;
using namespace ge;
using namespace ge::es;
using namespace fusion;

// alias to avoid name conflicts between ConvFusionUtils and ConvBackpropFusionUtils/cube_utils
using ConvFusionUtilsPassAlias = Ops::NN::Conv::ConvFusionUtils::ConvFusionUtilsPass;
namespace ConvFusionUtilsAlias = Ops::NN::Conv::ConvFusionUtils;

namespace {
// SetM1Dequant node attribute names, keep consistent with cube_utils
constexpr char const* kAttrSingleOp = "_is_single_op";
constexpr char const* kAttrOutDtype = "dequantouttype";
constexpr char const* kAttrOffset = "offset";
constexpr char const* kSetQuantOffsetScaleOp = "SetQuantOffsetScale";

bool IsDav5162Arch()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        return false;
    }
    return platformInfo.str_info.short_soc_version == "Ascend5162";
}
// the SetM1Dequant host op packs the requant zero point into M1 bits[45:37] as a 9-bit
// two's-complement field: it reads the "offset" attr as a float, converts it to an int and
// shifts it left by 37, so a negative zero point must be pre-encoded with the 9-bit mask
// (e.g. zp -128 -> 384)
constexpr int32_t kRequantZeroPointMask = 0x1FF;
// symmetric int8 requant zero point, used when no requant zero point attr is available
constexpr int32_t kSymmetricInt8RequantZeroPoint = -128;

// read the requant zero point from the "offset" attr, the attr may be stored as float, int32
// or int64 by different graph sources
bool GetZeroPointAttr(const GNode& node, int32_t& zeroPoint)
{
    float floatOffset = 0.0f;
    if (node.GetAttr(kAttrOffset, floatOffset) == GRAPH_SUCCESS) {
        zeroPoint = static_cast<int32_t>(floatOffset);
        return true;
    }
    int32_t int32Offset = 0;
    if (node.GetAttr(kAttrOffset, int32Offset) == GRAPH_SUCCESS) {
        zeroPoint = int32Offset;
        return true;
    }
    int64_t int64Offset = 0;
    if (node.GetAttr(kAttrOffset, int64Offset) == GRAPH_SUCCESS) {
        zeroPoint = static_cast<int32_t>(int64Offset);
        return true;
    }
    return false;
}

// PostCube keeps the folded AscendQuant offset as input(0) of the
// SetQuantOffsetScale node feeding FixPipe quant_scale_1.
bool GetQuantOffsetFromFixPipe(const GNode& postCubeNode, int32_t& zeroPoint)
{
    auto quantScale1 = postCubeNode.GetInDataNodesAndPortIndexs(POST_CUBE_INPUT_QUANT_SCALE_1_INDEX);
    if (quantScale1.first == nullptr) {
        return false;
    }
    AscendString producerType;
    if (quantScale1.first->GetType(producerType) != GRAPH_SUCCESS || producerType != kSetQuantOffsetScaleOp) {
        return false;
    }
    TensorDesc offsetDesc;
    if (quantScale1.first->GetInputDesc(0, offsetDesc) != GRAPH_SUCCESS || offsetDesc.GetDataType() != DT_FLOAT) {
        return false;
    }
    Tensor offsetTensor;
    if (quantScale1.first->GetInputConstData(0, offsetTensor) != GRAPH_SUCCESS || offsetTensor.GetData() == nullptr) {
        auto offsetConst = quantScale1.first->GetInDataNodesAndPortIndexs(0);
        if (offsetConst.first == nullptr || offsetConst.first->GetAttr("value", offsetTensor) != GRAPH_SUCCESS ||
            offsetTensor.GetData() == nullptr) {
            return false;
        }
    }
    zeroPoint = static_cast<int32_t>(*static_cast<const float*>(static_cast<const void*>(offsetTensor.GetData())));
    return true;
}

constexpr int64_t kPolyN0 = 16;
constexpr int64_t kPolyFp16C0 = 16;
constexpr int64_t kPolyInt8C0 = 32;
constexpr int64_t kPolyFractalBytes = 512;
constexpr int32_t kMaxWeightTraceHops = 8;

int64_t GcdI64(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a <= 0 ? 1 : a;
}

int64_t ModPosI64(int64_t a, int64_t b)
{
    int64_t r = a % b;
    return r < 0 ? (r + b) : r;
}

int64_t CeilDivI64(int64_t a, int64_t b) { return (a + b - 1) / b; }

int64_t AlignUpI64(int64_t a, int64_t align) { return CeilDivI64(a, align) * align; }

uint16_t FloatToFp16Rne(float val)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
    const uint32_t mant = bits & 0x007FFFFFU;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00U |
                                     (mant != 0U ? static_cast<uint16_t>((mant >> 13) | 1U) : 0U));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp >= -14) {
        uint32_t hExp = static_cast<uint32_t>(exp + 15);
        uint32_t hMant = mant >> 13;
        const uint32_t rem = mant & 0x1FFFU;
        if (rem > 0x1000U || (rem == 0x1000U && (hMant & 1U) != 0U)) {
            ++hMant;
            if (hMant == 0x0400U) {
                hMant = 0U;
                ++hExp;
                if (hExp >= 31U) {
                    return static_cast<uint16_t>(sign | 0x7C00U);
                }
            }
        }
        return static_cast<uint16_t>(sign | (hExp << 10) | hMant);
    }
    if (exp >= -24) {
        const uint32_t fullMant = mant | 0x00800000U;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t hMant = fullMant >> shift;
        const uint32_t halfBit = 1U << (shift - 1U);
        const uint32_t mask = (1U << shift) - 1U;
        const uint32_t rem = fullMant & mask;
        if (rem > halfBit || (rem == halfBit && (hMant & 1U) != 0U)) {
            ++hMant;
        }
        return static_cast<uint16_t>(sign | hMant);
    }
    if (exp == -25 && mant != 0U) {
        return static_cast<uint16_t>(sign | 0x0001U);
    }
    return sign;
}

bool TraceOriginalFilterConst(const GNode& convTransposeNode, GNodePtr& constNode, int32_t& constPort,
                              TensorDesc& constDesc, Tensor& constTensor)
{
    bool hasWeightTransMarker = false;
    (void)convTransposeNode.GetAttr("_nn_conv2d_transpose_weight_transposed", hasWeightTransMarker);
    AscendString convNameAsc;
    std::string wrapperPrefix;
    if (convTransposeNode.GetName(convNameAsc) == GRAPH_SUCCESS && convNameAsc.GetString() != nullptr) {
        wrapperPrefix = std::string(convNameAsc.GetString()) + "_weight_const_fold_";
    }

    auto cur = convTransposeNode.GetInDataNodesAndPortIndexs(FILTER_INDEX);
    for (int32_t hop = 0; hop < kMaxWeightTraceHops; ++hop) {
        if (cur.first == nullptr) {
            return false;
        }
        AscendString curType;
        if (cur.first->GetType(curType) != GRAPH_SUCCESS) {
            return false;
        }
        if (curType == "Const" || curType == "Constant") {
            if (cur.first->GetOutputDesc(cur.second, constDesc) != GRAPH_SUCCESS ||
                cur.first->GetAttr("value", constTensor) != GRAPH_SUCCESS ||
                constTensor.GetData() == nullptr || constTensor.GetSize() == 0U) {
                return false;
            }
            constNode = cur.first;
            constPort = cur.second;
            return true;
        }
        // Only penetrate wrapper nodes synthesized by Conv2DTransposeWeightTransFusionPass
        // (never bypass arbitrary user TransposeD/Reshape/ReFormat ops).
        if (hasWeightTransMarker && !wrapperPrefix.empty() &&
            (curType == "ReFormat" || curType == "Reshape" || curType == "TransposeD")) {
            AscendString curNameAsc;
            if (cur.first->GetName(curNameAsc) == GRAPH_SUCCESS && curNameAsc.GetString() != nullptr) {
                const std::string curName(curNameAsc.GetString());
                if (curName.compare(0U, wrapperPrefix.size(), wrapperPrefix) == 0) {
                    cur = cur.first->GetInDataNodesAndPortIndexs(0);
                    continue;
                }
            }
        }
        return false;
    }
    return false;
}

bool CheckedMulU64(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

struct PolyPhaseTapList {
    std::vector<std::pair<int64_t, int64_t>> taps; // (kh, kw) in Load3Dv2 flipped order
};

bool FoldPolyphaseWeightConst(const TensorDesc& srcDesc, const Tensor& srcTensor, DataType xDtype, DataType wDtype,
                              int64_t groups, int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t pt, int64_t pl,
                              TensorDesc& outDesc, Tensor& outTensor)
{
    constexpr int64_t kMaxPolyStride = 64;
    constexpr int64_t kMaxPolyPhases = 256;
    const bool isA16W16 = (xDtype == DT_FLOAT16 && wDtype == DT_FLOAT16);
    const bool isA16W8 = (xDtype == DT_FLOAT16 && wDtype == DT_INT8);
    const bool isA8W8 = (xDtype == DT_INT8 && wDtype == DT_INT8);
    if (!isA16W16 && !isA16W8 && !isA8W8) {
        return false;
    }
    if (groups <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || pt < 0 || pl < 0 ||
        sh > kMaxPolyStride || sw > kMaxPolyStride || sh * sw > kMaxPolyPhases) {
        return false;
    }

    Format srcFmt = srcDesc.GetFormat();
    std::vector<int64_t> srcDims = srcDesc.GetShape().GetDims();
    // Only fall back to OriginFormat/OriginShape when the physical storage format is generic ND/RESERVED.
    // Never reinterpret already-transformed physical layouts (e.g. FRACTAL_Z, NC1HWC0) as 4D NCHW/NHWC.
    if (srcFmt == FORMAT_ND || srcFmt == FORMAT_RESERVED) {
        srcFmt = srcDesc.GetOriginFormat();
        srcDims = srcDesc.GetOriginShape().GetDims();
    }
    if ((srcFmt != FORMAT_NCHW && srcFmt != FORMAT_NHWC && srcFmt != FORMAT_HWCN) || srcDims.size() != 4U) {
        return false;
    }
    for (int64_t d : srcDims) {
        if (d <= 0) {
            return false;
        }
    }

    int64_t oriCout = 0;
    int64_t cinG = 0;
    int64_t hk = 0;
    int64_t wk = 0;
    if (srcFmt == FORMAT_NCHW) {
        oriCout = srcDims[0];
        cinG = srcDims[1];
        hk = srcDims[2];
        wk = srcDims[3];
    } else if (srcFmt == FORMAT_NHWC) {
        oriCout = srcDims[0];
        hk = srcDims[1];
        wk = srcDims[2];
        cinG = srcDims[3];
    } else { // FORMAT_HWCN: [Hk, Wk, Cin/G, Cout]
        hk = srcDims[0];
        wk = srcDims[1];
        cinG = srcDims[2];
        oriCout = srcDims[3];
    }
    if (oriCout % groups != 0) {
        return false;
    }
    const int64_t coutG = oriCout / groups;

    const DataType srcDtype = srcDesc.GetDataType();
    const size_t srcElemBytes = (srcDtype == DT_INT8) ? 1U :
                                (srcDtype == DT_FLOAT16) ? 2U :
                                (srcDtype == DT_FLOAT) ? 4U : 0U;
    if (srcElemBytes == 0U) {
        return false;
    }
    if ((wDtype == DT_INT8 && srcDtype != DT_INT8) ||
        (wDtype == DT_FLOAT16 && srcDtype != DT_FLOAT16 && srcDtype != DT_FLOAT)) {
        return false;
    }
    uint64_t totalSrcElems = 0ULL;
    uint64_t expectedSrcBytes = 0ULL;
    if (!CheckedMulU64(static_cast<uint64_t>(oriCout), static_cast<uint64_t>(cinG), totalSrcElems) ||
        !CheckedMulU64(totalSrcElems, static_cast<uint64_t>(hk), totalSrcElems) ||
        !CheckedMulU64(totalSrcElems, static_cast<uint64_t>(wk), totalSrcElems) ||
        !CheckedMulU64(totalSrcElems, static_cast<uint64_t>(srcElemBytes), expectedSrcBytes) ||
        srcTensor.GetSize() != expectedSrcBytes) {
        return false;
    }

    const int64_t c0A = (xDtype == DT_FLOAT16) ? kPolyFp16C0 : kPolyInt8C0;
    const int64_t c0B = (wDtype == DT_FLOAT16) ? kPolyFp16C0 : kPolyInt8C0;
    const int64_t c0Eff = std::max(c0A, c0B);
    const int64_t coutAlign = AlignUpI64(coutG, c0Eff);
    const int64_t c1A = coutAlign / kPolyFp16C0;
    const int64_t c1B = coutAlign / c0B;
    const int64_t n1G = CeilDivI64(cinG, kPolyN0);

    // Phase decomposition depends strictly on static (hk, wk, sh, sw, dh, dw, pt, pl)
    const int64_t gh = GcdI64(sh, dh);
    const int64_t gw = GcdI64(sw, dw);
    const int64_t stepKh = sh / gh;
    const int64_t stepKw = sw / gw;

    std::vector<PolyPhaseTapList> activePhases;
    activePhases.reserve(static_cast<size_t>(sh * sw));
    int64_t k1Tot = 0;
    for (int64_t ph = 0; ph < sh; ++ph) {
        int64_t khCnt = 0;
        int64_t khMax = 0;
        for (int64_t k = 0; k < hk; ++k) {
            if (ModPosI64(ph + pt - k * dh, sh) == 0) {
                ++khCnt;
                khMax = k;
            }
        }
        if (khCnt == 0) {
            continue;
        }
        for (int64_t pw = 0; pw < sw; ++pw) {
            int64_t kwCnt = 0;
            int64_t kwMax = 0;
            for (int64_t k = 0; k < wk; ++k) {
                if (ModPosI64(pw + pl - k * dw, sw) == 0) {
                    ++kwCnt;
                    kwMax = k;
                }
            }
            if (kwCnt == 0) {
                continue;
            }
            PolyPhaseTapList ptl;
            ptl.taps.reserve(static_cast<size_t>(khCnt * kwCnt));
            for (int64_t th = 0; th < khCnt; ++th) {
                const int64_t kh = khMax - th * stepKh;
                for (int64_t tw = 0; tw < kwCnt; ++tw) {
                    const int64_t kw = kwMax - tw * stepKw;
                    ptl.taps.emplace_back(kh, kw);
                }
            }
            const int64_t tCnt = static_cast<int64_t>(ptl.taps.size());
            k1Tot += isA16W8 ? ((c1A * tCnt) / 2) : (c1B * tCnt);
            activePhases.push_back(std::move(ptl));
        }
    }
    if (k1Tot <= 0 || k1Tot != c1B * hk * wk) {
        return false;
    }

    uint64_t totalOutBytes = 0ULL;
    if (!CheckedMulU64(static_cast<uint64_t>(groups), static_cast<uint64_t>(k1Tot), totalOutBytes) ||
        !CheckedMulU64(totalOutBytes, static_cast<uint64_t>(n1G), totalOutBytes) ||
        !CheckedMulU64(totalOutBytes, static_cast<uint64_t>(kPolyFractalBytes), totalOutBytes) ||
        totalOutBytes == 0ULL || totalOutBytes > (1ULL << 30)) {
        return false;
    }
    std::vector<uint8_t> foldedBytes(static_cast<size_t>(totalOutBytes), 0U);
    const uint8_t* srcRaw = srcTensor.GetData();

    auto srcElemIdx = [&](int64_t g, int64_t coutLocal, int64_t kh, int64_t kw, int64_t cinLocal) -> uint64_t {
        const uint64_t coutAbs = static_cast<uint64_t>(g * coutG + coutLocal);
        if (srcFmt == FORMAT_NCHW) {
            return ((coutAbs * static_cast<uint64_t>(cinG) + static_cast<uint64_t>(cinLocal)) *
                        static_cast<uint64_t>(hk) +
                    static_cast<uint64_t>(kh)) *
                       static_cast<uint64_t>(wk) +
                   static_cast<uint64_t>(kw);
        }
        if (srcFmt == FORMAT_HWCN) {
            return ((static_cast<uint64_t>(kh) * static_cast<uint64_t>(wk) + static_cast<uint64_t>(kw)) *
                        static_cast<uint64_t>(cinG) +
                    static_cast<uint64_t>(cinLocal)) *
                       static_cast<uint64_t>(oriCout) +
                   coutAbs;
        }
        return ((coutAbs * static_cast<uint64_t>(hk) + static_cast<uint64_t>(kh)) *
                    static_cast<uint64_t>(wk) +
                static_cast<uint64_t>(kw)) *
                   static_cast<uint64_t>(cinG) +
               static_cast<uint64_t>(cinLocal);
    };

    auto readFp16Bits = [&](uint64_t elemIdx) -> uint16_t {
        if (srcDtype == DT_FLOAT16) {
            uint16_t v = 0U;
            std::memcpy(&v, srcRaw + elemIdx * 2ULL, sizeof(v));
            return v;
        }
        float fv = 0.0f;
        std::memcpy(&fv, srcRaw + elemIdx * 4ULL, sizeof(fv));
        return FloatToFp16Rne(fv);
    };

    for (int64_t g = 0; g < groups; ++g) {
        int64_t phK1Base = 0;
        for (const auto& phase : activePhases) {
            const int64_t tCnt = static_cast<int64_t>(phase.taps.size());
            if (isA16W16) {
                for (int64_t c1b = 0; c1b < c1B; ++c1b) {
                    for (int64_t t = 0; t < tCnt; ++t) {
                        const int64_t kh = phase.taps[static_cast<size_t>(t)].first;
                        const int64_t kw = phase.taps[static_cast<size_t>(t)].second;
                        const int64_t k1Abs = g * k1Tot + phK1Base + c1b * tCnt + t;
                        for (int64_t n1 = 0; n1 < n1G; ++n1) {
                            const uint64_t fracOff =
                                (static_cast<uint64_t>(k1Abs) * static_cast<uint64_t>(n1G) +
                                 static_cast<uint64_t>(n1)) *
                                static_cast<uint64_t>(kPolyFractalBytes);
                            for (int64_t n0 = 0; n0 < kPolyN0; ++n0) {
                                const int64_t cinLocal = n1 * kPolyN0 + n0;
                                if (cinLocal >= cinG) {
                                    break;
                                }
                                uint8_t* rowPtr = foldedBytes.data() + fracOff + static_cast<uint64_t>(n0) * 32ULL;
                                for (int64_t c0 = 0; c0 < kPolyFp16C0; ++c0) {
                                    const int64_t coutLocal = c1b * kPolyFp16C0 + c0;
                                    if (coutLocal >= coutG) {
                                        break;
                                    }
                                    const uint16_t hBits = readFp16Bits(srcElemIdx(g, coutLocal, kh, kw, cinLocal));
                                    std::memcpy(rowPtr + static_cast<uint64_t>(c0) * 2ULL, &hBits, sizeof(hBits));
                                }
                            }
                        }
                    }
                }
                phK1Base += c1B * tCnt;
            } else if (isA8W8) {
                for (int64_t c1b = 0; c1b < c1B; ++c1b) {
                    for (int64_t t = 0; t < tCnt; ++t) {
                        const int64_t kh = phase.taps[static_cast<size_t>(t)].first;
                        const int64_t kw = phase.taps[static_cast<size_t>(t)].second;
                        const int64_t k1Abs = g * k1Tot + phK1Base + c1b * tCnt + t;
                        for (int64_t n1 = 0; n1 < n1G; ++n1) {
                            const uint64_t fracOff =
                                (static_cast<uint64_t>(k1Abs) * static_cast<uint64_t>(n1G) +
                                 static_cast<uint64_t>(n1)) *
                                static_cast<uint64_t>(kPolyFractalBytes);
                            for (int64_t n0 = 0; n0 < kPolyN0; ++n0) {
                                const int64_t cinLocal = n1 * kPolyN0 + n0;
                                if (cinLocal >= cinG) {
                                    break;
                                }
                                uint8_t* rowPtr = foldedBytes.data() + fracOff + static_cast<uint64_t>(n0) * 32ULL;
                                for (int64_t c0 = 0; c0 < kPolyInt8C0; ++c0) {
                                    const int64_t coutLocal = c1b * kPolyInt8C0 + c0;
                                    if (coutLocal >= coutG) {
                                        break;
                                    }
                                    rowPtr[c0] = srcRaw[srcElemIdx(g, coutLocal, kh, kw, cinLocal)];
                                }
                            }
                        }
                    }
                }
                phK1Base += c1B * tCnt;
            } else {
                // A16W8: pair consecutive (c1_16, tap) 16B half-blocks strictly within this phase
                const int64_t k1Ph = (c1A * tCnt) / 2;
                for (int64_t k1 = 0; k1 < k1Ph; ++k1) {
                    const int64_t u0 = 2 * k1;
                    const int64_t u1 = u0 + 1;
                    const int64_t c1a0 = u0 / tCnt;
                    const int64_t t0 = u0 % tCnt;
                    const int64_t c1a1 = u1 / tCnt;
                    const int64_t t1 = u1 % tCnt;
                    const int64_t kh0 = phase.taps[static_cast<size_t>(t0)].first;
                    const int64_t kw0 = phase.taps[static_cast<size_t>(t0)].second;
                    const int64_t kh1 = phase.taps[static_cast<size_t>(t1)].first;
                    const int64_t kw1 = phase.taps[static_cast<size_t>(t1)].second;
                    const int64_t k1Abs = g * k1Tot + phK1Base + k1;
                    for (int64_t n1 = 0; n1 < n1G; ++n1) {
                        const uint64_t fracOff =
                            (static_cast<uint64_t>(k1Abs) * static_cast<uint64_t>(n1G) +
                             static_cast<uint64_t>(n1)) *
                            static_cast<uint64_t>(kPolyFractalBytes);
                        for (int64_t n0 = 0; n0 < kPolyN0; ++n0) {
                            const int64_t cinLocal = n1 * kPolyN0 + n0;
                            if (cinLocal >= cinG) {
                                break;
                            }
                            uint8_t* rowPtr = foldedBytes.data() + fracOff + static_cast<uint64_t>(n0) * 32ULL;
                            for (int64_t c0 = 0; c0 < kPolyFp16C0; ++c0) {
                                const int64_t cout0 = c1a0 * kPolyFp16C0 + c0;
                                if (cout0 < coutG) {
                                    rowPtr[c0] = srcRaw[srcElemIdx(g, cout0, kh0, kw0, cinLocal)];
                                }
                                const int64_t cout1 = c1a1 * kPolyFp16C0 + c0;
                                if (cout1 < coutG) {
                                    rowPtr[kPolyFp16C0 + c0] = srcRaw[srcElemIdx(g, cout1, kh1, kw1, cinLocal)];
                                }
                            }
                        }
                    }
                }
                phK1Base += k1Ph;
            }
        }
    }

    outDesc = TensorDesc();
    outDesc.SetDataType(wDtype);
    outDesc.SetOriginDataType(wDtype);
    outDesc.SetOriginFormat(FORMAT_NDHWC);
    outDesc.SetOriginShape(Shape({oriCout, 1, hk, wk, cinG}));
    outDesc.SetFormat(FORMAT_FRACTAL_Z);
    outDesc.SetShape(Shape({groups * k1Tot, n1G, kPolyN0, c0B}));
    outTensor = Tensor(outDesc, foldedBytes);
    return true;
}

bool FoldAsymPhaseBiasConst(const TensorDesc& srcFilterDesc, const Tensor& srcFilterTensor,
                            const int32_t* origBiasPtr, int64_t groups, int64_t sh, int64_t sw,
                            int64_t dh, int64_t dw, int64_t pt, int64_t pl, int32_t effOffsetX,
                            TensorDesc& outBiasDesc, Tensor& outBiasTensor)
{
    constexpr int64_t kMaxPolyStride = 64;
    constexpr int64_t kMaxPolyPhases = 256;
    if (effOffsetX == 0 || groups <= 0 || sh <= 0 || sw <= 0 || dh <= 0 || dw <= 0 || pt < 0 || pl < 0 ||
        sh > kMaxPolyStride || sw > kMaxPolyStride || sh * sw > kMaxPolyPhases || sh * sw <= 1) {
        return false;
    }

    Format srcFmt = srcFilterDesc.GetFormat();
    std::vector<int64_t> srcDims = srcFilterDesc.GetShape().GetDims();
    if (srcFmt == FORMAT_ND || srcFmt == FORMAT_RESERVED) {
        srcFmt = srcFilterDesc.GetOriginFormat();
        srcDims = srcFilterDesc.GetOriginShape().GetDims();
    }
    if ((srcFmt != FORMAT_NCHW && srcFmt != FORMAT_NHWC && srcFmt != FORMAT_HWCN) || srcDims.size() != 4U ||
        srcFilterDesc.GetDataType() != DT_INT8) {
        return false;
    }
    for (int64_t d : srcDims) {
        if (d <= 0) {
            return false;
        }
    }

    int64_t oriCout = 0;
    int64_t cinG = 0;
    int64_t hk = 0;
    int64_t wk = 0;
    if (srcFmt == FORMAT_NCHW) {
        oriCout = srcDims[0];
        cinG = srcDims[1];
        hk = srcDims[2];
        wk = srcDims[3];
    } else if (srcFmt == FORMAT_NHWC) {
        oriCout = srcDims[0];
        hk = srcDims[1];
        wk = srcDims[2];
        cinG = srcDims[3];
    } else {
        hk = srcDims[0];
        wk = srcDims[1];
        cinG = srcDims[2];
        oriCout = srcDims[3];
    }
    if (oriCout % groups != 0) {
        return false;
    }
    const int64_t coutG = oriCout / groups;
    const int64_t oriCin = groups * cinG;
    const int64_t nPhases = sh * sw;

    uint64_t expectedFilterBytes = 0ULL;
    uint64_t outElems = 0ULL;
    uint64_t outBytes = 0ULL;
    const uint64_t outBytesLimit = (1ULL << 28);
    if (srcFilterTensor.GetData() == nullptr ||
        !CheckedMulU64(static_cast<uint64_t>(oriCout), static_cast<uint64_t>(cinG), expectedFilterBytes) ||
        !CheckedMulU64(expectedFilterBytes, static_cast<uint64_t>(hk), expectedFilterBytes) ||
        !CheckedMulU64(expectedFilterBytes, static_cast<uint64_t>(wk), expectedFilterBytes) ||
        srcFilterTensor.GetSize() != expectedFilterBytes ||
        !CheckedMulU64(static_cast<uint64_t>(nPhases), static_cast<uint64_t>(oriCin), outElems) ||
        !CheckedMulU64(outElems, static_cast<uint64_t>(sizeof(int32_t)), outBytes) ||
        outElems == 0ULL || outBytes > outBytesLimit) {
        return false;
    }

    const int64_t gh = GcdI64(sh, dh);
    const int64_t gw = GcdI64(sw, dw);
    const int64_t stepKh = sh / gh;
    const int64_t stepKw = sw / gw;

    // Collect taps for every phase p = ph * sw + pw in [0, sh * sw); empty phases have taps.empty().
    std::vector<PolyPhaseTapList> allPhases(static_cast<size_t>(nPhases));
    for (int64_t ph = 0; ph < sh; ++ph) {
        int64_t khCnt = 0;
        int64_t khMax = 0;
        for (int64_t k = 0; k < hk; ++k) {
            if (ModPosI64(ph + pt - k * dh, sh) == 0) {
                ++khCnt;
                khMax = k;
            }
        }
        if (khCnt == 0) {
            continue;
        }
        for (int64_t pw = 0; pw < sw; ++pw) {
            int64_t kwCnt = 0;
            int64_t kwMax = 0;
            for (int64_t k = 0; k < wk; ++k) {
                if (ModPosI64(pw + pl - k * dw, sw) == 0) {
                    ++kwCnt;
                    kwMax = k;
                }
            }
            if (kwCnt == 0) {
                continue;
            }
            auto& ptl = allPhases[static_cast<size_t>(ph * sw + pw)];
            ptl.taps.reserve(static_cast<size_t>(khCnt * kwCnt));
            for (int64_t th = 0; th < khCnt; ++th) {
                const int64_t kh = khMax - th * stepKh;
                for (int64_t tw = 0; tw < kwCnt; ++tw) {
                    const int64_t kw = kwMax - tw * stepKw;
                    ptl.taps.emplace_back(kh, kw);
                }
            }
        }
    }

    const uint8_t* srcRaw = srcFilterTensor.GetData();
    auto srcElemIdx = [&](int64_t g, int64_t coutLocal, int64_t kh, int64_t kw, int64_t cinLocal) -> uint64_t {
        const uint64_t coutAbs = static_cast<uint64_t>(g * coutG + coutLocal);
        if (srcFmt == FORMAT_NCHW) {
            return ((coutAbs * static_cast<uint64_t>(cinG) + static_cast<uint64_t>(cinLocal)) *
                        static_cast<uint64_t>(hk) +
                    static_cast<uint64_t>(kh)) *
                       static_cast<uint64_t>(wk) +
                   static_cast<uint64_t>(kw);
        }
        if (srcFmt == FORMAT_HWCN) {
            return ((static_cast<uint64_t>(kh) * static_cast<uint64_t>(wk) + static_cast<uint64_t>(kw)) *
                        static_cast<uint64_t>(cinG) +
                    static_cast<uint64_t>(cinLocal)) *
                       static_cast<uint64_t>(oriCout) +
                   coutAbs;
        }
        return ((coutAbs * static_cast<uint64_t>(hk) + static_cast<uint64_t>(kh)) *
                    static_cast<uint64_t>(wk) +
                static_cast<uint64_t>(kw)) *
                   static_cast<uint64_t>(cinG) +
               static_cast<uint64_t>(cinLocal);
    };

    // Output layout: 1D DT_INT32 [g][p][cin_g] of total length groups * nPhases * cinG == nPhases * oriCin.
    std::vector<int32_t> foldedBias(static_cast<size_t>(outElems), 0);
    std::vector<int64_t> sAll(static_cast<size_t>(cinG), 0);
    const int64_t ox64 = static_cast<int64_t>(effOffsetX);

    for (int64_t g = 0; g < groups; ++g) {
        std::fill(sAll.begin(), sAll.end(), 0);
        for (int64_t co = 0; co < coutG; ++co) {
            for (int64_t kh = 0; kh < hk; ++kh) {
                for (int64_t kw = 0; kw < wk; ++kw) {
                    for (int64_t c = 0; c < cinG; ++c) {
                        const int8_t wVal = static_cast<int8_t>(srcRaw[srcElemIdx(g, co, kh, kw, c)]);
                        sAll[static_cast<size_t>(c)] += static_cast<int64_t>(wVal);
                    }
                }
            }
        }
        for (int64_t p = 0; p < nPhases; ++p) {
            const auto& taps = allPhases[static_cast<size_t>(p)].taps;
            for (int64_t c = 0; c < cinG; ++c) {
                int64_t sPhase = 0;
                for (const auto& tap : taps) {
                    for (int64_t co = 0; co < coutG; ++co) {
                        const int8_t wVal = static_cast<int8_t>(srcRaw[srcElemIdx(g, co, tap.first, tap.second, c)]);
                        sPhase += static_cast<int64_t>(wVal);
                    }
                }
                const int64_t b0 = (origBiasPtr != nullptr) ? static_cast<int64_t>(origBiasPtr[g * cinG + c]) : 0;
                const int64_t delta = ox64 * (sAll[static_cast<size_t>(c)] - sPhase);
                const uint32_t effU32 = static_cast<uint32_t>(static_cast<uint64_t>(b0) + static_cast<uint64_t>(delta));
                foldedBias[static_cast<size_t>((g * nPhases + p) * cinG + c)] = static_cast<int32_t>(effU32);
            }
        }
    }

    outBiasDesc = TensorDesc();
    outBiasDesc.SetDataType(DT_INT32);
    outBiasDesc.SetOriginDataType(DT_INT32);
    outBiasDesc.SetFormat(FORMAT_ND);
    outBiasDesc.SetOriginFormat(FORMAT_ND);
    outBiasDesc.SetShape(Shape({static_cast<int64_t>(outElems)}));
    outBiasDesc.SetOriginShape(Shape({static_cast<int64_t>(outElems)}));
    outBiasTensor = Tensor(outBiasDesc, reinterpret_cast<const uint8_t*>(foldedBias.data()),
                           static_cast<size_t>(outBytes));
    return true;
}
} // namespace

void Conv2DTransposeFixpipeFusionPass::InitMember()
{
    ConvBackpropFusionBasePass::InitMember();
    postCubeNode = nullptr;
    postCubeFusionOps.clear();
    hasPostCube = false;
    hasScale = false;
    hasBias = false;
    hasScale1 = false;
    allPostCubeNodes.clear();
    allPostCubeFusionOps.clear();
    allOtherNodes.clear();
    outputCase = Conv2DTransposeFixpipeFusion::OutputCase::SINGLE;
    firstOutputNode = nullptr;
    convTransposeOutputDesc = TensorDesc();
    hasRearrangeWeight = false;
    usePolyphaseWeightFold = false;
    polyWeightDesc = TensorDesc();
    polyWeightTensor = Tensor();
    usePrefoldedPhaseBias = false;
    polyBiasDesc = TensorDesc();
    polyBiasTensor = Tensor();
    biasDesc = TensorDesc();
    outputDesc1 = TensorDesc();
    outputPadding = {0, 0, 0, 0};
    offsetX = 0;
    fusionMode = DEFAULT_FUSION_MODE;
    requantOffset = 0.0f;
    requantOffset1 = 0.0f;
    quantOffsetsByPostCubeName.clear();
    transposeNode = nullptr;
    transposeOutputDesc = TensorDesc();
    hasFusedTranspose = false;
}

ge::AscendString Conv2DTransposeFixpipeFusionPass::GetNodeType() const
{
    static const AscendString kPassName(FUSION_NAME.c_str());
    return kPassName;
}

bool Conv2DTransposeFixpipeFusionPass::MeetRequirements(const GNode& convTransposeNode)
{
    OP_LOGD(GetNodeType().GetString(), "Enter MeetRequirements");

    // soc check: support DAV_3510 arch or cube_vector_combine = fuse
    OP_CHECK_IF(!ConvFusionUtilsPassAlias::CheckSocList(SUPPORT_SOC_LIST, npuArch, true),
                OP_LOGD(GetNodeType().GetString(), "Current soc not supported, no fusion."), return false);

    return true;
}

bool Conv2DTransposeFixpipeFusionPass::GetNodeDesc(const GNode& node)
{
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeDesc(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeDesc failed"), return false);

    // for 2D transpose, x and filter are both 4 dims input
    OP_CHECK_IF(!Update2DInputDesc(input1Desc), OP_LOGE(GetNodeType().GetString(), "Update input1Desc failed"),
                return false);
    OP_CHECK_IF(!Update2DInputDesc(input2Desc), OP_LOGE(GetNodeType().GetString(), "Update input2Desc failed"),
                return false);

    // fp32 x/filter is converted to the fp16 path of ExtendConvTranspose (migrated from the
    // original fixpipe pass), the A16W8 rearrange condition below reads the converted dtype
    if (input1Desc.GetDataType() == ge::DT_FLOAT) {
        input1Desc.SetDataType(ge::DT_FLOAT16);
    }
    if (input2Desc.GetDataType() == ge::DT_FLOAT) {
        input2Desc.SetDataType(ge::DT_FLOAT16);
    }

    hasBias = node.GetInputsSize() > static_cast<size_t>(BIAS_INDEX);
    if (hasBias) {
        OP_CHECK_IF(node.GetInputDesc(BIAS_INDEX, biasDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Get bias desc failed"), return false);
        if (IsDav5162Arch() && biasDesc.GetDataType() == ge::DT_FLOAT) {
            biasDesc.SetDataType(ge::DT_FLOAT16);
        }
    }

    return true;
}

bool Conv2DTransposeFixpipeFusionPass::GetNodeAttrs(const GNode& node)
{
    // the base pass also reads hf32/_op_impl_mode_enum/padding, they are not propagated to
    // ExtendConvTranspose: only int8 x + int8 filter and fp16 x + int8 filter (A16W8) are fused
    // by this pass, so there is no fp32 or hf32 path
    OP_CHECK_IF(!ConvBackpropFusionBasePass::GetNodeAttrs(node),
                OP_LOGE(GetNodeType().GetString(), "Base GetNodeAttrs failed"), return false);

    // output_padding/offset_x keep the default values reset by InitMember when the attrs are absent
    if (node.GetAttr("output_padding", outputPadding) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get output_padding attr failed, use default value.");
    }
    if (node.GetAttr("offset_x", offsetX) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get offset_x attr failed, use default value.");
    }

    // expand 2D attrs to 3D: strides/dilations/output_padding insert D dim, pads insert 2 pad values ahead
    ConvBackpropFusionUtilsPass::ExpandAttrs(convBpAttr.strides, convBpAttr.pads, convBpAttr.dilations,
                                             convBpAttr.dataFormat, &outputPadding);

    // ExtendConvTranspose needs 5 strides/dilations and 6 pads, invalid attrs would produce a wrong kernel
    if (convBpAttr.strides.size() != static_cast<size_t>(CONV_DIM_LENGTH)) {
        OP_LOGD(GetNodeType().GetString(), "The size of strides is %zu, it should be %d, no fusion.",
                convBpAttr.strides.size(), CONV_DIM_LENGTH);
        return false;
    }
    if (convBpAttr.dilations.size() != static_cast<size_t>(CONV_DIM_LENGTH)) {
        OP_LOGD(GetNodeType().GetString(), "The size of dilations is %zu, it should be %d, no fusion.",
                convBpAttr.dilations.size(), CONV_DIM_LENGTH);
        return false;
    }
    if (convBpAttr.pads.size() != PADS_3D_SIZE) {
        OP_LOGD(GetNodeType().GetString(), "The size of pads is %zu, it should be %zu, no fusion.",
                convBpAttr.pads.size(), PADS_3D_SIZE);
        return false;
    }

    return true;
}

void Conv2DTransposeFixpipeFusionPass::SelectPostCubePassByWhiteList(
    std::vector<ops::PostCubePassInfo>& matchLists) const
{
    std::vector<ops::PostCubePassInfo> tmpLists(matchLists);
    matchLists.clear();
    for (auto& postCubePass : tmpLists) {
        bool allNodesSupported = true;
        for (auto& opNode : postCubePass.m_opnodes) {
            auto curNode = opNode.GetNode();
            AscendString nodeType;
            if (curNode == nullptr || curNode->GetType(nodeType) != GRAPH_SUCCESS ||
                std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), nodeType) ==
                    SUPPORTED_NODE_TYPES.end()) {
                OP_LOGD(GetNodeType().GetString(), "Node type[%s] is not supported, removing cur list.",
                        curNode == nullptr ? "null" : nodeType.GetString());
                allNodesSupported = false;
                break;
            }
        }
        if (allNodesSupported) {
            matchLists.push_back(postCubePass);
        }
    }
}

bool Conv2DTransposeFixpipeFusionPass::HasScaleNode() const { return IsScaleEnable(postCubeFusionOps); }

bool Conv2DTransposeFixpipeFusionPass::HasReluNode() const { return IsReluEnable(postCubeFusionOps); }

bool Conv2DTransposeFixpipeFusionPass::IsScaleEnable(const std::vector<ge::AscendString>& fusionOps) const
{
    return std::find(fusionOps.begin(), fusionOps.end(), kAscendDequantOp) != fusionOps.end() ||
           std::find(fusionOps.begin(), fusionOps.end(), kAscendRequantOp) != fusionOps.end() ||
           std::find(fusionOps.begin(), fusionOps.end(), kAscendQuantOp) != fusionOps.end();
}

bool Conv2DTransposeFixpipeFusionPass::IsReluEnable(const std::vector<ge::AscendString>& fusionOps) const
{
    return std::find(fusionOps.begin(), fusionOps.end(), kReluOp) != fusionOps.end();
}

bool Conv2DTransposeFixpipeFusionPass::IsCubeVectorFusePlatform() const
{
    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        GRAPH_SUCCESS) {
        return false;
    }
    return conv_arch::IsCubeVectorFuseSoc(platformInfo);
}

void Conv2DTransposeFixpipeFusionPass::CheckOutputTranspose(const GNode& outputNode)
{
    hasFusedTranspose = false;
    transposeNode = nullptr;

    // the Transpose successor is removed only when it is the single consumer of the output path
    // and its output is 4D NHWC (migrated from the original fixpipe pass)
    auto outNodes = outputNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    if (outNodes.size() != 1 || outNodes[0].first == nullptr) {
        return;
    }
    AscendString nodeType;
    if (outNodes[0].first->GetType(nodeType) != GRAPH_SUCCESS || nodeType != TRANSPOSE_OP) {
        return;
    }
    TensorDesc outDesc;
    if (outNodes[0].first->GetOutputDesc(OUTPUT_INDEX, outDesc) != GRAPH_SUCCESS) {
        return;
    }
    if (outDesc.GetFormat() != ge::FORMAT_NHWC || outDesc.GetShape().GetDimNum() != TRANSPOSE_OUTPUT_DIM) {
        return;
    }

    hasFusedTranspose = true;
    transposeNode = outNodes[0].first;
    transposeOutputDesc = outDesc;
}

ge::GNodePtr Conv2DTransposeFixpipeFusionPass::GetScaleSetM1Node(const GNode& postCubeNode) const
{
    auto setM1Pair = postCubeNode.GetInDataNodesAndPortIndexs(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX);
    FUSION_PASS_CHECK_NOLOG(setM1Pair.first == nullptr, return nullptr);
    AscendString setM1Type;
    FUSION_PASS_CHECK_NOLOG(setM1Pair.first->GetType(setM1Type) != GRAPH_SUCCESS || setM1Type != SET_M1_DEQUANT_OP,
                            return nullptr);
    return setM1Pair.first;
}

void Conv2DTransposeFixpipeFusionPass::CaptureRequantOffsets(const std::string& nodeName,
                                                             const std::vector<ops::PostCubePassInfo>& matchLists)
{
    for (const auto& pass : matchLists) {
        // The INT8 output can be an AscendQuant or an AscendDequant produced by
        // dequant/requant processing. Keep the offset of the final quantized op
        // on each branch before PostCube removes it.
        for (size_t index = pass.m_opnodes.size(); index > 1; --index) {
            const auto& quantNode = pass.m_opnodes[index - 1].GetNode();
            if (quantNode == nullptr) {
                continue;
            }
            AscendString nodeType;
            if (quantNode->GetType(nodeType) != GRAPH_SUCCESS ||
                (nodeType != kAscendQuantOp && nodeType != kAscendRequantOp && nodeType != kAscendDequantOp)) {
                continue;
            }
            TensorDesc quantOutputDesc;
            if (quantNode->GetOutputDesc(OUTPUT_INDEX, quantOutputDesc) != GRAPH_SUCCESS ||
                quantOutputDesc.GetDataType() != ge::DT_INT8) {
                continue;
            }
            int32_t zeroPoint = 0;
            if (GetZeroPointAttr(*quantNode, zeroPoint)) {
                quantOffsetsByPostCubeName[nodeName + "_pass." + std::to_string(pass.pass_index)] = zeroPoint;
                break;
            }
        }
    }
}

void Conv2DTransposeFixpipeFusionPass::ResolveRequantOffset()
{
    requantOffset = 0.0f;
    requantOffset1 = 0.0f;
    if (hasScale && outputDesc.GetDataType() == ge::DT_INT8) {
        auto setM1Node = GetScaleSetM1Node(*postCubeNode);
        if (setM1Node != nullptr) {
            requantOffset = ResolveRequantZeroPoint(*setM1Node, *postCubeNode);
        }
    }
    // The second requant path must be checked independently: y0 may be FP16 while y1 is INT8.
    if (hasScale1 && outputDesc1.GetDataType() == ge::DT_INT8 && !allPostCubeNodes.empty()) {
        auto setM1Node1 = GetScaleSetM1Node(*allPostCubeNodes.back());
        if (setM1Node1 != nullptr) {
            requantOffset1 = ResolveRequantZeroPoint(*setM1Node1, *allPostCubeNodes.back());
        }
    }
}

float Conv2DTransposeFixpipeFusionPass::ResolveRequantZeroPoint(const GNode& setM1Node, const GNode& postCubeNode) const
{
    AscendString postCubeName;
    if (postCubeNode.GetName(postCubeName) == GRAPH_SUCCESS) {
        const auto quantOffset = quantOffsetsByPostCubeName.find(postCubeName.GetString());
        if (quantOffset != quantOffsetsByPostCubeName.end()) {
            return static_cast<float>(quantOffset->second & kRequantZeroPointMask);
        }
    }
    int32_t requantZeroPoint = 0;
    if (GetQuantOffsetFromFixPipe(postCubeNode, requantZeroPoint)) {
        OP_LOGD(GetNodeType().GetString(), "Use FixPipe quant_scale_1 offset %d for requant M1.", requantZeroPoint);
        return static_cast<float>(requantZeroPoint & kRequantZeroPointMask);
    }
    // Existing graphs can provide a FixPipe without a selected quantized output match.
    if (!GetZeroPointAttr(setM1Node, requantZeroPoint) && !GetZeroPointAttr(postCubeNode, requantZeroPoint)) {
        requantZeroPoint = kSymmetricInt8RequantZeroPoint;
        std::string postCubeName;
        (void)ConvBackpropFusionUtilsPass::GetNodeName(postCubeNode, postCubeName);
        OP_LOGW(GetNodeType().GetString(),
                "No requant zero point attr on node[%s] or the postcube node[%s], use the "
                "symmetric int8 requant zero point %d.",
                SET_M1_DEQUANT_OP.GetString(), postCubeName.c_str(), kSymmetricInt8RequantZeroPoint);
    }
    // return the 9-bit encoded field value, Replacement sets it as the float "offset" attr
    return static_cast<float>(requantZeroPoint & kRequantZeroPointMask);
}

bool Conv2DTransposeFixpipeFusionPass::NeedRearrangeWeightNode() const
{
    // A16W8 weight trans (fp16/fp32 x + int8 filter, both group and non-group scenarios, migrated
    // from the original fixpipe pass): the int8 weight is rearranged by the
    // RearrangeA16W8WeightFzOp host node for the AIC; the fp32 x is already converted to fp16
    return input1Desc.GetDataType() == ge::DT_FLOAT16 && input2Desc.GetDataType() == SUPPORT_FILTER_DTYPE;
}

bool Conv2DTransposeFixpipeFusionPass::CreateRearrangeWeightNode(EsGraphBuilder& builder, EsTensorHolder& filterInput,
                                                                 const TensorDesc& filterInputDesc,
                                                                 const std::string& nodeNamePrefix,
                                                                 EsTensorHolder& rearrangeOutput)
{
    auto* innerGraph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(innerGraph == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."), return false);

    // the rearrange op input/output desc follows the filter desc of ExtendConvTranspose (the
    // unsqueezed 3D desc or the kept fractal desc), the output dtype is int8 which the AIC
    // requires for the A16W8 weight
    TensorDesc rearrangeOutDesc = filterInputDesc;
    rearrangeOutDesc.SetDataType(SUPPORT_FILTER_DTYPE);

    std::string rearrangeName = nodeNamePrefix + "_BEFORE_rearrange_a16w8_weight";
    ge::GNode rearrangeNode = ge::es::CompliantNodeBuilder(innerGraph)
                                  .OpType(REARRANGE_A16W8_WEIGHT_FZ_OP.GetString())
                                  .Name(rearrangeName.c_str())
                                  .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                  .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                  .Build();

    // conv2dtranspose consumes the weight in reverse order, the reverse mode and groups attrs
    // keep consistent with the original fixpipe pass
    int64_t rearrangeGroups = convBpAttr.groups;
    int64_t reverseMode = REARRANGE_REVERSE_MODE;
    OP_CHECK_IF(rearrangeNode.SetAttr(kAttrRearrangeGroups, rearrangeGroups) != GRAPH_SUCCESS ||
                    rearrangeNode.SetAttr(kAttrReverseMode, reverseMode) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Set attrs for rearrange weight node failed."), return false);

    auto* filterProducer = filterInput.GetProducer();
    OP_CHECK_IF(filterProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get filter input producer failed."),
                return false);
    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *filterProducer, filterInput.GetProducerOutIndex(),
                                                 rearrangeNode, REARRANGE_INPUT_X_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge from filter input to rearrange weight node failed."),
                return false);
    OP_CHECK_IF(rearrangeNode.UpdateInputDesc(REARRANGE_INPUT_X_INDEX, filterInputDesc) != GRAPH_SUCCESS ||
                    rearrangeNode.UpdateOutputDesc(OUTPUT_INDEX, rearrangeOutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update rearrange weight node desc failed."), return false);

    auto* rearrangeOutHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(rearrangeNode, OUTPUT_INDEX);
    OP_CHECK_IF(rearrangeOutHolder == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get rearrange weight output tensor holder failed."), return false);
    rearrangeOutput = EsTensorHolder(rearrangeOutHolder);
    return true;
}

bool Conv2DTransposeFixpipeFusionPass::ReadAndCheckPostCubeFusionOps(const GNode& postCubeNode,
                                                                     std::vector<AscendString>& fusionOps) const
{
    // read fusion op list from PostCube, all ops must be in white list
    FUSION_PASS_CHECK(postCubeNode.GetAttr(FUSION_OP_LIST, fusionOps) != GRAPH_SUCCESS,
                      OP_LOGE(GetNodeType().GetString(), "Get fusion op list from PostCube unsuccessfully."),
                      return false);

    AscendString supportedListStr = ConvFusionUtilsPassAlias::ListToAscendString(SUPPORTED_NODE_TYPES);
    for (auto& fusionOp : fusionOps) {
        if (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), fusionOp) ==
            SUPPORTED_NODE_TYPES.end()) {
            std::stringstream reason;
            reason << "In the fusion pass " << FUSION_NAME
                   << ", the postcube fusion op list can only contain the following types: "
                   << supportedListStr.GetString() << ", but got " << fusionOp.GetString();
            OP_LOGD(GetNodeType().GetString(), "%s, skip this node.", reason.str().c_str());
            return false;
        }
    }

    if (IsScaleEnable(fusionOps)) {
        // check postcube unit input format: quant_scale_0
        TensorDesc quantScale0Desc;
        FUSION_PASS_CHECK(
            postCubeNode.GetInputDesc(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, quantScale0Desc) != GRAPH_SUCCESS,
            OP_LOGE(GetNodeType().GetString(), "Get PostCube quant_scale_0 tensor desc failed."), return false);
        Format quantScale0Format = quantScale0Desc.GetFormat();
        if (quantScale0Format != FORMAT_ND && quantScale0Format != FORMAT_NCHW) {
            std::string checkFormatStr = ConvFusionUtilsAlias::GeFormatToString(quantScale0Format);
            std::string correctFormat = ConvFusionUtilsAlias::GeFormatToString(FORMAT_ND) + ", " +
                                        ConvFusionUtilsAlias::GeFormatToString(FORMAT_NCHW);
            OP_LOGD(GetNodeType().GetString(),
                    "The format %s of quant_scale_0 is not supported, it should be %s, skip this node.",
                    checkFormatStr.c_str(), correctFormat.c_str());
            return false;
        }

        // check postcube unit input dtype: quant_scale_0, ExtendConvTranspose only accepts uint64 scale
        DataType quantScale0Dtype = quantScale0Desc.GetDataType();
        if (quantScale0Dtype != DT_UINT64) {
            std::string checkDtypeStr = ConvFusionUtilsAlias::GeDtypeToString(quantScale0Dtype);
            std::string correctDtypeStr = ConvFusionUtilsAlias::GeDtypeToString(DT_UINT64);
            OP_LOGD(GetNodeType().GetString(),
                    "The dtype %s of quant_scale_0 is not supported, it should be %s, skip this node.",
                    checkDtypeStr.c_str(), correctDtypeStr.c_str());
            return false;
        }
    }

    return true;
}

void Conv2DTransposeFixpipeFusionPass::CollectOutputNodes(const GNode& convTransposeNode)
{
    auto convOutputNodes = convTransposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& outputNode : convOutputNodes) {
        GNodePtr nodePtr = outputNode.first;
        if (nodePtr == nullptr) {
            continue;
        }
        AscendString nodeType;
        if (nodePtr->GetType(nodeType) != GRAPH_SUCCESS) {
            continue;
        }
        if (nodeType == POST_CUBE_OP) {
            allPostCubeNodes.emplace_back(nodePtr);
        } else {
            // passthrough consumer of the conv2dtranspose output (node + input index)
            allOtherNodes.emplace_back(nodePtr, static_cast<int32_t>(outputNode.second));
        }
    }
}

void Conv2DTransposeFixpipeFusionPass::SetOutputCase()
{
    // the dual output cases are enabled only on the cube vector fuse soc with exactly two
    // outputs (migrated from the updated fixpipe pass), all the other combinations keep the
    // single output behaviour
    if (!IsCubeVectorFusePlatform() || allPostCubeNodes.size() + allOtherNodes.size() != DUAL_OUTPUT_NUM) {
        outputCase = Conv2DTransposeFixpipeFusion::OutputCase::SINGLE;
        return;
    }
    if (allPostCubeNodes.size() == DUAL_OUTPUT_NUM) {
        outputCase = Conv2DTransposeFixpipeFusion::OutputCase::DUAL_FIXPIPE;
        return;
    }
    // The V2 INT8 secondary output is inaccurate on the cube vector fuse SoC when the
    // primary output is FP16. Place the quantized FixPipe path on y0 for mixed outputs;
    // ConstructBoundary maps each output back to its original consumers.
    TensorDesc fixPipeOutputDesc;
    if (allPostCubeNodes[0]->GetOutputDesc(OUTPUT_INDEX, fixPipeOutputDesc) == GRAPH_SUCCESS &&
        fixPipeOutputDesc.GetDataType() == ge::DT_INT8 &&
        (convTransposeOutputDesc.GetDataType() == ge::DT_FLOAT16 ||
         convTransposeOutputDesc.GetDataType() == ge::DT_FLOAT)) {
        outputCase = Conv2DTransposeFixpipeFusion::OutputCase::FIXPIPE_CONV2DT;
        return;
    }
    // For other mixed outputs, retain the original consumer order.
    bool isPostCubeFirst = firstOutputNode == allPostCubeNodes[0];
    outputCase = isPostCubeFirst ? Conv2DTransposeFixpipeFusion::OutputCase::FIXPIPE_CONV2DT :
                                   Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE;
}

PostCubeFusionResult Conv2DTransposeFixpipeFusionPass::GetPostCubeNodes(const GNode& convTransposeNode)
{
    auto convOutputNodes = convTransposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    OP_CHECK_IF(convOutputNodes.empty(),
                OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose has no out data nodes, no postcube fusion."),
                return PostCubeFusionResult::kNoPostCube);

    // remember the first consumer of the conv2dtranspose output for the output order of the
    // mixed dual output cases
    firstOutputNode = convOutputNodes[0].first;

    int32_t postCubeNum = 0;
    for (auto& outputNode : convOutputNodes) {
        GNodePtr nodePtr = outputNode.first;
        if (nodePtr == nullptr) {
            continue;
        }
        AscendString nodeType;
        OP_CHECK_IF(nodePtr->GetType(nodeType) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Get node type failed."),
                    return PostCubeFusionResult::kSkipNode);
        if (nodeType == POST_CUBE_OP) {
            postCubeNum += 1;
        }
    }

    if (postCubeNum == 0) {
        OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose output does not have postcube node, no postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    // collect the FixPipe branches and the passthrough consumers (migrated from the updated
    // fixpipe pass), the dual output cases are decided by the total output count
    CollectOutputNodes(convTransposeNode);
    if (allPostCubeNodes.size() + allOtherNodes.size() > DUAL_OUTPUT_NUM) {
        std::stringstream reason;
        reason << "In the fusion pass " << FUSION_NAME << ", unsupported multiple outputs with "
               << allPostCubeNodes.size() << " postcube and " << allOtherNodes.size() << " other nodes";
        OP_LOGD(GetNodeType().GetString(), "%s, skip this node.", reason.str().c_str());
        return PostCubeFusionResult::kSkipNode;
    }

    // the conv2dtranspose original output desc is the passthrough path desc of the mixed cases
    (void)convTransposeNode.GetOutputDesc(OUTPUT_INDEX, convTransposeOutputDesc);

    // Keep INT8 on y0 when the two FixPipe branches have mixed output dtypes. The V2
    // secondary quantization path saturates for FP16 y0 + INT8 y1; the boundary uses the
    // original FixPipe nodes, so changing their order does not change graph output order.
    if (allPostCubeNodes.size() == DUAL_OUTPUT_NUM) {
        TensorDesc firstOutputDesc;
        TensorDesc secondOutputDesc;
        if (allPostCubeNodes[0]->GetOutputDesc(OUTPUT_INDEX, firstOutputDesc) == GRAPH_SUCCESS &&
            allPostCubeNodes[1]->GetOutputDesc(OUTPUT_INDEX, secondOutputDesc) == GRAPH_SUCCESS &&
            (firstOutputDesc.GetDataType() == ge::DT_FLOAT16 || firstOutputDesc.GetDataType() == ge::DT_FLOAT) &&
            secondOutputDesc.GetDataType() == ge::DT_INT8) {
            std::swap(allPostCubeNodes[0], allPostCubeNodes[1]);
        }
    }

    // the front members always alias the first FixPipe branch for the existing single path logic
    postCubeNode = allPostCubeNodes.front();
    allPostCubeFusionOps.resize(allPostCubeNodes.size());
    for (size_t i = 0; i < allPostCubeNodes.size(); ++i) {
        if (!ReadAndCheckPostCubeFusionOps(*allPostCubeNodes[i], allPostCubeFusionOps[i])) {
            OP_LOGW(GetNodeType().GetString(), "PostCube case not supported, skip this node.");
            return PostCubeFusionResult::kSkipNode;
        }
    }
    postCubeFusionOps = allPostCubeFusionOps.front();
    hasScale1 = allPostCubeNodes.size() > 1 && IsScaleEnable(allPostCubeFusionOps[1]);

    SetOutputCase();
    if (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE) {
        // The only FixPipe is on y1, so its quant_scale_0 feeds scale1 rather than scale0.
        hasScale1 = IsScaleEnable(postCubeFusionOps);
    }

    // more than one FixPipe branch is only handled by the dual output cases, the single output
    // path only adopts the first branch and the leftover FixPipe would break the graph; the
    // equivalent dual outputs (same dtype and same relu behaviour) also keep the dual output
    // form: the two V2 output paths carry the same value, which is functionally equivalent to
    // the single output downgrade of the original fixpipe pass
    if (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::SINGLE &&
        (allPostCubeNodes.size() > 1 || !allOtherNodes.empty())) {
        std::stringstream reason;
        reason << "In the fusion pass " << FUSION_NAME
               << ", the Conv2DTranspose output consumed by both postcube and other nodes is not supported";
        OP_LOGD(GetNodeType().GetString(), "%s, skip this node.", reason.str().c_str());
        return PostCubeFusionResult::kSkipNode;
    }

    return PostCubeFusionResult::kFused;
}

PostCubeFusionResult Conv2DTransposeFixpipeFusionPass::PostCubeFusionImpl(ge::GraphPtr& graph,
                                                                          const GNode& convTransposeNode,
                                                                          ge::CustomPassContext& passContext)
{
    // conv2dtranspose must have output nodes before postcube fusion
    auto convOutputNodes = convTransposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    if (convOutputNodes.empty()) {
        OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose out nodes is empty, skip postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    // the postcube node is created with the conv2dtranspose node name, same as the entity name
    // of the pass reports
    std::string nodeName;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::GetNodeName(convTransposeNode, nodeName) || nodeName.empty(),
                OP_LOGE(GetNodeType().GetString(), "Get node name failed."), return PostCubeFusionResult::kNoPostCube);
    GNodePtr nodePtr = graph->FindNodeByName(nodeName.c_str());
    OP_CHECK_IF(nodePtr == nullptr, OP_LOGE(GetNodeType().GetString(), "Find node by name failed."),
                return PostCubeFusionResult::kNoPostCube);

    // [Step 1] Determine which nodes in the subsequent nodes satisfy postcube hardware unit
    ops::PostCubeUtils postCubeUtils;
    if (postCubeUtils.GetPostCubeNodeList(nodePtr, passContext) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "GetPostCubeNodeList failed, skip postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    // [Step 2] To customize the selection of the postcube fusion range
    SelectPostCubePassByWhiteList(postCubeUtils.m_matchpasses_);

    // [Step 3] PostCube tool method selects 1~2 PostCube paths
    if (postCubeUtils.SelectPostCubeNodeList(true) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "SelectPostCubeNodeList failed, skip postcube fusion.");
        return PostCubeFusionResult::kNoPostCube;
    }

    // [Step 3.5] all skip decisions are made before the creation: CreatePostCubeNode deletes the
    // folded post op chain and the graph cannot be restored afterwards, a skip after it would
    // leave the engine-less FixPipe node in the graph and the graph compile fails with "cannot
    // find engine", so every post-creation check is derived from the selected passes and the
    // original graph before the graph is changed
    if (!CheckPostCubePassesPrepared(convTransposeNode, postCubeUtils.m_matchpasses_)) {
        postCubeUtils.ResetNotSupportPostCubeFusionAttr();
        OP_LOGW(GetNodeType().GetString(), "PostCube case not supported before creation, skip this node.");
        return PostCubeFusionResult::kSkipNode;
    }
    CaptureRequantOffsets(nodeName, postCubeUtils.m_matchpasses_);

    // [Step 4] Create the PostCube operator node and modify the graph, the graph may have been changed
    // even when it fails, so the created nodes are checked in both cases by GetPostCubeNodes
    std::vector<GNodePtr> newNodes;
    if (postCubeUtils.CreatePostCubeNode(nodeName, *graph, newNodes) != GRAPH_SUCCESS) {
        OP_LOGW(GetNodeType().GetString(), "CreatePostCubeNode failed, check the created postcube nodes.");
    }

    // [Step 5] Get the created PostCube node and check the support case
    return GetPostCubeNodes(convTransposeNode);
}

bool Conv2DTransposeFixpipeFusionPass::CheckPostCubePassesPrepared(
    const GNode& convTransposeNode, const std::vector<ops::PostCubePassInfo>& matchLists) const
{
    // no matched pass: the creation below builds nothing and GetPostCubeNodes only adopts a
    // pre-existing FixPipe node, the graph is not changed by this pass
    if (matchLists.empty()) {
        return true;
    }
    // each selected pass creates one FixPipe node consuming the conv2dtranspose output: at
    // most two postcube outputs are supported and the dual output additionally requires the
    // cube vector fuse soc (migrated from the updated fixpipe pass)
    bool fusePlatform = IsCubeVectorFusePlatform();
    if (matchLists.size() > DUAL_OUTPUT_NUM || (matchLists.size() == DUAL_OUTPUT_NUM && !fusePlatform)) {
        std::stringstream reason;
        reason << "In the fusion pass " << FUSION_NAME << ", at most " << DUAL_OUTPUT_NUM
               << " postcube outputs of Conv2DTranspose are supported on the current soc, "
               << "but got " << matchLists.size() << " postcube nodes";
        OP_LOGD(GetNodeType().GetString(), "%s, skip this node.", reason.str().c_str());
        return false;
    }

    // collect the folded post ops of the selected passes: the creation builds the FixPipe
    // fusion_op_list from their types, copies the FixPipe output desc from the last one and
    // deletes all of them from the graph; the scale source and the tail node are traced per
    // pass because every FixPipe branch carries its own quant_scale_0 and output desc
    std::vector<GNodePtr> foldedNodes;
    std::vector<AscendString> foldedNodeNames;
    std::vector<GNodePtr> scaleNodes;
    std::vector<bool> scaleNodesAreQuantOp;
    std::vector<GNodePtr> tailNodes;
    for (auto& postCubePass : matchLists) {
        GNodePtr passScaleNode = nullptr;
        bool passScaleNodeIsQuantOp = false;
        size_t passFoldedNum = 0;
        for (size_t index = 1; index < postCubePass.m_opnodes.size(); ++index) {
            auto foldedNode = postCubePass.m_opnodes[index].GetNode();
            FUSION_PASS_CHECK(foldedNode == nullptr, OP_LOGE(GetNodeType().GetString(), "Get folded post node failed."),
                              return false);
            AscendString foldedType;
            FUSION_PASS_CHECK(foldedNode->GetType(foldedType) != GRAPH_SUCCESS,
                              OP_LOGE(GetNodeType().GetString(), "Get folded post node type failed."), return false);
            AscendString foldedName;
            FUSION_PASS_CHECK(foldedNode->GetName(foldedName) != GRAPH_SUCCESS,
                              OP_LOGE(GetNodeType().GetString(), "Get folded post node name failed."), return false);
            foldedNodes.push_back(foldedNode);
            foldedNodeNames.push_back(foldedName);
            passFoldedNum += 1;
            // the first dequant/requant/quant op is the quant_scale_0 source of the FixPipe
            if (passScaleNode == nullptr &&
                (foldedType == kAscendDequantOp || foldedType == kAscendRequantOp || foldedType == kAscendQuantOp)) {
                passScaleNode = foldedNode;
                passScaleNodeIsQuantOp = foldedType == kAscendQuantOp;
            }
        }
        scaleNodes.push_back(passScaleNode);
        scaleNodesAreQuantOp.push_back(passScaleNodeIsQuantOp);
        // the tail node of the pass is its last folded op, nullptr when the pass folds nothing
        tailNodes.push_back(passFoldedNum > 0 ? foldedNodes.back() : nullptr);
    }

    // every consumer of the conv2dtranspose output must be folded into the FixPipe unless the
    // dual output is enabled on the fuse soc (the unfolded consumers become the passthrough
    // paths, pre-check of the other consumer case in GetPostCubeNodes)
    uint32_t passthroughNum = 0;
    auto convOutputNodes = convTransposeNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& outputNode : convOutputNodes) {
        // GNode handles returned by different apis are distinct objects of the same node, the
        // absorption is decided by the node name instead of the pointer
        AscendString consumerName;
        if (outputNode.first == nullptr || outputNode.first->GetName(consumerName) != GRAPH_SUCCESS ||
            std::find(foldedNodeNames.begin(), foldedNodeNames.end(), consumerName) == foldedNodeNames.end()) {
            if (!fusePlatform) {
                std::stringstream reason;
                reason << "In the fusion pass " << FUSION_NAME
                       << ", the Conv2DTranspose output consumed by both postcube and other nodes is not supported";
                OP_LOGD(GetNodeType().GetString(), "%s, skip this node.", reason.str().c_str());
                return false;
            }
            passthroughNum += 1;
        }
    }
    // the FixPipe branches plus the passthrough consumers take at most the two output paths
    // of the dual output
    if (passthroughNum > 0 && matchLists.size() + passthroughNum > DUAL_OUTPUT_NUM) {
        std::stringstream reason;
        reason << "In the fusion pass " << FUSION_NAME << ", the dual output expects at most " << DUAL_OUTPUT_NUM
               << " output paths, but got " << matchLists.size() << " postcube and " << passthroughNum
               << " passthrough consumers";
        OP_LOGD(GetNodeType().GetString(), "%s, skip this node.", reason.str().c_str());
        return false;
    }
    // a selected pass without any folded op would create a meaningless FixPipe which folds
    // nothing, the conv2dtranspose output consumers above cannot be folded by such a pass either
    FUSION_PASS_CHECK(foldedNodes.empty(),
                      OP_LOGE(GetNodeType().GetString(), "No folded post node in the selected passes."), return false);

    // the FixPipe quant_scale_0 desc is copied from the scale input of the first dequant/requant
    // op with the dtype forced to uint64, its format is carried over, so the scale input must
    // have a producer and a supported format (pre-check of the quant_scale_0 case in
    // ReadAndCheckPostCubeFusionOps; the AscendQuant scale is generated from its attrs and has
    // no original graph source, so it is not checked here)
    for (size_t i = 0; i < scaleNodes.size(); ++i) {
        if (scaleNodes[i] == nullptr || scaleNodesAreQuantOp[i]) {
            continue;
        }
        auto scaleInput = scaleNodes[i]->GetInDataNodesAndPortIndexs(QUANT_OP_SCALE_INPUT_INDEX);
        FUSION_PASS_CHECK(scaleInput.first == nullptr,
                          OP_LOGE(GetNodeType().GetString(), "Get scale input producer failed."), return false);
        TensorDesc quantScale0Desc;
        FUSION_PASS_CHECK(scaleNodes[i]->GetInputDesc(QUANT_OP_SCALE_INPUT_INDEX, quantScale0Desc) != GRAPH_SUCCESS,
                          OP_LOGE(GetNodeType().GetString(), "Get PostCube quant_scale_0 tensor desc failed."),
                          return false);
        Format quantScale0Format = quantScale0Desc.GetFormat();
        if (quantScale0Format != FORMAT_ND && quantScale0Format != FORMAT_NCHW) {
            std::string checkFormatStr = ConvFusionUtilsAlias::GeFormatToString(quantScale0Format);
            std::string correctFormat = ConvFusionUtilsAlias::GeFormatToString(FORMAT_ND) + ", " +
                                        ConvFusionUtilsAlias::GeFormatToString(FORMAT_NCHW);
            OP_LOGD(GetNodeType().GetString(),
                    "The format %s of quant_scale_0 is not supported, it should be %s, skip this node.",
                    checkFormatStr.c_str(), correctFormat.c_str());
            return false;
        }
    }

    // the FixPipe output desc is copied from the output desc of the last folded op of every
    // pass, the final output dtype/format check of the postcube conversion is derived here from
    // the original graph before it is changed
    for (auto& tailNode : tailNodes) {
        if (tailNode == nullptr) {
            continue;
        }
        TensorDesc tailOutputDesc;
        FUSION_PASS_CHECK(tailNode->GetOutputDesc(OUTPUT_INDEX, tailOutputDesc) != GRAPH_SUCCESS,
                          OP_LOGE(GetNodeType().GetString(), "Get postcube output tensor desc failed."), return false);
        DataType outDtype = tailOutputDesc.GetDataType();
        if (std::find(SUPPORT_OUTPUT_DTYPES.begin(), SUPPORT_OUTPUT_DTYPES.end(), outDtype) ==
            SUPPORT_OUTPUT_DTYPES.end()) {
            std::string checkDtypeStr = ConvFusionUtilsAlias::GeDtypeToString(outDtype);
            std::string supportDtypesStr = ConvFusionUtilsAlias::VectorToString(SUPPORT_OUTPUT_DTYPES);
            OP_LOGD(GetNodeType().GetString(),
                    "The output dtype %s of y is not supported, it should be within the range %s, skip this node.",
                    checkDtypeStr.c_str(), supportDtypesStr.c_str());
            return false;
        }
        if (tailOutputDesc.GetFormat() != SUPPORT_FORMAT_2D) {
            std::string checkFormatStr = ConvFusionUtilsAlias::GeFormatToString(tailOutputDesc.GetFormat());
            std::string supportFormatStr = ConvFusionUtilsAlias::GeFormatToString(SUPPORT_FORMAT_2D);
            OP_LOGD(GetNodeType().GetString(),
                    "The output format %s of y is not supported, it should be %s, skip this "
                    "node.",
                    checkFormatStr.c_str(), supportFormatStr.c_str());
            return false;
        }
    }

    return true;
}

bool Conv2DTransposeFixpipeFusionPass::UpdateExtendConvTransposeDesc(GNode& extendConvTransposeNode,
                                                                     const TensorDesc& unsqueezeXOutDesc,
                                                                     const TensorDesc& unsqueezeFilterOutDesc,
                                                                     const TensorDesc& output3DDesc,
                                                                     const TensorDesc& output3DDesc1)
{
    // step1: update input_size, keep the 4 elements desc: ExtendConvTranspose inserts the D dim itself
    // for a 4 elements input_size (see InferShapeForConvBackpropExtend3D), the const data is not changed
    OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(INPUT_SIZE_INDEX, input0Desc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update input_size tensor desc failed."), return false);

    // step2: update x, 2D desc expand to 3D desc by Unsqueeze
    OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(X_INDEX, unsqueezeXOutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update x tensor desc failed."), return false);

    // step3: update filter, 2D desc expand to 3D desc by Unsqueeze; the A16W8 rearrange weight node
    // reuses the same desc with the int8 dtype, which is already int8 for both supported scenarios
    OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(FILTER_INDEX, unsqueezeFilterOutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update filter tensor desc failed."), return false);

    // step4: update bias (use folded [nPhases * oriCin] INT32 desc when A8W8 offset_x != 0 folded)
    if (usePrefoldedPhaseBias) {
        OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(BIAS_INDEX, polyBiasDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update prefolded phase bias tensor desc failed."),
                    return false);
    } else if (hasBias) {
        OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(BIAS_INDEX, biasDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update bias tensor desc failed."), return false);
    }

    // step5: update scale, which comes from PostCube quant_scale_0
    if (hasScale) {
        TensorDesc quantScaleTensor;
        FUSION_PASS_CHECK(
            postCubeNode->GetInputDesc(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, quantScaleTensor) != GRAPH_SUCCESS,
            OP_LOGE(GetNodeType().GetString(), "Get PostCube quant_scale_0 tensor desc failed."), return false);
        quantScaleTensor.SetFormat(FORMAT_ND);
        quantScaleTensor.SetOriginFormat(FORMAT_ND);
        OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(SCALE_INDEX, quantScaleTensor) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update scale tensor desc failed."), return false);
    }

    // step5.5: the dual output updates the scale1 input desc, which comes from the back FixPipe
    // branch quant_scale_0 (migrated from the updated fixpipe pass)
    if (outputCase != Conv2DTransposeFixpipeFusion::OutputCase::SINGLE && hasScale1) {
        TensorDesc quantScaleTensor1;
        FUSION_PASS_CHECK(allPostCubeNodes.back()->GetInputDesc(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                                                quantScaleTensor1) != GRAPH_SUCCESS,
                          OP_LOGE(GetNodeType().GetString(), "Get PostCube quant_scale_0 tensor desc failed."),
                          return false);
        quantScaleTensor1.SetFormat(FORMAT_ND);
        quantScaleTensor1.SetOriginFormat(FORMAT_ND);
        OP_CHECK_IF(extendConvTransposeNode.UpdateInputDesc(SCALE1_INDEX, quantScaleTensor1) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update scale1 tensor desc failed."), return false);
    }

    // step6: update output, 2D output desc expand to 3D desc; the y1 output of the dual output
    // expands its own 2D desc the same way
    OP_CHECK_IF(extendConvTransposeNode.UpdateOutputDesc(OUTPUT_INDEX, output3DDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update output tensor desc failed."), return false);
    if (outputCase != Conv2DTransposeFixpipeFusion::OutputCase::SINGLE) {
        OP_CHECK_IF(extendConvTransposeNode.UpdateOutputDesc(1, output3DDesc1) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update y1 tensor desc failed."), return false);
    }

    return true;
}

int64_t Conv2DTransposeFixpipeFusionPass::GetScaleGraphInputIndex() const
{
    // the replacement graph input index must be continuous from 0, so scale takes the bias slot
    // when the optional bias input is absent
    return hasBias ? SCALE_INDEX : BIAS_INDEX;
}

int64_t Conv2DTransposeFixpipeFusionPass::GetScale1GraphInputIndex() const
{
    // The boundary inputs are packed without gaps even if y0 has no scale0.
    return BIAS_INDEX + (hasBias ? 1 : 0) + (hasScale ? 1 : 0);
}

bool Conv2DTransposeFixpipeFusionPass::PreparePolyphaseWeightFold(const GNode& convTransposeNode)
{
    GNodePtr origConstNode = nullptr;
    int32_t origConstPort = 0;
    TensorDesc origConstDesc;
    Tensor origConstTensor;
    if (!TraceOriginalFilterConst(convTransposeNode, origConstNode, origConstPort, origConstDesc, origConstTensor)) {
        OP_LOGE(GetNodeType().GetString(),
                "Chip 52 single-output ExtendConvTranspose requires static Const filter for offline polyphase fold.");
        return false;
    }

    if (convBpAttr.groups < 0) {
        OP_LOGE(GetNodeType().GetString(), "Invalid negative groups=%ld for offline polyphase fold.",
                static_cast<long>(convBpAttr.groups));
        return false;
    }
    // Reject unresolved dynamic SAME/SAME_UPPER/SAME_LOWER padding modes (pads may be placeholder zeros)
    AscendString padAttrStr;
    if (convTransposeNode.GetAttr("padding", padAttrStr) == GRAPH_SUCCESS && padAttrStr.GetString() != nullptr) {
        const std::string pStr(padAttrStr.GetString());
        if (pStr == "SAME" || pStr == "SAME_UPPER" || pStr == "SAME_LOWER") {
            OP_LOGE(GetNodeType().GetString(), "Unresolved padding=%s not eligible for offline polyphase fold.",
                    pStr.c_str());
            return false;
        }
    }
    AscendString autoPadStr;
    if (convTransposeNode.GetAttr("auto_pad", autoPadStr) == GRAPH_SUCCESS && autoPadStr.GetString() != nullptr) {
        const std::string apStr(autoPadStr.GetString());
        if (apStr == "SAME_UPPER" || apStr == "SAME_LOWER" || apStr == "SAME") {
            OP_LOGE(GetNodeType().GetString(), "Unresolved auto_pad=%s not eligible for offline polyphase fold.",
                    apStr.c_str());
            return false;
        }
    }
    const int64_t groups = (convBpAttr.groups == 0) ? 1 : convBpAttr.groups;
    for (int64_t pVal : convBpAttr.pads) {
        if (pVal < 0) {
            OP_LOGE(GetNodeType().GetString(), "Invalid negative pad=%ld for offline polyphase fold.",
                    static_cast<long>(pVal));
            return false;
        }
    }

    const bool isNcdhw = (convBpAttr.dataFormat == "NCDHW");
    const bool isNdhwc = (convBpAttr.dataFormat == "NDHWC");
    if (!isNcdhw && !isNdhwc) {
        OP_LOGE(GetNodeType().GetString(), "Unsupported data_format=%s for offline polyphase fold.",
                convBpAttr.dataFormat.c_str());
        return false;
    }
    const int64_t sh = isNcdhw ? convBpAttr.strides[3] : convBpAttr.strides[2];
    const int64_t sw = isNcdhw ? convBpAttr.strides[4] : convBpAttr.strides[3];
    const int64_t dh = isNcdhw ? convBpAttr.dilations[3] : convBpAttr.dilations[2];
    const int64_t dw = isNcdhw ? convBpAttr.dilations[4] : convBpAttr.dilations[3];
    const int64_t pt = convBpAttr.pads[2];
    const int64_t pl = convBpAttr.pads[4];

    if (!FoldPolyphaseWeightConst(origConstDesc, origConstTensor, input1Desc.GetDataType(), input2Desc.GetDataType(),
                                  groups, sh, sw, dh, dw, pt, pl, polyWeightDesc, polyWeightTensor)) {
        OP_LOGE(GetNodeType().GetString(), "FoldPolyphaseWeightConst failed for node.");
        return false;
    }
    // Cross-check folded oriCout against static x channel dim (defends against mismatched filter shapes)
    const auto xDims = input1Desc.GetShape().GetDims();
    if (xDims.size() == 4U) {
        const int64_t xC = (input1Desc.GetFormat() == FORMAT_NHWC) ? xDims[3] : xDims[1];
        const auto foldedOriDims = polyWeightDesc.GetOriginShape().GetDims();
        if (xC > 0 && !foldedOriDims.empty() && foldedOriDims[0] != xC) {
            OP_LOGE(GetNodeType().GetString(),
                    "Folded filter Cout=%ld disagrees with input x C=%ld.",
                    static_cast<long>(foldedOriDims[0]), static_cast<long>(xC));
            return false;
        }
    }

    // For A8W8 with asymmetric offset_x != 0 and stride > 1, fold stride-hole compensation offline into
    // a per-phase INT32 Const bias [g][p][cin_g]. Fail-closed here if bias is dynamic (non-Const).
    const int32_t effOffsetX = static_cast<int32_t>(static_cast<int8_t>(offsetX));
    if (input1Desc.GetDataType() == DT_INT8 && input2Desc.GetDataType() == DT_INT8 &&
        effOffsetX != 0 && sh * sw > 1) {
        if (!PreparePrefoldedPhaseBias(convTransposeNode, origConstDesc, origConstTensor,
                                       groups, sh, sw, dh, dw, pt, pl, effOffsetX)) {
            OP_LOGE(GetNodeType().GetString(), "PreparePrefoldedPhaseBias failed for asymmetric A8W8 node.");
            return false;
        }
        usePrefoldedPhaseBias = true;
    }
    return true;
}

bool Conv2DTransposeFixpipeFusionPass::PreparePrefoldedPhaseBias(
    const GNode& convTransposeNode, const TensorDesc& origFilterDesc, const Tensor& origFilterTensor,
    int64_t groups, int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t pt, int64_t pl, int32_t effOffsetX)
{
    const auto foldedOriDims = polyWeightDesc.GetOriginShape().GetDims();
    if (foldedOriDims.size() != 5U || foldedOriDims[4] <= 0) {
        return false;
    }
    const int64_t oriCin = groups * foldedOriDims[4];

    std::vector<int32_t> origBiasBuf;
    const int32_t* origBiasPtr = nullptr;
    if (hasBias) {
        auto biasIn = convTransposeNode.GetInDataNodesAndPortIndexs(BIAS_INDEX);
        if (biasIn.first == nullptr) {
            OP_LOGE(GetNodeType().GetString(), "Asymmetric A8W8 bias input has null producer.");
            return false;
        }
        AscendString biasType;
        if (biasIn.first->GetType(biasType) != GRAPH_SUCCESS ||
            (biasType != "Const" && biasType != "Constant")) {
            OP_LOGE(GetNodeType().GetString(),
                    "Asymmetric A8W8 offline bias fold requires static Const bias, got op_type=%s.",
                    biasType.GetString() == nullptr ? "<null>" : biasType.GetString());
            return false;
        }
        TensorDesc origBiasDesc;
        Tensor origBiasTensor;
        if (biasIn.first->GetOutputDesc(biasIn.second, origBiasDesc) != GRAPH_SUCCESS ||
            biasIn.first->GetAttr("value", origBiasTensor) != GRAPH_SUCCESS) {
            OP_LOGE(GetNodeType().GetString(), "Failed to extract static Const bias tensor value.");
            return false;
        }
        const Format biasFmt = origBiasDesc.GetFormat();
        if (biasFmt != FORMAT_ND && biasFmt != FORMAT_NCHW && biasFmt != FORMAT_RESERVED) {
            OP_LOGE(GetNodeType().GetString(),
                    "Unsupported bias format=%d for asymmetric A8W8 offline bias fold.",
                    static_cast<int>(biasFmt));
            return false;
        }
        std::vector<int64_t> biasDims = origBiasDesc.GetShape().GetDims();
        if (biasDims.empty() && (biasFmt == FORMAT_ND || biasFmt == FORMAT_RESERVED)) {
            biasDims = origBiasDesc.GetOriginShape().GetDims();
        }
        const size_t expectedBytes = static_cast<size_t>(oriCin) * sizeof(int32_t);
        if (origBiasDesc.GetDataType() != DT_INT32 || biasDims.size() != 1U || biasDims[0] != oriCin ||
            origBiasTensor.GetData() == nullptr || origBiasTensor.GetSize() != expectedBytes) {
            OP_LOGE(GetNodeType().GetString(),
                    "Invalid static Const bias for asymmetric A8W8 fold: expected 1D INT32[%ld] (%zu B), got %zu B.",
                    static_cast<long>(oriCin), expectedBytes, origBiasTensor.GetSize());
            return false;
        }
        origBiasBuf.resize(static_cast<size_t>(oriCin));
        std::memcpy(origBiasBuf.data(), origBiasTensor.GetData(), expectedBytes);
        origBiasPtr = origBiasBuf.data();
    }

    return FoldAsymPhaseBiasConst(origFilterDesc, origFilterTensor, origBiasPtr, groups, sh, sw, dh, dw, pt, pl,
                                  effOffsetX, polyBiasDesc, polyBiasTensor);
}

bool Conv2DTransposeFixpipeFusionPass::CreateFoldedConstNode(EsGraphBuilder& builder, const TensorDesc& constDesc,
                                                             const Tensor& constTensor, const std::string& nodeName,
                                                             EsTensorHolder& constOutput)
{
    auto* innerGraph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(innerGraph == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."), return false);

    ge::GNode constNode = ge::es::CompliantNodeBuilder(innerGraph)
                              .OpType("Const")
                              .Name(nodeName.c_str())
                              .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .Build();
    OP_CHECK_IF(constNode.UpdateOutputDesc(OUTPUT_INDEX, constDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update folded Const output desc failed."), return false);
    ge::Tensor mutableTensor = constTensor;
    OP_CHECK_IF(constNode.SetAttr("value", mutableTensor) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Set folded Const value attr failed."), return false);

    auto* constOutHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(constNode, OUTPUT_INDEX);
    OP_CHECK_IF(constOutHolder == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get folded Const output tensor holder failed."), return false);
    constOutput = EsTensorHolder(constOutHolder);
    return true;
}

bool Conv2DTransposeFixpipeFusionPass::BuildSetM1DequantNode(EsGraphBuilder& builder, EsTensorHolder& iScale,
                                                             const GNode& setM1Node, const std::string& setM1Name,
                                                             float requantOffsetValue, const TensorDesc& pathOutputDesc,
                                                             EsTensorHolder& scaleOutput)
{
    auto* innerGraph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(innerGraph == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."), return false);

    TensorDesc setM1InDesc;
    TensorDesc setM1OutDesc;
    OP_CHECK_IF(setM1Node.GetInputDesc(SET_M1_INPUT_INDEX, setM1InDesc) != GRAPH_SUCCESS ||
                    setM1Node.GetOutputDesc(OUTPUT_INDEX, setM1OutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Get SetM1Dequant tensor desc failed."), return false);

    ge::GNode setM1NewNode = ge::es::CompliantNodeBuilder(innerGraph)
                                 .OpType(SET_M1_DEQUANT_OP.GetString())
                                 .Name(setM1Name.c_str())
                                 .IrDefInputs({{"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                 .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                 .Build();

    // copy host op attributes from the original SetM1Dequant node
    bool isSingleOp = true;
    if (setM1Node.GetAttr(kAttrSingleOp, isSingleOp) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get _is_single_op attr failed, use the default value true.");
    }
    setM1NewNode.SetAttr(kAttrSingleOp, isSingleOp);
    int64_t m1OutDtype = 0;
    if (setM1Node.GetAttr(kAttrOutDtype, m1OutDtype) != GRAPH_SUCCESS) {
        OP_LOGD(GetNodeType().GetString(), "Get dequantouttype attr failed, use the default value 0.");
    }
    if (pathOutputDesc.GetDataType() == ge::DT_INT8) {
        m1OutDtype = static_cast<int64_t>(ge::DT_INT8);
    } else if (pathOutputDesc.GetDataType() == ge::DT_FLOAT16) {
        // Older PostCube graphs may carry DT_FLOAT on the source SetM1Dequant.
        // The fused ExtendConvTranspose output and its M1 scale both use FP16.
        m1OutDtype = static_cast<int64_t>(ge::DT_FLOAT16);
    }
    setM1NewNode.SetAttr(kAttrOutDtype, m1OutDtype);
    // the host op selects the M1 packing path by the presence of the "offset" attr and
    // reads it as a float (converted to an int internally):
    // - requant scenario (int8 output): it packs the value as a 9-bit two's-complement
    //   requant zero point into the M1 high word (M1 bits[45:37]), which the device
    //   kernel requires for the int8 output, so the encoded zero point (resolved by
    //   ResolveRequantOffset) must be set as the float attr value; an int attr is
    //   invisible to the host op float read and leaves the zero point bits of the M1
    //   high word zero;
    // - float output scenario: the attr must NOT be set, the with-offset path returns
    //   a zero M1 for float output dtypes
    if (m1OutDtype == static_cast<int64_t>(ge::DT_INT8)) {
        float m1Offset = requantOffsetValue;
        setM1NewNode.SetAttr(kAttrOffset, m1Offset);
        OP_LOGD(GetNodeType().GetString(), "SetM1Dequant dequantouttype is %ld, offset is %f for the rebuilt node.",
                static_cast<long>(m1OutDtype), m1Offset);
    } else {
        OP_LOGD(GetNodeType().GetString(),
                "SetM1Dequant dequantouttype is %ld, offset attr is not set for the rebuilt node.",
                static_cast<long>(m1OutDtype));
    }

    OP_CHECK_IF(setM1NewNode.UpdateInputDesc(SET_M1_INPUT_INDEX, setM1InDesc) != GRAPH_SUCCESS ||
                    setM1NewNode.UpdateOutputDesc(OUTPUT_INDEX, setM1OutDesc) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Update SetM1Dequant tensor desc failed."), return false);

    auto* scaleInputNode = iScale.GetProducer();
    OP_CHECK_IF(scaleInputNode == nullptr, OP_LOGE(GetNodeType().GetString(), "Get scale input node failed."),
                return false);
    OP_CHECK_IF(
        innerGraph->AddDataEdge(*scaleInputNode, OUTPUT_INDEX, setM1NewNode, SET_M1_INPUT_INDEX) != GRAPH_SUCCESS,
        OP_LOGE(GetNodeType().GetString(), "Add edge from scale input to SetM1Dequant failed."), return false);

    auto* setM1OutHolder = builder.GetCGraphBuilder()->GetTensorHolderFromNode(setM1NewNode, OUTPUT_INDEX);
    OP_CHECK_IF(setM1OutHolder == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get SetM1Dequant output tensor holder failed."), return false);
    scaleOutput = EsTensorHolder(setM1OutHolder);
    return true;
}

std::unique_ptr<SubgraphBoundary> Conv2DTransposeFixpipeFusionPass::ConstructBoundary(const GNode& convTransposeNode)
{
    auto boundary = std::make_unique<SubgraphBoundary>();
    // Always keep all 3 required Conv2DTranspose inputs (input_size, x, filter) on the
    // SubgraphBoundary. Keeping filter as a boundary edge prevents SubgraphRewriter::Replace
    // from pulling an upstream shared Const (or wrapper chain) into the replaced subgraph;
    // when usePolyphaseWeightFold is true, the unused boundary input in Replacement detaches
    // the old filter edge cleanly (shared Const stays intact; unreferenced Const is DCE'd).
    for (int64_t index = 0; index < static_cast<int64_t>(CONV2D_TRANSPOSE_INPUT_NUM); ++index) {
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPassAlias::AddSubgraphInput(boundary, convTransposeNode, index, index),
                                return nullptr);
    }

    // add optional bias input
    if (hasBias) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphInput(boundary, convTransposeNode, BIAS_INDEX, BIAS_INDEX),
            return nullptr);
    }

    // add scale input, which comes from PostCube quant_scale_0
    if (hasScale) {
        // quant_scale_0 is produced by a SetM1Dequant host node which has no registered op_proto,
        // it gets pruned during subgraph replace and the scale would become zero, so the scale
        // boundary must be bound to the source of SetM1Dequant input(0), i.e. the dequant param
        // const; SetM1Dequant itself is rebuilt inside the replacement graph
        auto setM1Node = GetScaleSetM1Node(*postCubeNode);
        if (setM1Node != nullptr) {
            FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPassAlias::AddSubgraphInput(
                                        boundary, *setM1Node, SET_M1_INPUT_INDEX, GetScaleGraphInputIndex()),
                                    return nullptr);
        } else {
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPassAlias::AddSubgraphInput(
                    boundary, *postCubeNode, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, GetScaleGraphInputIndex()),
                return nullptr);
        }
    }

    // add the scale1 input of the dual output, which comes from the back FixPipe branch
    // quant_scale_0 (migrated from the updated fixpipe pass)
    if (outputCase != Conv2DTransposeFixpipeFusion::OutputCase::SINGLE && hasScale1) {
        auto setM1Node1 = GetScaleSetM1Node(*allPostCubeNodes.back());
        if (setM1Node1 != nullptr) {
            FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPassAlias::AddSubgraphInput(
                                        boundary, *setM1Node1, SET_M1_INPUT_INDEX, GetScale1GraphInputIndex()),
                                    return nullptr);
        } else {
            FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPassAlias::AddSubgraphInput(boundary, *allPostCubeNodes.back(),
                                                                                POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                                                                GetScale1GraphInputIndex()),
                                    return nullptr);
        }
    }

    // add graph output: the removed Transpose output when the transpose fusion happens,
    // postcube output when postcube fusion success, otherwise conv2dtranspose output
    if (hasFusedTranspose) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphOutput(boundary, *transposeNode, OUTPUT_INDEX, OUTPUT_INDEX),
            return nullptr);
    } else if (hasPostCube && outputCase != Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphOutput(boundary, *postCubeNode, OUTPUT_INDEX, OUTPUT_INDEX),
            return nullptr);
    } else {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphOutput(boundary, convTransposeNode, OUTPUT_INDEX, OUTPUT_INDEX),
            return nullptr);
    }

    // add the y1 graph output of the dual output: the back FixPipe branch output, the mixed
    // FIXPIPE_CONV2DT case takes the conv2dtranspose original output for the passthrough path
    // (migrated from the updated fixpipe pass); the boundary output index is continuous from
    // 0, the y1 path takes index 1 regardless of the node input slot of scale1
    if (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::DUAL_FIXPIPE ||
        outputCase == Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphOutput(boundary, *allPostCubeNodes.back(), OUTPUT_INDEX, 1),
            return nullptr);
    } else if (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::FIXPIPE_CONV2DT) {
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPassAlias::AddSubgraphOutput(boundary, convTransposeNode, OUTPUT_INDEX, 1), return nullptr);
    }

    return boundary;
}

GraphUniqPtr Conv2DTransposeFixpipeFusionPass::Replacement(const GNode& convTransposeNode)
{
    OP_LOGD(GetNodeType().GetString(), "Replacement start");

    std::string nodeNamePrefix;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::GetNodeName(convTransposeNode, nodeNamePrefix),
                OP_LOGE(GetNodeType().GetString(), "Get node name failed."), return nullptr);

    auto builder = EsGraphBuilder("replacement");
    auto iInputSize = builder.CreateInput(INPUT_SIZE_INDEX);
    auto iX = builder.CreateInput(X_INDEX);
    // Keep boundary input 2 even when filter is folded into an internal Const so GE's
    // SubgraphRewriter detaches the original filter edge cleanly without touching shared Consts.
    auto iFilter = builder.CreateInput(FILTER_INDEX);

    // input side: unsqueeze x and filter to expand 2D input to 3D
    UnsqueezeNodeInfo unsqueezeXInfo;
    OP_CHECK_IF(!ConvBackpropFusionUtilsPass::CreateUnsqueezeNode(
                    builder, iX, input1Desc, nodeNamePrefix + "_Unsqueeze_0", unsqueezeXInfo, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Create unsqueeze x node failed"), return nullptr);

    // input side: filter is either a freshly folded Polyphase-Native Fractal Const (Chip 52
    // single-output fuse), a legacy fractal filter, or an unsqueezed 3D filter.
    UnsqueezeNodeInfo unsqueezeFilterInfo;
    TensorDesc filterInputDesc;
    EsTensorHolder filterInput;
    if (usePolyphaseWeightFold) {
        OP_CHECK_IF(!CreateFoldedConstNode(builder, polyWeightDesc, polyWeightTensor,
                                           nodeNamePrefix + "_PolyphaseWeightConst", filterInput),
                    OP_LOGE(GetNodeType().GetString(), "Create folded polyphase weight Const node failed"),
                    return nullptr);
        filterInputDesc = polyWeightDesc;
    } else {
        bool isFractalFilter = input2Desc.GetFormat() == ge::FORMAT_FRACTAL_Z ||
                               input2Desc.GetFormat() == ge::FORMAT_FRACTAL_Z_G;
        if (isFractalFilter) {
            filterInputDesc = input2Desc;
            filterInputDesc.SetOriginFormat(ge::FORMAT_NCHW);
        } else {
            OP_CHECK_IF(
                !ConvBackpropFusionUtilsPass::CreateUnsqueezeNode(
                    builder, iFilter, input2Desc, nodeNamePrefix + "_Unsqueeze_1", unsqueezeFilterInfo, GetNodeType()),
                OP_LOGE(GetNodeType().GetString(), "Create unsqueeze filter node failed"), return nullptr);
            filterInputDesc = unsqueezeFilterInfo.outDesc;
        }
        filterInput = isFractalFilter ? iFilter :
                                        EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(
                                            unsqueezeFilterInfo.node, OUTPUT_INDEX));
    }

    // optional inputs: bias and scale, the index must be consistent with ConstructBoundary
    auto iBias = hasBias ? builder.CreateInput(BIAS_INDEX) : nullptr;
    auto iScale = hasScale ? builder.CreateInput(GetScaleGraphInputIndex()) : nullptr;
    bool isDualOutput = outputCase != Conv2DTransposeFixpipeFusion::OutputCase::SINGLE;
    auto iScale1 = (isDualOutput && hasScale1) ? builder.CreateInput(GetScale1GraphInputIndex()) : nullptr;

    // rebuild SetM1Dequant inside replacement graph: the original one (source of postcube
    // quant_scale_0) has no registered op_proto and is pruned during subgraph replace, so the
    // M1 scale must be regenerated here from the dequant param const; the second scale path of
    // the dual output is rebuilt the same way from the back FixPipe branch
    EsTensorHolder scaleOutput;
    auto setM1Node = hasScale ? GetScaleSetM1Node(*postCubeNode) : nullptr;
    if (setM1Node != nullptr) {
        OP_CHECK_IF(!BuildSetM1DequantNode(builder, iScale, *setM1Node, nodeNamePrefix + "_SetM1Dequant", requantOffset,
                                           outputDesc, scaleOutput),
                    OP_LOGE(GetNodeType().GetString(), "Build SetM1Dequant node failed."), return nullptr);
    }
    EsTensorHolder scaleOutput1;
    auto setM1Node1 = (isDualOutput && hasScale1) ? GetScaleSetM1Node(*allPostCubeNodes.back()) : nullptr;
    if (setM1Node1 != nullptr) {
        OP_CHECK_IF(!BuildSetM1DequantNode(builder, iScale1, *setM1Node1, nodeNamePrefix + "_SetM1Dequant1",
                                           requantOffset1, outputDesc1, scaleOutput1),
                    OP_LOGE(GetNodeType().GetString(), "Build SetM1Dequant node for scale1 failed."), return nullptr);
    }

    auto unsqueezeXOutput = EsTensorHolder(
        builder.GetCGraphBuilder()->GetTensorHolderFromNode(unsqueezeXInfo.node, OUTPUT_INDEX));
    // A16W8 weight trans (fp16 x + int8 filter + groups == 1): the int8 weight is rearranged by
    // the RearrangeA16W8WeightFzOp host node before entering ExtendConvTranspose, the host op has
    // no registered op_proto so it is rebuilt inside the replacement graph; the int8 x scenario
    // and the multi-group A16W8 scenario keep the filter input directly
    EsTensorHolder rearrangeWeightOutput;
    if (hasRearrangeWeight) {
        OP_CHECK_IF(
            !CreateRearrangeWeightNode(builder, filterInput, filterInputDesc, nodeNamePrefix, rearrangeWeightOutput),
            OP_LOGE(GetNodeType().GetString(), "Create rearrange weight node failed."), return nullptr);
    }
    auto filterArg = hasRearrangeWeight ? rearrangeWeightOutput : filterInput;

    // The removed Transpose supplies the final 4D shape and NHWC format. Its original dtype
    // belongs to the graph boundary; the ExtendConvTranspose kernel must use the normalized
    // dtype from outputDesc (FP16 for an FP32 Conv2DTranspose output).
    TensorDesc output2DTensor = hasFusedTranspose ? transposeOutputDesc : outputDesc;
    TensorDesc extendOutput2DTensor = output2DTensor;
    if (hasFusedTranspose) {
        extendOutput2DTensor.SetDataType(outputDesc.GetDataType());
    }
    TensorDesc output3DTensor;
    ConvBackpropFusionUtilsPass::ExpandOutputDesc(extendOutput2DTensor, output3DTensor);
    TensorDesc output3DTensor1;
    if (isDualOutput) {
        ConvBackpropFusionUtilsPass::ExpandOutputDesc(outputDesc1, output3DTensor1);
    }

    // create ExtendConvTranspose (the dual output cases create ExtendConvTransposeV2 which
    // additionally contains the scale1 input and the y1 output, migrated from the updated
    // fixpipe pass). The node is built by CompliantNodeBuilder (same as the SetM1Dequant and
    // rearrange weight nodes above) instead of the generated es api: the generated
    // es::ExtendConvTranspose declaration only exists in es sdk versions that already contain
    // this op, the compliant builder only needs the op type string and keeps the pass
    // compilable on older environments
    auto* innerGraph = builder.GetCGraphBuilder()->GetGraph();
    OP_CHECK_IF(innerGraph == nullptr,
                OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."), return nullptr);

    std::string extendConvTransposeName = nodeNamePrefix + "_to_ExtendConvTranspose";
    std::vector<ge::es::CompliantNodeBuilder::IrInputDef> extendInputDefs = {
        {"input_size", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"filter", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
        {isDualOutput ? "scale0" : "scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""}};
    if (isDualOutput) {
        extendInputDefs.push_back({"scale1", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""});
    }
    std::vector<ge::es::CompliantNodeBuilder::IrOutputDef> extendOutputDefs = {
        {isDualOutput ? "y0" : "y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    if (isDualOutput) {
        extendOutputDefs.push_back({"y1", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""});
    }
    ge::GNode extendConvTransposeNode = ge::es::CompliantNodeBuilder(innerGraph)
                                            .OpType(isDualOutput ? "ExtendConvTransposeV2" : "ExtendConvTranspose")
                                            .Name(extendConvTransposeName.c_str())
                                            .IrDefInputs(extendInputDefs)
                                            .IrDefOutputs(extendOutputDefs)
                                            .Build();

    // connect the producers: input_size, unsqueezed x, filter (unsqueezed or rearranged)
    auto* inputSizeProducer = iInputSize.GetProducer();
    OP_CHECK_IF(inputSizeProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get input_size producer failed."),
                return nullptr);
    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *inputSizeProducer, iInputSize.GetProducerOutIndex(),
                                                 extendConvTransposeNode, INPUT_SIZE_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge for input_size failed."), return nullptr);

    auto* xProducer = unsqueezeXOutput.GetProducer();
    OP_CHECK_IF(xProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get x producer failed."), return nullptr);
    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *xProducer, unsqueezeXOutput.GetProducerOutIndex(),
                                                 extendConvTransposeNode, X_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge for x failed."), return nullptr);

    auto* filterProducer = filterArg.GetProducer();
    OP_CHECK_IF(filterProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get filter producer failed."),
                return nullptr);
    OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *filterProducer, filterArg.GetProducerOutIndex(),
                                                 extendConvTransposeNode, FILTER_INDEX) != GRAPH_SUCCESS,
                OP_LOGE(GetNodeType().GetString(), "Add edge for filter failed."), return nullptr);

    // optional bias and scale producers:
    // - when usePrefoldedPhaseBias is true, materialize a fresh internal Const [g][p][cin_g]
    //   and wire it to BIAS_INDEX even if original hasBias == false (if hasBias == true, the
    //   unused boundary input iBias cleanly detaches the old edge without mutating shared Consts);
    // - scale comes from the rebuilt SetM1Dequant or the boundary input.
    if (usePrefoldedPhaseBias) {
        EsTensorHolder foldedBiasOutput;
        OP_CHECK_IF(!CreateFoldedConstNode(builder, polyBiasDesc, polyBiasTensor,
                                           nodeNamePrefix + "_PolyphaseBiasConst", foldedBiasOutput),
                    OP_LOGE(GetNodeType().GetString(), "Create folded polyphase bias Const node failed."),
                    return nullptr);
        auto* biasProducer = foldedBiasOutput.GetProducer();
        OP_CHECK_IF(biasProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get folded bias producer failed."),
                    return nullptr);
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *biasProducer,
                                                     foldedBiasOutput.GetProducerOutIndex(), extendConvTransposeNode,
                                                     BIAS_INDEX) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Add edge for folded bias failed."), return nullptr);
    } else if (hasBias) {
        auto* biasProducer = iBias.GetProducer();
        OP_CHECK_IF(biasProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get bias producer failed."),
                    return nullptr);
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *biasProducer, iBias.GetProducerOutIndex(),
                                                     extendConvTransposeNode, BIAS_INDEX) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Add edge for bias failed."), return nullptr);
    }
    if (hasScale) {
        auto scaleArg = setM1Node != nullptr ? scaleOutput : iScale;
        auto* scaleProducer = scaleArg.GetProducer();
        OP_CHECK_IF(scaleProducer == nullptr, OP_LOGE(GetNodeType().GetString(), "Get scale producer failed."),
                    return nullptr);
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *scaleProducer, scaleArg.GetProducerOutIndex(),
                                                     extendConvTransposeNode, SCALE_INDEX) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Add edge for scale failed."), return nullptr);
    }
    // the second scale of the dual output comes from the rebuilt SetM1Dequant1 or the boundary
    // input, its graph input index keeps continuous with the scale index when bias is absent
    // (the node input slot is always SCALE1_INDEX no matter whether bias is present)
    if (isDualOutput && hasScale1) {
        auto scaleArg1 = setM1Node1 != nullptr ? scaleOutput1 : iScale1;
        auto* scaleProducer1 = scaleArg1.GetProducer();
        OP_CHECK_IF(scaleProducer1 == nullptr, OP_LOGE(GetNodeType().GetString(), "Get scale1 producer failed."),
                    return nullptr);
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*innerGraph, *scaleProducer1, scaleArg1.GetProducerOutIndex(),
                                                     extendConvTransposeNode, SCALE1_INDEX) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Add edge for scale1 failed."), return nullptr);
    }

    // the same attr set as the generated es api: the 3D attrs expanded by GetNodeAttrs + fusion attrs
    AscendString dataFormat = convBpAttr.dataFormat.c_str();
    int64_t yQuantMode = DEFAULT_Y_QUANT_MODE;
    // the fixed shift value is propagated from the conv2dtranspose node, or derived from the
    // original filter dtype when it is absent/zero (migrated from the original fixpipe pass)
    int64_t fixedShiftVal = 0;
    if (convTransposeNode.GetAttr("fixed_shift_value", fixedShiftVal) != GRAPH_SUCCESS || fixedShiftVal == 0) {
        TensorDesc originFilterDesc;
        OP_CHECK_IF(convTransposeNode.GetInputDesc(FILTER_INDEX, originFilterDesc) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Get original filter desc failed."), return nullptr);
        DataType originFilterDtype = originFilterDesc.GetDataType();
        fixedShiftVal = (originFilterDtype == ge::DT_FLOAT16 || originFilterDtype == ge::DT_FLOAT) ?
                            FIXED_SHIFT_VALUE_FP16 :
                            FIXED_SHIFT_VALUE_INT8;
    }
    // the fp32 bias keeps its dtype on the bias input of ExtendConvTranspose (migrated from the
    // original fixpipe pass); prefolded phase bias is always DT_INT32
    int64_t keepBiasDtype = (!usePrefoldedPhaseBias && hasBias && biasDesc.GetDataType() == ge::DT_FLOAT) ? 1 : 0;
    // the dual output flag of ExtendConvTransposeV2 (migrated from the updated fixpipe pass)
    bool dualOutputAttr = true;
    int64_t polyWeightLayoutAttr = CONVT52_WEIGHT_LAYOUT_POLYPHASE;
    int64_t prefoldedBiasAttr = CONVT52_PREFOLDED_PHASE_BIAS_ENABLED;
    OP_CHECK_IF(extendConvTransposeNode.SetAttr("strides", convBpAttr.strides) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("pads", convBpAttr.pads) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("dilations", convBpAttr.dilations) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("groups", convBpAttr.groups) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("data_format", dataFormat) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("output_padding", outputPadding) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("offset_x", offsetX) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("fusion_mode", fusionMode) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("y_quant_mode", yQuantMode) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("fixed_shift_value", fixedShiftVal) != GRAPH_SUCCESS ||
                    extendConvTransposeNode.SetAttr("_keep_dtype", keepBiasDtype) != GRAPH_SUCCESS ||
                    (usePolyphaseWeightFold &&
                     extendConvTransposeNode.SetAttr(CONVT52_WEIGHT_LAYOUT_ATTR, polyWeightLayoutAttr) !=
                         GRAPH_SUCCESS) ||
                    (usePrefoldedPhaseBias &&
                     extendConvTransposeNode.SetAttr(CONVT52_PREFOLDED_PHASE_BIAS_ATTR, prefoldedBiasAttr) !=
                         GRAPH_SUCCESS) ||
                    (isDualOutput && extendConvTransposeNode.SetAttr("dual_output", dualOutputAttr) != GRAPH_SUCCESS),
                OP_LOGE(GetNodeType().GetString(), "Set attrs for ExtendConvTranspose failed."), return nullptr);

    OP_CHECK_IF(!UpdateExtendConvTransposeDesc(extendConvTransposeNode, unsqueezeXInfo.outDesc, filterInputDesc,
                                               output3DTensor, output3DTensor1),
                OP_LOGE(GetNodeType().GetString(), "Update ExtendConvTranspose desc failed."), return nullptr);

    // Squeeze only changes rank. When the removed Transpose exposed FP32 but the Extend
    // kernel produces FP16, preserve the output contract with an explicit Cast afterwards.
    TensorDesc squeeze2DTensor = output2DTensor;
    if (hasFusedTranspose) {
        squeeze2DTensor.SetDataType(outputDesc.GetDataType());
    }
    GNode squeezeNode;
    OP_CHECK_IF(
        !ConvBackpropFusionUtilsPass::BuildSqueezeNode(builder, extendConvTransposeNode, output3DTensor,
                                                       squeeze2DTensor, nodeNamePrefix, squeezeNode, GetNodeType()),
        OP_LOGE(GetNodeType().GetString(), "Build Squeeze node failed"), return nullptr);

    auto squeezeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(squeezeNode, OUTPUT_INDEX));
    EsTensorHolder y0Output = squeezeOutput;
    if (squeeze2DTensor.GetDataType() != output2DTensor.GetDataType()) {
        auto* castGraph = builder.GetCGraphBuilder()->GetGraph();
        OP_CHECK_IF(castGraph == nullptr, OP_LOGE(GetNodeType().GetString(), "Get graph for Cast failed."),
                    return nullptr);
        GNode castNode = ge::es::CompliantNodeBuilder(castGraph)
                             .OpType("Cast")
                             .Name((nodeNamePrefix + "_Cast_0").c_str())
                             .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();
        int64_t castDstType = static_cast<int64_t>(output2DTensor.GetDataType());
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*castGraph, squeezeNode, OUTPUT_INDEX, castNode, OUTPUT_INDEX) !=
                            GRAPH_SUCCESS ||
                        castNode.UpdateInputDesc(OUTPUT_INDEX, squeeze2DTensor) != GRAPH_SUCCESS ||
                        castNode.UpdateOutputDesc(OUTPUT_INDEX, output2DTensor) != GRAPH_SUCCESS ||
                        castNode.SetAttr("dst_type", castDstType) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Build output Cast failed."), return nullptr);
        y0Output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(castNode, OUTPUT_INDEX));
    }
    std::vector<EsTensorHolder> outputs = {y0Output};

    // the y1 path of the dual output squeezes the 3D output back to its own 2D desc, the node
    // is built manually because the util builder hardcodes the _Squeeze_0 name suffix
    // (migrated from the updated fixpipe pass)
    if (isDualOutput) {
        auto* squeezeGraph = builder.GetCGraphBuilder()->GetGraph();
        OP_CHECK_IF(squeezeGraph == nullptr,
                    OP_LOGE(GetNodeType().GetString(), "Get inner graph of replacement builder failed."),
                    return nullptr);
        int32_t squeeze1Axis = ConvBackpropFusionUtilsPass::GetExpandAxis(outputDesc1.GetFormat());
        GNode squeezeNode1 = ge::es::CompliantNodeBuilder(squeezeGraph)
                                 .OpType("Squeeze")
                                 .Name((nodeNamePrefix + "_Squeeze_1").c_str())
                                 .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                 .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                 .Build();
        OP_CHECK_IF(ge::es::AddEdgeAndUpdatePeerDesc(*squeezeGraph, extendConvTransposeNode, 1, squeezeNode1,
                                                     OUTPUT_INDEX) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Add edge for Squeeze1 failed."), return nullptr);
        OP_CHECK_IF(squeezeNode1.UpdateInputDesc(OUTPUT_INDEX, output3DTensor1) != GRAPH_SUCCESS ||
                        squeezeNode1.UpdateOutputDesc(OUTPUT_INDEX, outputDesc1) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Update Squeeze1 tensor desc failed."), return nullptr);
        std::vector<int64_t> squeeze1Axes = {squeeze1Axis};
        OP_CHECK_IF(squeezeNode1.SetAttr("axis", squeeze1Axes) != GRAPH_SUCCESS,
                    OP_LOGE(GetNodeType().GetString(), "Set axis for Squeeze1 failed."), return nullptr);
        outputs.push_back(
            EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(squeezeNode1, OUTPUT_INDEX)));
    }

    OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose trans to ExtendConvTranspose fusion success!");
    return builder.BuildAndReset(outputs);
}

Status Conv2DTransposeFixpipeFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OP_LOGD(GetNodeType().GetString(), "Begin to do Conv2DTransposeFixpipeFusionPass.");

    std::vector<GNode> matchedNodes;
    OP_CHECK_IF(!ConvFusionUtilsPassAlias::GetMatchedNodes(graph, matchedNodes, {CONV2D_TRANSPOSE}),
                OP_LOGE(GetNodeType().GetString(), "Get matched nodes failed."), return FAILED);
    if (matchedNodes.empty()) {
        OP_LOGD(GetNodeType().GetString(), "No matched node, exit.");
        return GRAPH_NOT_CHANGED;
    }

    int32_t effectTimes = 0;
    for (auto& node : matchedNodes) {
        InitMember();

        if (!MeetRequirements(node)) {
            OP_LOGD(GetNodeType().GetString(), "MeetRequirements check failed, skip.");
            continue;
        }

        OP_CHECK_IF(!GetNodeDesc(node), OP_LOGE(GetNodeType().GetString(), "GetNodeDesc failed."), return FAILED);
        OP_CHECK_IF(!GetNodeAttrs(node), OP_LOGE(GetNodeType().GetString(), "GetNodeAttrs failed."), return FAILED);

        // On cube_vector_combine == "fuse", single-output Conv2DTranspose folds its static Const
        // filter offline into Polyphase-Native Fractal BEFORE PostCubeFusionImpl mutates the graph
        // (fail-closed if non-Const filter or invalid attrs, leaving zero dangling FixPipe nodes).
        // Non-fuse SoCs (950/split) and dual-output ExtendConvTransposeV2 keep legacy behavior.
        const auto convOutNodesPre = node.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
        if (IsCubeVectorFusePlatform() && convOutNodesPre.size() <= 1U) {
            if (!PreparePolyphaseWeightFold(node)) {
                OP_LOGW(GetNodeType().GetString(),
                        "Offline Polyphase-Native Fractal weight fold not eligible on fuse SoC, skip this node.");
                continue;
            }
            usePolyphaseWeightFold = true;
        }

        // mark the multiple output ability on the conv2dtranspose node before the postcube
        // fusion so that PostCubeUtils creates one FixPipe branch per output path: without the
        // ability attr PostCubeUtils silently prunes the multi-consumer branches at the DFS
        // stage, the pre-creation skip checks in CheckPostCubePassesPrepared never see the
        // postcube/other consumers and the plain conversion below would change the conv output
        // dtype (int32 -> int8) while the unfolded consumers still expect the original dtype
        PostCubeComm::SetPostCubeAbilityAttr(std::make_shared<GNode>(node), PostCubeAbilityType::SupportMultipleOutput);

        // A16W8 weight trans scenario flag, the RearrangeA16W8WeightFzOp host node is rebuilt in
        // Replacement when the flag is set (bypassed when already folded into Polyphase-Native Fractal)
        hasRearrangeWeight = usePolyphaseWeightFold ? false : NeedRearrangeWeightNode();

        // postcube fusion for the post nodes of conv2dtranspose, the graph may have been changed by
        // PostCubeUtils, so the conversion must be skipped when postcube fusion is not supported
        auto postCubeResult = PostCubeFusionImpl(graph, node, passContext);
        if (postCubeResult == PostCubeFusionResult::kSkipNode) {
            OP_LOGW(GetNodeType().GetString(), "PostCube fusion not supported, skip this node.");
            continue;
        }
        if (outputCase != Conv2DTransposeFixpipeFusion::OutputCase::SINGLE) {
            usePolyphaseWeightFold = false;
            usePrefoldedPhaseBias = false;
            hasRearrangeWeight = NeedRearrangeWeightNode();
        }

        hasPostCube = postCubeResult == PostCubeFusionResult::kFused;
        if (hasPostCube) {
            hasScale = outputCase != Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE && HasScaleNode();
            // fusion_mode bits (migrated from the updated fixpipe pass): bit0 = relu of the
            // y0 path, bit1 = relu of the y1 path, the passthrough path never carries a relu
            bool relu0 = outputCase != Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE &&
                         IsReluEnable(allPostCubeFusionOps.front());
            bool relu1 = (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::DUAL_FIXPIPE ||
                          outputCase == Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE) &&
                         allPostCubeNodes.size() > 1 && IsReluEnable(allPostCubeFusionOps.back());
            fusionMode = (relu1 ? RELU1_FUSION_MODE : DEFAULT_FUSION_MODE) |
                         (relu0 ? RELU_FUSION_MODE : DEFAULT_FUSION_MODE);
            // the y0 output desc comes from the front FixPipe branch, the CONV2DT_FIXPIPE case
            // takes the conv2dtranspose original output instead (the passthrough path first)
            if (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE) {
                outputDesc = convTransposeOutputDesc;
            } else {
                OP_CHECK_IF(postCubeNode->GetOutputDesc(OUTPUT_INDEX, outputDesc) != GRAPH_SUCCESS,
                            OP_LOGE(GetNodeType().GetString(), "Get PostCube output desc failed."), return FAILED);
            }
            OP_LOGD(GetNodeType().GetString(), "Get postcube node success!");
        } else {
            OP_LOGD(GetNodeType().GetString(), "Get no postcube node, skip postcube fusion.");
        }

        // resolve the y1 output desc of the dual output cases: the back FixPipe branch or the
        // conv2dtranspose original output of the mixed case (migrated from the updated fixpipe
        // pass)
        outputDesc1 = TensorDesc();
        if (outputCase != Conv2DTransposeFixpipeFusion::OutputCase::SINGLE) {
            if (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::FIXPIPE_CONV2DT) {
                outputDesc1 = convTransposeOutputDesc;
            } else {
                OP_CHECK_IF(allPostCubeNodes.back()->GetOutputDesc(OUTPUT_INDEX, outputDesc1) != GRAPH_SUCCESS,
                            OP_LOGE(GetNodeType().GetString(), "Get PostCube output desc failed."), return FAILED);
            }
        }

        // fp32/int32 output is converted to the fp16/int8 path of ExtendConvTranspose (migrated
        // from the original fixpipe pass)
        if (outputDesc.GetDataType() == ge::DT_FLOAT) {
            outputDesc.SetDataType(ge::DT_FLOAT16);
        } else if (outputDesc.GetDataType() == ge::DT_INT32) {
            outputDesc.SetDataType(ge::DT_INT8);
        }
        if (outputDesc1.GetDataType() == ge::DT_FLOAT) {
            outputDesc1.SetDataType(ge::DT_FLOAT16);
        } else if (outputDesc1.GetDataType() == ge::DT_INT32) {
            outputDesc1.SetDataType(ge::DT_INT8);
        }

        // detect the removable Transpose successor of the output path (migrated from the
        // original fixpipe pass): the Transpose is absorbed by the subgraph replace, the
        // ExtendConvTranspose output becomes NDHWC and the Squeeze output takes its 4D desc
        // (only the y0 path is checked, aligned with the original fixpipe pass)
        const GNode& y0OutputNode = hasPostCube ?
                                        (outputCase == Conv2DTransposeFixpipeFusion::OutputCase::CONV2DT_FIXPIPE ?
                                             node :
                                             *postCubeNode) :
                                        node;
        CheckOutputTranspose(y0OutputNode);

        // resolve the requant offset for the rebuilt SetM1Dequant before the replacement changes
        // the graph, it falls back to the symmetric int8 requant zero point when neither the
        // SetM1Dequant node nor the fused postcube node carries an offset attr
        ResolveRequantOffset();

        auto boundary = ConstructBoundary(node);
        OP_CHECK_IF(boundary == nullptr, OP_LOGE(GetNodeType().GetString(), "Construct boundary failed."),
                    return FAILED);

        auto replacement = Replacement(node);
        OP_CHECK_IF(replacement == nullptr, OP_LOGE(GetNodeType().GetString(), "Construct replacement failed."),
                    return FAILED);

        // equals ReplaceSubgraphWithFallback of conv_fusion_base_pass.cpp: probe the ctx-aware
        // overload with a function pointer cast so the plugin survives a runtime without it
        bool replaced = false;
#if GE_COMPILER_VERSION_NUM >= 90100000U
        using ReplaceWithCtxFn = Status (*)(const SubgraphBoundary&, const Graph&, CustomPassContext&);
        auto replaceWithCtx = static_cast<ReplaceWithCtxFn>(&ge::fusion::SubgraphRewriter::Replace);
        if (replaceWithCtx != nullptr) {
            OP_CHECK_IF(replaceWithCtx(*boundary, *replacement, passContext) != SUCCESS,
                        OP_LOGE(GetNodeType().GetString(), "Replace for conv2dtranspose failed."), return FAILED);
            replaced = true;
        }
#endif
        if (!replaced) {
            OP_CHECK_IF(SubgraphRewriter::Replace(*boundary, *replacement) != SUCCESS,
                        OP_LOGE(GetNodeType().GetString(), "Replace for conv2dtranspose failed."), return FAILED);
        }

        effectTimes++;
        OP_LOGD(GetNodeType().GetString(), "Conv2DTranspose to ExtendConvTranspose fusion success.");
    }

    OP_LOGD(GetNodeType().GetString(), "Conv2DTransposeFixpipeFusionPass completed.");
    return effectTimes != 0 ? SUCCESS : GRAPH_NOT_CHANGED;
}

REG_DECOMPOSE_PASS(Conv2DTransposeFixpipeFusionPass, {CONV2D_TRANSPOSE}).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops
