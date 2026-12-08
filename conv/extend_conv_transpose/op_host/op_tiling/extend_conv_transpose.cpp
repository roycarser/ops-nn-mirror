/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file extend_conv_transpose.cpp
 * \brief Standalone Chip 52 (dav-510r2) host tiling for ExtendConvTranspose.
 *
 * Implements the 4-engine zero-workspace tiling planner (Engines A/B/C/D):
 *   - Engine A: 1x1 s=1 zero-pad direct GEMM (L0C -> GM)
 *   - Engine B: s=1 general k/d/p/g direct Conv (row-split or flat-M split, L0C -> GM)
 *   - Engine C: sub-pixel GEMM (1 tap/phase, zero-pad, optional batch-stack & N-fusion)
 *   - Engine D: generalized polyphase Conv (arbitrary k/s/d/p/g, empty-phase skip,
 *               bounding-box N-fusion, adaptive direct-3D vs VfPackH, per-phase W streaming)
 */
#include "extend_conv_transpose.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

#include <graph/utils/type_utils.h>
#include <log/log.h>
#include <register/op_impl_registry.h>
#include "error_util.h"
#include "platform/platform_info.h"

namespace {

using ExtendConvTransposeCompileInfo = Ops::NN::Conv::Conv3DBackpropV2CompileInfo;

constexpr size_t kFilterInputIdx = 2;
constexpr size_t kBiasInputIdx = 3;
constexpr size_t kScaleInputIdx = 4;
constexpr size_t kOffsetXAttrIdx = 6;
constexpr size_t kFixedShiftValAttrIdx = 10;
constexpr size_t kWeightLayoutAttrIdx = 11;
constexpr size_t kPrefoldedPhaseBiasAttrIdx = 12;

constexpr uint32_t kL1UsableBytes = 1008U * 1024U; // Top 16 KiB reserved for bias/scale/zero scratch
constexpr uint8_t kDefaultFixedShiftA16W16 = 42U;
constexpr uint8_t kDefaultFixedShiftA16W8 = 13U;
constexpr int64_t kMinFixedShiftA16W16 = 34;
constexpr int64_t kMaxFixedShiftA16W16 = 43;
constexpr int64_t kMinFixedShiftA16W8 = 5;
constexpr int64_t kMaxFixedShiftA16W8 = 14;
constexpr uint32_t kL1HalfBytes = 512U * 1024U;
constexpr uint32_t kUbBudgetBytes = 228U * 1024U;  // Strictly below 232 KiB scratch / 248 KiB framework cap
constexpr uint32_t kL0AbSlotBytes = 32U * 1024U;   // 2-slot DB inside 64 KiB L0A/L0B
constexpr uint32_t kL0CDbElems = 32768U;           // 128 KiB / 4B per slot (2-slot DB inside 256 KiB L0C)
constexpr uint32_t kL0CSingleBytes = 262144U;
constexpr uint32_t kMaxFastPhases = 16U;

struct PhaseInfo {
    uint32_t ph = 0U;
    uint32_t pw = 0U;
    uint8_t subKh = 0U;
    uint8_t subKw = 0U;
    uint8_t subDilh = 1U;
    uint8_t subDilw = 1U;
    uint8_t khMax = 0U;
    uint8_t stepKh = 1U;
    uint8_t kwMax = 0U;
    uint8_t stepKw = 1U;
    int8_t qhMax = 0;
    int8_t qwMax = 0;
    uint8_t flagsP = 1U;
    uint16_t wTaps = 0U;
    uint16_t outHCnt = 0U;
    uint16_t outWCnt = 0U;
};

inline uint32_t CeilDivU32(uint32_t a, uint32_t b)
{
    return (b == 0U) ? 0U : ((a + b - 1U) / b);
}

inline uint32_t AlignUpU32(uint32_t x, uint32_t a)
{
    return (a == 0U) ? x : (((x + a - 1U) / a) * a);
}

inline uint32_t AlignUp256(uint32_t x)
{
    return (x + 255U) & ~255U;
}

inline uint32_t NormalizeFixedShiftVal(uint32_t xB, uint32_t wB, int64_t rawVal)
{
    if (xB == 2U && wB == 2U) {
        return (rawVal < kMinFixedShiftA16W16 || rawVal > kMaxFixedShiftA16W16)
                   ? static_cast<uint32_t>(kDefaultFixedShiftA16W16)
                   : static_cast<uint32_t>(rawVal);
    }
    if (xB == 2U && wB == 1U) {
        return (rawVal < kMinFixedShiftA16W8 || rawVal > kMaxFixedShiftA16W8)
                   ? static_cast<uint32_t>(kDefaultFixedShiftA16W8)
                   : static_cast<uint32_t>(rawVal);
    }
    return 0U;
}

inline uint32_t OddBank256(uint32_t x)
{
    const uint32_t a = AlignUp256(x);
    return ((a & 511U) == 0U) ? (a + 256U) : a;
}

inline uint32_t EvenBank256(uint32_t x)
{
    const uint32_t a = AlignUp256(x);
    return ((a & 511U) == 256U) ? (a + 256U) : a;
}

inline uint32_t GcdU32(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0U ? 1U : a;
}

inline int32_t FloorDivI32(int32_t a, int32_t b)
{
    int32_t q = a / b;
    int32_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        --q;
    }
    return q;
}

inline int32_t ModPosI32(int32_t a, int32_t b)
{
    int32_t r = a % b;
    return (r < 0) ? (r + b) : r;
}

std::vector<PhaseInfo> AnalyzePhases(const Ops::NN::Conv::ConvT52HostInput& in)
{
    const uint32_t gh = GcdU32(in.sh, in.dh);
    const uint32_t gw = GcdU32(in.sw, in.dw);
    const uint32_t stepKh = in.sh / gh;
    const uint32_t stepKw = in.sw / gw;
    const uint32_t subDilh = in.dh / gh;
    const uint32_t subDilw = in.dw / gw;

    std::vector<PhaseInfo> phases;
    phases.reserve(static_cast<size_t>(in.sh) * in.sw);

    for (uint32_t ph = 0U; ph < in.sh; ++ph) {
        uint32_t khCnt = 0U;
        uint32_t khMax = 0U;
        for (uint32_t k = 0U; k < in.hk; ++k) {
            const int32_t expr = static_cast<int32_t>(ph) + static_cast<int32_t>(in.pt) -
                                 static_cast<int32_t>(k * in.dh);
            if (ModPosI32(expr, static_cast<int32_t>(in.sh)) == 0) {
                ++khCnt;
                khMax = k;
            }
        }
        const uint32_t outHCnt = (ph < in.hi) ? ((in.hi - 1U - ph) / in.sh + 1U) : 0U;

        for (uint32_t pw = 0U; pw < in.sw; ++pw) {
            uint32_t kwCnt = 0U;
            uint32_t kwMax = 0U;
            for (uint32_t k = 0U; k < in.wk; ++k) {
                const int32_t expr = static_cast<int32_t>(pw) + static_cast<int32_t>(in.pl) -
                                     static_cast<int32_t>(k * in.dw);
                if (ModPosI32(expr, static_cast<int32_t>(in.sw)) == 0) {
                    ++kwCnt;
                    kwMax = k;
                }
            }
            const uint32_t outWCnt = (pw < in.wi) ? ((in.wi - 1U - pw) / in.sw + 1U) : 0U;

            PhaseInfo pi;
            pi.ph = ph;
            pi.pw = pw;
            pi.stepKh = static_cast<uint8_t>(stepKh);
            pi.stepKw = static_cast<uint8_t>(stepKw);
            pi.wTaps = static_cast<uint16_t>(khCnt * kwCnt);
            pi.outHCnt = static_cast<uint16_t>(outHCnt);
            pi.outWCnt = static_cast<uint16_t>(outWCnt);

            if (khCnt == 0U || kwCnt == 0U || outHCnt == 0U || outWCnt == 0U) {
                pi.subKh = 0U;
                pi.subKw = 0U;
                pi.subDilh = 1U;
                pi.subDilw = 1U;
                pi.khMax = 0U;
                pi.kwMax = 0U;
                pi.qhMax = 0;
                pi.qwMax = 0;
                pi.flagsP = 1U;
            } else {
                const int32_t qh = FloorDivI32(
                    static_cast<int32_t>(khMax * in.dh) - static_cast<int32_t>(in.pt) - static_cast<int32_t>(ph),
                    static_cast<int32_t>(in.sh));
                const int32_t qw = FloorDivI32(
                    static_cast<int32_t>(kwMax * in.dw) - static_cast<int32_t>(in.pl) - static_cast<int32_t>(pw),
                    static_cast<int32_t>(in.sw));
                pi.subKh = static_cast<uint8_t>(khCnt);
                pi.subKw = static_cast<uint8_t>(kwCnt);
                pi.subDilh = static_cast<uint8_t>(subDilh);
                pi.subDilw = static_cast<uint8_t>(subDilw);
                pi.khMax = static_cast<uint8_t>(khMax);
                pi.kwMax = static_cast<uint8_t>(kwMax);
                pi.qhMax = static_cast<int8_t>(qh);
                pi.qwMax = static_cast<int8_t>(qw);
                pi.flagsP = (khCnt == 1U && kwCnt == 1U && qh == 0 && qw == 0) ? 2U : 0U;
            }
            phases.push_back(pi);
        }
    }
    return phases;
}

} // namespace

namespace Ops {
namespace NN {
namespace Conv {

bool PlanExtendConvTransposeChip52(const ConvT52HostInput& in, optiling::ExtendConvTransposeTilingData& td)
{
    if (!in.isPolyphaseWeight || in.coreCap == 0U || in.batch == 0U || in.depth == 0U || in.oriGroups == 0U ||
        in.oriCout == 0U || in.oriCin == 0U || in.ho == 0U || in.wo == 0U ||
        in.hi == 0U || in.wi == 0U || in.hk == 0U || in.wk == 0U ||
        in.sh == 0U || in.sw == 0U || in.sh > 64U || in.sw > 64U ||
        static_cast<uint64_t>(in.sh) * in.sw > 256ULL ||
        in.dh == 0U || in.dw == 0U ||
        (in.oriCout % in.oriGroups != 0U) || (in.oriCin % in.oriGroups != 0U)) {
        return false;
    }

    const uint32_t maxCores = std::min(in.coreCap, 8U);
    const uint32_t xB = in.xBytes;
    const uint32_t wB = in.wBytes;
    const uint32_t yB = in.yBytes;
    const int32_t effOffsetX = static_cast<int32_t>(static_cast<int8_t>(in.offsetX));
    const bool isA8W8 = (xB == 1U && wB == 1U);
    const bool needPrefoldedBias = isA8W8 && (effOffsetX != 0) && (static_cast<uint64_t>(in.sh) * in.sw > 1ULL);
    if (needPrefoldedBias != in.prefoldedPhaseBias) {
        return false;
    }
    if (in.prefoldedPhaseBias && !in.hasBias) {
        return false;
    }
    const bool isA16W8 = (xB == 2U && wB == 1U);
    const uint32_t c0A = (xB == 2U) ? 16U : 32U;
    const uint32_t c0B = (wB == 2U) ? 16U : 32U;
    const uint32_t c0Eff = std::max(c0A, c0B);
    const uint32_t vecElems = 256U / yB;

    // Polyphase-Native Fractal layout eliminates group enlargement & group-tail padding.
    const uint32_t enlarge = 1U;
    const uint32_t effGroups = in.oriGroups;
    const uint32_t effCoutG = in.oriCout / in.oriGroups;
    const uint32_t effCinG = in.oriCin / in.oriGroups;

    const uint32_t coutAlign = AlignUpU32(effCoutG, c0Eff);
    const uint32_t k1Tot = (coutAlign / c0B) * in.hk * in.wk;
    const uint32_t n1G = CeilDivU32(effCinG, 16U);
    const uint32_t hi = in.hi;
    const uint32_t wi = in.wi;
    const uint32_t ybTotal = CeilDivU32(hi, in.sh);
    const uint32_t xbTotal = CeilDivU32(wi, in.sw);
    const uint32_t bdTotal = in.batch * in.depth;

    const auto phases = AnalyzePhases(in);
    uint32_t activeCount = 0U;
    uint32_t sumActiveTaps = 0U;
    uint32_t maxPhaseTaps = 1U;
    bool allSubpixel = true;
    bool allUnitSubDil = true;
    bool hasNegQw = false;
    int32_t maxNegQwAll = 0;
    int32_t minHOff = std::numeric_limits<int32_t>::max();
    int32_t maxHOff = std::numeric_limits<int32_t>::min();
    int32_t minWOff = std::numeric_limits<int32_t>::max();
    int32_t maxWOff = std::numeric_limits<int32_t>::min();

    for (const auto& p : phases) {
        if (p.subKh > 0U && p.subKw > 0U) {
            ++activeCount;
            const uint32_t taps = static_cast<uint32_t>(p.subKh) * p.subKw;
            sumActiveTaps += taps;
            maxPhaseTaps = std::max(maxPhaseTaps, taps);
            if (!(p.subKh == 1U && p.subKw == 1U && p.qhMax == 0 && p.qwMax == 0)) {
                allSubpixel = false;
            }
            if (!(p.subDilh == 1U && p.subDilw == 1U)) {
                allUnitSubDil = false;
            }
            if (p.qwMax < 0) {
                hasNegQw = true;
                maxNegQwAll = std::max(maxNegQwAll, -static_cast<int32_t>(p.qwMax));
            }
            const int32_t hStart = -static_cast<int32_t>(p.qhMax);
            const int32_t hEnd = hStart + static_cast<int32_t>(p.subKh) - 1;
            const int32_t wStart = -static_cast<int32_t>(p.qwMax);
            const int32_t wEnd = wStart + static_cast<int32_t>(p.subKw) - 1;
            minHOff = std::min(minHOff, hStart);
            maxHOff = std::max(maxHOff, hEnd);
            minWOff = std::min(minWOff, wStart);
            maxWOff = std::max(maxWOff, wEnd);
        }
    }
    const bool hasEmpty = (activeCount < phases.size());
    const bool largeStride = (in.sh > 4U || in.sw > 4U || (in.sh * in.sw) > kMaxFastPhases);

    // 1. Engine selection
    uint32_t engineId = ENGINE_D_POLYPHASE;
    if (in.sh == 1U && in.sw == 1U && in.hk == 1U && in.wk == 1U &&
        in.pt == 0U && in.pb == 0U && in.pl == 0U && in.pr == 0U) {
        engineId = ENGINE_A_GEMM_1X1_S1;
    } else if (in.sh == 1U && in.sw == 1U) {
        engineId = ENGINE_B_CONV_S1;
    } else if (!largeStride && !in.isOutNdhwc &&
               allSubpixel && activeCount > 0U && ybTotal == in.ho && xbTotal == in.wo) {
        engineId = ENGINE_C_SUBPIXEL;
    } else {
        engineId = ENGINE_D_POLYPHASE;
    }

    // Chip 52 FIX_L0C_TO_UB (NZ2DN/NZ2ND) strictly requires nSize*sizeof(DstT)%32==0 and mSize*sizeof(DstT)%32==0.
    // For UB-routed Engines C/D with INT8 output, align M, N, and N-core splits to 32 elements (16 for FP16).
    const uint32_t ubFixAlign =
        (!in.isOutNdhwc && (engineId == ENGINE_C_SUBPIXEL || engineId == ENGINE_D_POLYPHASE) && yB == 1U) ? 32U : 16U;
    const uint32_t nUnitsG = CeilDivU32(effCinG, ubFixAlign);

    // 2. Small-Cin Phase-Packed N-Fusion eligibility (NCDHW fastpath only, sH*sW <= 16)
    bool phasePackAllN = false;
    uint32_t bboxKh = 1U;
    uint32_t bboxKw = 1U;
    int32_t bboxQh = 0;
    int32_t bboxQw = 0;
    const uint32_t pkNFixCand = AlignUpU32(in.sh * in.sw * effCinG, ubFixAlign);
    const bool ubSrcFits = (static_cast<uint64_t>(k1Tot) * n1G * 512ULL <= 112ULL * 1024ULL);
    if (!in.isOutNdhwc && !largeStride && !hasEmpty &&
        effCinG <= 16U && pkNFixCand <= 64U && ubSrcFits) {
        if (engineId == ENGINE_C_SUBPIXEL) {
            const uint64_t l1WPkC =
                static_cast<uint64_t>(coutAlign / c0B) * (pkNFixCand / 16U) * 512ULL;
            const uint32_t minAC = AlignUpU32(std::max(64U, in.wo) * coutAlign * xB, 512U);
            if (l1WPkC <= 112ULL * 1024ULL && l1WPkC + minAC <= kL1UsableBytes) {
                phasePackAllN = true;
            }
        } else if (engineId == ENGINE_D_POLYPHASE && allUnitSubDil && activeCount > 0U) {
            const uint32_t bkh = static_cast<uint32_t>(maxHOff - minHOff + 1);
            const uint32_t bkw = static_cast<uint32_t>(maxWOff - minWOff + 1);
            const double macLimit = (xB == 2U && wB == 2U) ? 1.15 : 1.40;
            const uint64_t l1WPkD =
                static_cast<uint64_t>(coutAlign / c0B) * bkh * bkw * (pkNFixCand / 16U) * 512ULL;
            const bool ubDstFitsD = (l1WPkD <= 112ULL * 1024ULL);
            const uint32_t haloTopCand = static_cast<uint32_t>(std::max(0, -minHOff));
            const uint32_t haloBotCand =
                static_cast<uint32_t>(std::max(0, static_cast<int32_t>(bkh) - 1 + minHOff));
            const uint32_t l1MinRowsD = std::min(in.ho, 1U + haloTopCand + haloBotCand);
            const uint32_t minAD = AlignUpU32(std::max(64U, in.wo * l1MinRowsD) * coutAlign * xB, 512U);
            const bool l1FitsD = (l1WPkD + minAD <= kL1UsableBytes);
            const bool bboxWOk = (in.wo + static_cast<uint32_t>(std::max(0, -minWOff)) <= xbTotal + bkw - 1U);
            if ((-minWOff) >= 0 && bboxWOk && ubDstFitsD && l1FitsD && (bkh * bkw < sumActiveTaps) &&
                (static_cast<double>(bkh * bkw * pkNFixCand) <= static_cast<double>(sumActiveTaps * ubFixAlign) * macLimit)) {
                phasePackAllN = true;
                bboxKh = bkh;
                bboxKw = bkw;
                bboxQh = -minHOff;
                bboxQw = -minWOff;
            }
        }
    }

    // 3. Max top/bottom halo rows for Engine D
    uint32_t maxHaloTop = 0U;
    uint32_t maxHaloBot = 0U;
    if (engineId == ENGINE_D_POLYPHASE) {
        if (phasePackAllN) {
            maxHaloTop = static_cast<uint32_t>(std::max(0, bboxQh));
            maxHaloBot = static_cast<uint32_t>(std::max(0, static_cast<int32_t>(bboxKh) - 1 - bboxQh));
        } else {
            for (const auto& p : phases) {
                if (p.subKh > 0U && p.subKw > 0U) {
                    const int32_t effFh = (static_cast<int32_t>(p.subKh) - 1) * static_cast<int32_t>(p.subDilh) + 1;
                    const int32_t qh = static_cast<int32_t>(p.qhMax);
                    maxHaloTop = std::max(maxHaloTop, static_cast<uint32_t>(std::max(0, qh)));
                    maxHaloBot = std::max(maxHaloBot, static_cast<uint32_t>(std::max(0, effFh - 1 - qh)));
                }
            }
        }
    }

    // 4. Optimal multi-core (g_dim, b_dim, m_dim, n_dim) search
    const uint32_t hwOut = hi * wi;
    const uint32_t clPix = 512U / yB;
    const uint32_t secPix = 128U / yB;
    const uint32_t effMDimMax = std::max(1U, maxCores / std::min(maxCores, effGroups * bdTotal));
    auto chooseFlatMGran = [&](uint32_t totalPix, uint32_t minGran) -> uint32_t {
        if (in.isOutNdhwc) {
            return minGran;
        }
        const uint32_t nCl = CeilDivU32(totalPix, clPix);
        if (nCl >= effMDimMax && CeilDivU32(nCl, effMDimMax) * effMDimMax * 100U <= nCl * 115U) {
            return clPix;
        }
        const uint32_t nSec = CeilDivU32(totalPix, secPix);
        if (secPix >= minGran && nSec >= effMDimMax &&
            CeilDivU32(nSec, effMDimMax) * effMDimMax * 100U <= nSec * 115U) {
            return secPix;
        }
        return minGran;
    };

    const bool rowAlign512Ok = ((wi * yB) >= 512U) || ((512U % (wi * yB)) == 0U);
    const bool engineBFlatM = (engineId == ENGINE_B_CONV_S1) &&
                              (hwOut >= 128U) &&
                              (hi < 8U || (hi < 32U && (hi % 8U != 0U)) ||
                               (!in.isOutNdhwc && !rowAlign512Ok && (hwOut >= 1024U) && (in.hk <= 5U)));
    uint32_t mSplitGran = 1U;
    uint32_t mUnitsTotal = ybTotal;
    if (engineId == ENGINE_A_GEMM_1X1_S1) {
        mSplitGran = chooseFlatMGran(in.ho * in.wo, 1U);
        mUnitsTotal = CeilDivU32(in.ho * in.wo, mSplitGran);
    } else if (engineId == ENGINE_B_CONV_S1) {
        mSplitGran = engineBFlatM ? chooseFlatMGran(hwOut, 16U) : 1U;
        mUnitsTotal = engineBFlatM ? CeilDivU32(hwOut, mSplitGran) : hi;
    }

    bool hasBest = false;
    double bestScore = 0.0;
    uint32_t bestGDim = 1U;
    uint32_t bestBDim = 1U;
    uint32_t bestMDim = 1U;
    uint32_t bestNDim = 1U;
    const uint32_t maxNDim = phasePackAllN ? 1U : std::min(maxCores, nUnitsG);

    for (uint32_t gDim = 1U; gDim <= std::min(maxCores, effGroups); ++gDim) {
        if (maxCores % gDim != 0U || effGroups % gDim != 0U) {
            continue;
        }
        const uint32_t remG = maxCores / gDim;
        for (uint32_t nDim = 1U; nDim <= std::min(remG, maxNDim); ++nDim) {
            if (remG % nDim != 0U) {
                continue;
            }
            const uint32_t remGN = remG / nDim;
            for (uint32_t bDim = 1U; bDim <= std::min(remGN, bdTotal); ++bDim) {
                if (remGN % bDim != 0U) {
                    continue;
                }
                const uint32_t mDim = remGN / bDim;
                if (mDim > mUnitsTotal) {
                    continue;
                }
                const uint32_t cores = gDim * nDim * bDim * mDim;
                if (cores == 0U || cores > maxCores) {
                    continue;
                }

                const uint32_t nUnitCoreMax = CeilDivU32(nUnitsG, nDim);
                const uint32_t cinCoreAlignCand = nUnitCoreMax * ubFixAlign;
                if (cinCoreAlignCand > 1024U) {
                    continue;
                }
                const uint32_t n1CoreMax = cinCoreAlignCand / 16U;
                const uint32_t bCoreMax = CeilDivU32(bdTotal, bDim);
                const uint32_t mCoreMax = CeilDivU32(mUnitsTotal, mDim);
                const uint32_t gCoreMax = effGroups / gDim;

                uint64_t wCoreB = 0ULL;
                if (phasePackAllN) {
                    const uint32_t pkNFix = AlignUpU32(in.sh * in.sw * effCinG, ubFixAlign);
                    const uint32_t wTaps = (engineId == ENGINE_D_POLYPHASE) ? (bboxKh * bboxKw) : 1U;
                    wCoreB = static_cast<uint64_t>(coutAlign / c0B) * wTaps * (pkNFix / 16U) * 512ULL;
                } else if (engineId == ENGINE_A_GEMM_1X1_S1 || engineId == ENGINE_B_CONV_S1) {
                    wCoreB = static_cast<uint64_t>(coutAlign / c0B) * (in.hk * in.wk) * n1CoreMax * 512ULL;
                } else {
                    const uint32_t tapsInL1 = largeStride ? maxPhaseTaps : (in.hk * in.wk);
                    wCoreB = static_cast<uint64_t>(coutAlign / c0B) * tapsInL1 * n1CoreMax * 512ULL;
                }

                const uint64_t minAB = AlignUpU32(std::max(16U, in.wo) * coutAlign * xB, 512U);
                const bool wFitsL1 = (wCoreB + minAB <= kL1UsableBytes);
                const bool wFitsHalf = (wCoreB <= 504ULL * 1024ULL);

                const double idealWork =
                    static_cast<double>(effGroups) * bdTotal * mUnitsTotal * nUnitsG / static_cast<double>(maxCores);
                const double maxWork = static_cast<double>(gCoreMax) * bCoreMax * mCoreMax * nUnitCoreMax;
                const double imbalance = maxWork / std::max(1e-9, idealWork);

                uint32_t mCorePix = mCoreMax * xbTotal;
                if (engineId == ENGINE_A_GEMM_1X1_S1) {
                    mCorePix = std::min(in.ho * in.wo, mCoreMax * mSplitGran);
                } else if (engineId == ENGINE_B_CONV_S1) {
                    mCorePix = engineBFlatM ? std::min(hwOut, mCoreMax * mSplitGran) : (mCoreMax * wi);
                }
                const double mPadWaste =
                    static_cast<double>(AlignUpU32(std::max(1U, mCorePix), ubFixAlign)) / std::max(1U, mCorePix);

                uint32_t estNTiles = 1U;
                uint32_t unsplitNTiles = 1U;
                if ((engineId == ENGINE_C_SUBPIXEL || engineId == ENGINE_D_POLYPHASE) &&
                    !phasePackAllN && !in.isOutNdhwc) {
                    const uint32_t ubMG = AlignUpU32(AlignUpU32(std::min(std::max(1U, mCorePix), vecElems), ubFixAlign),
                                                     vecElems);
                    const uint32_t dstG = (in.sw == 1U) ? ubMG :
                                          (in.sw == 3U) ? ((ubMG / 128U) * 384U) : (in.sw * ubMG);
                    const uint32_t ubPerCh = (in.sw * ubMG + in.sh * dstG + in.sh * wi) * yB;
                    const uint32_t maxNbUb = std::max(ubFixAlign, ((220U * 1024U) / std::max(1U, ubPerCh)) / ubFixAlign * ubFixAlign);
                    estNTiles = std::max(1U, CeilDivU32(cinCoreAlignCand, std::min(128U, maxNbUb)));
                    unsplitNTiles = std::max(1U, CeilDivU32(nUnitsG * ubFixAlign, std::min(128U, maxNbUb)));
                }
                double nSplitPen = 1.0;
                if (wFitsL1 && nDim > 1U && n1CoreMax < 4U && nDim > unsplitNTiles) {
                    nSplitPen = 1.0 + 0.28 * static_cast<double>(nDim - unsplitNTiles) *
                                          static_cast<double>(4U - n1CoreMax) / 4.0;
                }
                const double ubNtPen = 1.0 + (hasEmpty ? 0.20 : 0.08) * static_cast<double>(estNTiles - 1U);

                const double wTotalReads = static_cast<double>(gCoreMax) * static_cast<double>(wCoreB) * cores *
                                           (wFitsL1 ? 1.0 : static_cast<double>(std::max(1U, mCoreMax / 4U)));
                const double xTotalReads = static_cast<double>(bdTotal) * effGroups * coutAlign *
                                           in.ho * in.wo * xB * nDim;
                const double tinyMPen = (mCorePix < 32U) ? 1.25 : 1.0;

                const bool willStack = (engineId == ENGINE_C_SUBPIXEL) && !phasePackAllN && !in.isOutNdhwc &&
                                       (in.depth == 1U) && (bCoreMax > 1U) && (mDim == 1U) &&
                                       (in.batch % bDim == 0U) &&
                                       (bCoreMax * in.ho * in.wo <= 256U) &&
                                       ((hi * wi * yB) % 32U == 0U);
                const double groupSwitchPen = 1.0 + 0.08 * static_cast<double>(gCoreMax - 1U);
                const double batchSwitchPen = willStack ? 1.0 : (1.0 + 0.015 * static_cast<double>(bCoreMax - 1U));
                const uint32_t effMPix = willStack ? (bCoreMax * in.ho * in.wo) : mCorePix;
                double vecPadPen = 1.0;
                if ((engineId == ENGINE_C_SUBPIXEL || engineId == ENGINE_D_POLYPHASE) && !in.isOutNdhwc) {
                    const double vpW = (in.sh * in.sw <= 2U) ? 0.06 : ((in.sh * in.sw <= 4U) ? 0.08 : 0.10);
                    vecPadPen = 1.0 + vpW * (static_cast<double>(AlignUpU32(std::max(1U, effMPix), vecElems)) /
                                                 std::max(1U, effMPix) - 1.0);
                }
                double haloDupPen = 1.0;
                if (mDim > 1U && (engineId == ENGINE_B_CONV_S1 || engineId == ENGINE_D_POLYPHASE)) {
                    const uint32_t haloRows = (engineId == ENGINE_B_CONV_S1) ? ((in.hk - 1U) * in.dh)
                                                                             : (maxHaloTop + maxHaloBot);
                    if (haloRows > 0U) {
                        const double mCoreRows = engineBFlatM
                            ? std::max(1.0, static_cast<double>(mCorePix) / std::max(1U, wi))
                            : std::max(1.0, static_cast<double>(mCoreMax));
                        haloDupPen = 1.0 + 0.05 * (static_cast<double>(haloRows) / mCoreRows);
                    }
                }
                double clSplitPen = 1.0;
                if (mDim > 1U && !in.isOutNdhwc &&
                    (engineId == ENGINE_C_SUBPIXEL || engineId == ENGINE_D_POLYPHASE)) {
                    const uint64_t coreChBytes = static_cast<uint64_t>(mCoreMax) * in.sh * wi * yB;
                    if (coreChBytes >= 512ULL && (coreChBytes % 512ULL != 0ULL)) {
                        clSplitPen = 1.06;
                    }
                }

                double cost = imbalance * mPadWaste * nSplitPen * ubNtPen * tinyMPen *
                              groupSwitchPen * batchSwitchPen * vecPadPen * haloDupPen * clSplitPen *
                              (1.0 + 0.08 * (wTotalReads + 0.15 * xTotalReads) /
                                         std::max(1.0, static_cast<double>(wCoreB) * maxCores +
                                                           xTotalReads / std::max(1U, nDim)));
                if (!wFitsL1) {
                    cost += 100.0;
                } else if (!wFitsHalf && wCoreB > 768ULL * 1024ULL) {
                    cost += 0.25;
                }
                if (cores < maxCores) {
                    cost += static_cast<double>(maxCores - cores) * 0.5;
                }

                if (!hasBest || cost < bestScore) {
                    hasBest = true;
                    bestScore = cost;
                    bestGDim = gDim;
                    bestBDim = bDim;
                    bestMDim = mDim;
                    bestNDim = nDim;
                }
            }
        }
    }

    // Fallback grid if mUnitsTotal < maxCores prevented finding any exact divisor of maxCores
    if (!hasBest) {
        bestGDim = 1U;
        bestNDim = (nUnitsG * ubFixAlign > 1024U) ? std::min(maxCores, maxNDim) : 1U;
        const uint32_t remN = maxCores / bestNDim;
        bestBDim = std::min(remN, bdTotal);
        bestMDim = std::min(remN / bestBDim, mUnitsTotal);
        if (bestMDim == 0U) {
            bestMDim = 1U;
        }
    }

    const uint32_t gDim = bestGDim;
    const uint32_t bDim = bestBDim;
    const uint32_t mDim = bestMDim;
    const uint32_t nDim = bestNDim;
    const uint32_t coreNum = gDim * bDim * mDim * nDim;
    const uint32_t nUnitCoreMax = CeilDivU32(nUnitsG, nDim);
    const uint32_t cinCoreAlign16 = nUnitCoreMax * ubFixAlign;
    // BT (4 KiB = 1024 int32) and FB (8 KiB = 1024 uint64) hardware capacity caps per core
    if (cinCoreAlign16 > 1024U) {
        return false;
    }
    const uint32_t n1CoreMax = cinCoreAlign16 / 16U;
    const uint32_t bCoreMax = CeilDivU32(bdTotal, bDim);

    // 5. Stack batches (Engine C NCDHW small spatial; exact UB budget check at minimum nBlk = ubFixAlign)
    bool stackBatches = false;
    if ((engineId == ENGINE_C_SUBPIXEL) && !phasePackAllN && !in.isOutNdhwc && !largeStride &&
        (in.depth == 1U) && (bCoreMax > 1U) && (mDim == 1U) && (in.batch % bDim == 0U) &&
        (bCoreMax * in.ho * in.wo <= 256U) && ((hi * wi * yB) % 32U == 0U)) {
        const uint32_t sbM = bCoreMax * in.ho * in.wo;
        const uint32_t sbUbM = AlignUpU32(AlignUpU32(sbM, ubFixAlign), vecElems);
        const uint32_t sbDstElems =
            (in.sw == 1U) ? sbUbM : ((in.sw == 3U) ? ((sbUbM / 128U) * 384U) : (in.sw * sbUbM));
        const uint32_t sbUbMin = AlignUp256(in.sw * OddBank256(ubFixAlign * sbUbM * yB)) +
                                 in.sh * OddBank256(ubFixAlign * sbDstElems * yB) +
                                 EvenBank256(ubFixAlign * AlignUpU32(bCoreMax * hi * wi * yB, 32U)) + 1024U;
        if (sbUbMin <= kUbBudgetBytes && AlignUpU32(sbM, ubFixAlign) * ubFixAlign <= kL0CDbElems) {
            stackBatches = true;
        }
    }

    // 6. Compute L1 weight footprint & residency mode (all dtypes use Polyphase-Native Fractal)
    bool perPhaseW = largeStride;
    uint64_t l1WTotal64 = 0ULL;
    if (phasePackAllN) {
        const uint32_t pkNFix = AlignUpU32(in.sh * in.sw * effCinG, ubFixAlign);
        const uint32_t wTaps = (engineId == ENGINE_D_POLYPHASE) ? (bboxKh * bboxKw) : 1U;
        l1WTotal64 = static_cast<uint64_t>(coutAlign / c0B) * wTaps * (pkNFix / 16U) * 512ULL;
    } else if (engineId == ENGINE_A_GEMM_1X1_S1 || engineId == ENGINE_B_CONV_S1) {
        l1WTotal64 = static_cast<uint64_t>(k1Tot) * n1CoreMax * 512ULL;
    } else {
        const uint32_t tapsInL1 = perPhaseW ? maxPhaseTaps : (in.hk * in.wk);
        l1WTotal64 = static_cast<uint64_t>(coutAlign / c0B) * tapsInL1 * n1CoreMax * 512ULL;
    }

    const uint32_t minARows = std::min(in.ho, 1U + maxHaloTop + maxHaloBot);
    const uint32_t minAReserve = AlignUpU32(
        std::max(64U, in.wo * minARows) * coutAlign * xB, 512U);
    bool weightInL1 = (!perPhaseW) && (l1WTotal64 + minAReserve <= kL1UsableBytes);
    if (phasePackAllN && !weightInL1) {
        return false;
    }

    // Check if Engine D even for 1 n_blk=ubFixAlign across all hk*wk taps would overflow L1 -> switch to per-phase W!
    if (engineId == ENGINE_D_POLYPHASE && !phasePackAllN && !weightInL1) {
        const uint64_t minAllPhW = static_cast<uint64_t>(k1Tot) * (ubFixAlign / 16U) * 512ULL;
        if (minAllPhW + minAReserve > kL1UsableBytes) {
            perPhaseW = true;
        }
    }
    // Guard Engine B excess left/right padding where Load3D input columns become empty
    if (engineId == ENGINE_B_CONV_S1 && !phases.empty()) {
        const auto& ph0 = phases[0];
        const uint32_t effFwB = (static_cast<uint32_t>(ph0.subKw) - 1U) * ph0.subDilw + 1U;
        const uint32_t padLB = (ph0.qwMax > 0) ? static_cast<uint32_t>(ph0.qwMax) : 0U;
        const uint32_t wShiftB = (ph0.qwMax < 0) ? static_cast<uint32_t>(-ph0.qwMax) : 0U;
        const uint32_t needWB = wi + effFwB - 1U;
        if (wShiftB >= in.wo || needWB <= padLB) {
            return false;
        }
    }

    // 7. Adaptive use_pack_h (NCDHW only; NDHWC always uses direct per-phase NZ2ND UB->GM)
    const uint32_t rowSrcStrideB = in.sw * xbTotal * yB;
    const uint32_t rowBurstB = wi * yB;
    const uint32_t minDir3dB = (in.sh == 1U) ? 128U : 256U;
    const bool canDirect3d = (!stackBatches) && (maxNegQwAll == 0) &&
                             (rowSrcStrideB % 32U == 0U) &&
                             (rowBurstB >= minDir3dB) &&
                             ((rowBurstB % 128U == 0U) || (in.sh == 1U)) &&
                             (in.sh > 1U || in.sw > 1U);
    bool usePackH = false;
    if (engineId == ENGINE_A_GEMM_1X1_S1 || engineId == ENGINE_B_CONV_S1 ||
        in.isOutNdhwc || largeStride) {
        usePackH = false;
    } else {
        usePackH = !canDirect3d;
    }

    // 8. Size n_blk, rows_per_mtile, k_tile, and l1_a_slot
    uint32_t kTile = (xB == 1U && wB == 1U) ? 128U : 64U;
    uint32_t nBlk = std::min(cinCoreAlign16, 128U);
    uint32_t rowsMt = 1U;
    uint32_t l1ASlot = 512U;
    uint32_t l1WTotal = static_cast<uint32_t>(std::min<uint64_t>(l1WTotal64, kL1UsableBytes));

    if (engineId == ENGINE_A_GEMM_1X1_S1) {
        if (!weightInL1) {
            const uint64_t wPerN1 = static_cast<uint64_t>(coutAlign / c0B) * 512ULL;
            while (nBlk > 16U && (wPerN1 * (nBlk / 16U) + minAReserve > kL1UsableBytes)) {
                nBlk -= 16U;
            }
            l1WTotal = static_cast<uint32_t>(wPerN1 * (nBlk / 16U));
        }
        const uint32_t mPerCore = std::min(in.ho * in.wo, CeilDivU32(mUnitsTotal, mDim) * mSplitGran);
        const uint32_t maxML0c = kL0CDbElems / nBlk;
        const bool need512M = (!in.isOutNdhwc && yB == 1U && mPerCore >= 1024U && maxML0c >= 512U);
        const uint32_t mCap = need512M ? 512U : 256U;
        const uint32_t minGoodK = need512M ? 64U : kTile;
        const uint32_t maxML0a = std::min(mCap, kL0AbSlotBytes / (minGoodK * xB));
        rowsMt = std::min({mPerCore, maxML0a, maxML0c, mCap});
        rowsMt = (rowsMt >= 16U) ? std::max(16U, (rowsMt / 16U) * 16U) : std::max(1U, rowsMt);
        if (!in.isOutNdhwc && rowsMt > clPix && rowsMt < mPerCore) {
            rowsMt = (rowsMt / clPix) * clPix;
        }
        const uint32_t minDbRowsA = need512M ? 512U : 256U;
        while (rowsMt > minDbRowsA && rowsMt < mPerCore &&
               static_cast<uint64_t>(2U) * AlignUpU32(AlignUpU32(rowsMt, 16U) * coutAlign * xB, 512U) + l1WTotal >
                   kL1UsableBytes) {
            rowsMt = (!in.isOutNdhwc && rowsMt > clPix) ? clPix : (rowsMt - 16U);
        }
        while (rowsMt > 16U &&
               AlignUpU32(AlignUpU32(rowsMt, 16U) * coutAlign * xB, 512U) + l1WTotal > kL1UsableBytes) {
            rowsMt -= 16U;
        }
        l1ASlot = AlignUpU32(AlignUpU32(rowsMt, 16U) * coutAlign * xB, 512U);
    } else if (engineId == ENGINE_B_CONV_S1) {
        const uint32_t effFh = (in.hk - 1U) * in.dh + 1U;
        if (!weightInL1) {
            const uint64_t wPerN1 = static_cast<uint64_t>(k1Tot) * 512ULL;
            while (nBlk > 16U && (wPerN1 * (nBlk / 16U) + minAReserve > kL1UsableBytes)) {
                nBlk -= 16U;
            }
            l1WTotal = static_cast<uint32_t>(wPerN1 * (nBlk / 16U));
        }
        if (l1WTotal >= kL1UsableBytes) {
            return false;
        }
        const uint32_t l1AvailA = kL1UsableBytes - l1WTotal;
        const uint32_t maxML0c = kL0CDbElems / nBlk;
        if (engineBFlatM) {
            const uint32_t mPerCore = std::min(hwOut, CeilDivU32(mUnitsTotal, mDim) * mSplitGran);
            const bool need512M = (!in.isOutNdhwc && yB == 1U && mPerCore >= 1024U && maxML0c >= 512U);
            const uint32_t mCap = need512M ? 512U : 256U;
            const uint32_t minGoodK = need512M ? 64U : kTile;
            const uint32_t maxML0a = std::min(mCap, kL0AbSlotBytes / (minGoodK * xB));
            rowsMt = std::min({mPerCore, maxML0a, maxML0c, mCap});
            rowsMt = (rowsMt >= 16U) ? std::max(16U, (rowsMt / 16U) * 16U) : std::max(1U, rowsMt);
            if (!in.isOutNdhwc && rowsMt > clPix && rowsMt < mPerCore) {
                rowsMt = (rowsMt / clPix) * clPix;
            }
            while (rowsMt > 16U) {
                const uint32_t mPadTry = AlignUpU32(rowsMt, 16U);
                const uint32_t padSpanR = (wi - 1U + mPadTry + wi - 1U) / wi;
                const uint32_t spanR = std::min(hi, padSpanR);
                const uint32_t l1HTry = std::min(in.ho, spanR + effFh - 1U);
                const uint32_t aTry = AlignUpU32(l1HTry * in.wo * coutAlign * xB, 512U);
                if (aTry <= l1AvailA / 2U && l1HTry * in.wo <= 65535U && (padSpanR + effFh) <= 255U) {
                    break;
                }
                rowsMt = (!in.isOutNdhwc && rowsMt > clPix) ? clPix : std::max(16U, rowsMt - 16U);
            }
            const uint32_t mPadFinal = AlignUpU32(std::max(1U, rowsMt), 16U);
            const uint32_t padSpanR = (wi - 1U + mPadFinal + wi - 1U) / wi;
            const uint32_t spanR = std::min(hi, padSpanR);
            const uint32_t l1HMax = std::min(in.ho, spanR + effFh - 1U);
            if (l1HMax * in.wo > 65535U || (padSpanR + effFh) > 255U) {
                return false;
            }
            l1ASlot = AlignUpU32(l1HMax * in.wo * coutAlign * xB, 512U);
        } else {
            const uint32_t rPerCore = CeilDivU32(hi, mDim);
            const uint32_t maxML0 = std::min(256U, maxML0c);
            const uint32_t maxRL0 = std::max(1U, maxML0 / wi);
            const uint32_t rowBytesA = std::max(1U, in.wo * coutAlign * xB);
            const uint32_t maxRowsByL1Half = (l1AvailA / 2U) / rowBytesA;
            const uint32_t maxRL1 = (maxRowsByL1Half > (effFh - 1U)) ? (maxRowsByL1Half - (effFh - 1U)) : 1U;
            rowsMt = std::max(1U, std::min({rPerCore, maxRL0, maxRL1}));
            while (rowsMt > 1U && AlignUpU32(rowsMt * wi, 16U) > maxML0) {
                --rowsMt;
            }
            if (static_cast<uint64_t>(AlignUpU32(rowsMt * wi, 16U)) * nBlk * 4ULL > kL0CSingleBytes) {
                nBlk = std::max(16U, static_cast<uint32_t>(
                    (kL0CSingleBytes / (static_cast<uint64_t>(AlignUpU32(rowsMt * wi, 16U)) * 4ULL)) / 16U * 16U));
                if (!weightInL1) {
                    l1WTotal = static_cast<uint32_t>(
                        static_cast<uint64_t>(coutAlign / c0B) * (in.hk * in.wk) * (nBlk / 16U) * 512ULL);
                }
            }
            const uint32_t l1HMax = std::min(in.ho, rowsMt + effFh - 1U);
            const uint32_t padRowsB = CeilDivU32(AlignUpU32(rowsMt * wi, 16U), wi) + effFh - 1U;
            if (l1HMax * in.wo > 65535U || padRowsB > 255U) {
                return false;
            }
            l1ASlot = AlignUpU32(l1HMax * in.wo * coutAlign * xB, 512U);
        }
    } else {
        // Engines C & D: joint UB / L0C / L1 sizing
        const uint32_t rPerCore = stackBatches ? (bCoreMax * ybTotal) : CeilDivU32(ybTotal, mDim);
        const uint32_t xbL0Max = xbTotal + static_cast<uint32_t>((engineId == ENGINE_D_POLYPHASE) ? maxNegQwAll : 0);

        auto ubNeeded = [&](uint32_t rCnt, uint32_t nb) -> uint32_t {
            const uint32_t mReal = rCnt * xbTotal;
            if (in.isOutNdhwc) {
                // Active phases write directly L0C->GM (0 UB); empty phases fill xbTotal rows in UB.
                const uint32_t rowStrideB = AlignUpU32(nb * yB, 32U);
                return hasEmpty ? AlignUp256(xbTotal * rowStrideB) : 0U;
            }
            const uint32_t mPadFix = AlignUpU32(mReal, ubFixAlign);
            const uint32_t ubM = AlignUpU32(mPadFix, vecElems);
            uint32_t dstChElems = (in.sw == 1U) ? ubM :
                                  (in.sw == 3U) ? ((ubM / 128U) * 384U) : (in.sw * ubM);
            if (hasNegQw && !largeStride) {
                const uint32_t trimUbM = AlignUpU32(AlignUpU32(rCnt * xbL0Max, ubFixAlign), vecElems);
                dstChElems = std::max(dstChElems, trimUbM);
            }
            if (phasePackAllN) {
                const uint32_t pkNFix = AlignUpU32(in.sh * in.sw * effCinG, ubFixAlign);
                const uint32_t offTmp = OddBank256(pkNFix * ubM * yB);
                const uint32_t tmpSlot = OddBank256(effCinG * dstChElems * yB);
                if (!usePackH) {
                    return (in.sw == 1U) ? offTmp : (offTmp + in.sh * tmpSlot);
                }
                const uint32_t offPk = (in.sw == 1U) ? offTmp : EvenBank256(offTmp + in.sh * tmpSlot);
                const uint32_t pkB = EvenBank256(effCinG * AlignUpU32(rCnt * in.sh * wi * yB, 32U));
                return offPk + pkB;
            }
            if (largeStride) {
                // One input phase slot + one interleaved row slot (sw * ubM)
                const uint32_t inChB = OddBank256(nb * ubM * yB);
                const uint32_t dstElemsGen = (in.sw == 1U) ? ubM : (((ubM + 127U) / 128U) * 128U * in.sw);
                const uint32_t tmpSlot = OddBank256(nb * dstElemsGen * yB);
                return OddBank256(inChB) + tmpSlot;
            }
            const uint32_t inChB = OddBank256(nb * ubM * yB);
            const uint32_t ubInB = AlignUp256(in.sw * inChB);
            const uint32_t offTmp = (in.sw == 1U && !usePackH) ? 0U : OddBank256(ubInB);
            const uint32_t tmpSlot = OddBank256(nb * dstChElems * yB);
            if (!usePackH) {
                return (in.sw == 1U) ? ubInB : (offTmp + 2U * tmpSlot);
            }
            const uint32_t offPk0 = EvenBank256(offTmp + in.sh * tmpSlot);
            const uint32_t chPkB = AlignUpU32(rCnt * in.sh * wi * yB, 32U);
            const uint32_t pkSlot = EvenBank256(nb * chPkB);
            return offPk0 + pkSlot;
        };

        auto l1ANeed = [&](uint32_t rCnt) -> uint32_t {
            if (engineId == ENGINE_C_SUBPIXEL) {
                return AlignUpU32(AlignUpU32(rCnt * xbTotal, ubFixAlign) * coutAlign * xB, 512U);
            }
            const uint32_t l1HRows = std::min(in.ho, rCnt + maxHaloTop + maxHaloBot);
            return AlignUpU32(l1HRows * in.wo * coutAlign * xB, 512U);
        };

        auto load3dPadOk = [&](uint32_t rCnt) -> bool {
            if (engineId != ENGINE_D_POLYPHASE) {
                return true;
            }
            const uint32_t l1HRowsMax = std::min(in.ho, rCnt + maxHaloTop + maxHaloBot);
            if (l1HRowsMax * in.wo > 65535U) {
                return false;
            }
            const uint32_t mPadMax = AlignUpU32(rCnt * xbL0Max, ubFixAlign);
            if (mPadMax > 1024U) {
                return false;
            }
            const uint32_t extraOutPad = (ybTotal > in.ho) ? (ybTotal - in.ho) : 0U;
            const uint32_t maxRowSkip = maxHaloTop + maxHaloBot + extraOutPad;
            const uint32_t minL1H = std::max(1U, std::min(in.ho, rCnt));
            if (phasePackAllN) {
                const uint32_t padLBox = (bboxQw > 0) ? static_cast<uint32_t>(bboxQw) : 0U;
                if (in.wo + padLBox > xbTotal + bboxKw - 1U) {
                    return false;
                }
                const uint32_t minOutH = CeilDivU32(maxRowSkip * xbTotal + AlignUpU32(rCnt * xbTotal, ubFixAlign), xbTotal);
                const uint32_t needH = minOutH + bboxKh - 1U;
                return (needH <= minL1H + 255U);
            }
            for (const auto& p : phases) {
                if (p.subKh == 0U || p.subKw == 0U) {
                    continue;
                }
                const uint32_t effFh = (static_cast<uint32_t>(p.subKh) - 1U) * p.subDilh + 1U;
                const uint32_t effFw = (static_cast<uint32_t>(p.subKw) - 1U) * p.subDilw + 1U;
                const uint32_t wSkip = (p.qwMax < 0) ? static_cast<uint32_t>(-p.qwMax) : 0U;
                const uint32_t padLPh = (p.qwMax > 0) ? static_cast<uint32_t>(p.qwMax) : 0U;
                const uint32_t outW = xbTotal + wSkip;
                if (in.wo + padLPh > outW + effFw - 1U) {
                    return false;
                }
                const uint32_t mPadP = AlignUpU32(rCnt * outW, ubFixAlign);
                const uint32_t mStartMax = maxRowSkip * outW + wSkip;
                const uint32_t minOutH = CeilDivU32(mStartMax + mPadP, outW);
                const uint32_t needH = minOutH + effFh - 1U;
                if (mPadP > 1024U || needH > minL1H + 255U) {
                    return false;
                }
            }
            return true;
        };

        if (phasePackAllN) {
            nBlk = AlignUpU32(in.sh * in.sw * effCinG, ubFixAlign);
            const uint32_t kMinEff = (engineId == ENGINE_C_SUBPIXEL) ? std::min(c0Eff, coutAlign)
                                                                     : std::min(kTile, coutAlign);
            const uint32_t maxML0 = std::min({512U, kL0CDbElems / nBlk, kL0AbSlotBytes / (kMinEff * xB)});
            uint32_t maxR = std::max(1U, std::min(rPerCore, maxML0 / xbTotal));
            const uint32_t l1AvailA = std::max(minAReserve, kL1UsableBytes - (weightInL1 ? l1WTotal : 0U));
            while (maxR > 1U) {
                const uint32_t mPadTry = AlignUpU32(maxR * xbTotal, ubFixAlign);
                if (l1ANeed(maxR) <= l1AvailA &&
                    mPadTry * nBlk <= kL0CDbElems &&
                    mPadTry * kMinEff * xB <= kL0AbSlotBytes &&
                    load3dPadOk(maxR) &&
                    ubNeeded(maxR, effCinG) <= kUbBudgetBytes) {
                    break;
                }
                --maxR;
            }
            const uint32_t mPadPkFinal = AlignUpU32(maxR * xbTotal, ubFixAlign);
            if (l1ANeed(maxR) > l1AvailA ||
                mPadPkFinal * nBlk > kL0CDbElems ||
                mPadPkFinal * kMinEff * xB > kL0AbSlotBytes ||
                !load3dPadOk(maxR) ||
                ubNeeded(maxR, effCinG) > kUbBudgetBytes) {
                return false;
            }
            rowsMt = maxR;
        } else if (stackBatches) {
            rowsMt = rPerCore;
            nBlk = std::min(cinCoreAlign16, 128U);
            while (nBlk > ubFixAlign && (ubNeeded(rowsMt, nBlk) > kUbBudgetBytes ||
                                         AlignUpU32(rowsMt * xbTotal, ubFixAlign) * nBlk > kL0CDbElems)) {
                nBlk -= ubFixAlign;
            }
            if (ubNeeded(rowsMt, nBlk) > kUbBudgetBytes ||
                AlignUpU32(rowsMt * xbTotal, ubFixAlign) * nBlk > kL0CDbElems) {
                return false;
            }
        } else {
            const uint32_t nbAlign = ubFixAlign;
            const uint32_t nMaxCand = AlignUpU32(cinCoreAlign16, nbAlign);
            std::vector<uint32_t> candNblks;
            if (nMaxCand <= 128U) {
                candNblks.push_back(nMaxCand);
            }
            const uint32_t stdCands[] = {128U, 112U, 96U, 80U, 64U, 48U, 32U, 16U};
            for (uint32_t nb : stdCands) {
                if (nb <= nMaxCand && (nb % nbAlign == 0U) &&
                    std::find(candNblks.begin(), candNblks.end(), nb) == candNblks.end()) {
                    candNblks.push_back(nb);
                }
            }
            if (candNblks.empty()) {
                candNblks.push_back(nbAlign);
            }

            const uint32_t kEff = std::min(kTile, coutAlign);
            const uint32_t wTapsStream = perPhaseW ? maxPhaseTaps : (in.hk * in.wk);

            using TileScore = std::tuple<uint32_t, uint32_t, double, uint32_t, uint32_t, int64_t>;
            using TileScoreInt = std::tuple<uint32_t, uint32_t, uint32_t, double, int64_t>;
            bool foundTile = false;
            TileScore bestScoreFp16{};
            TileScoreInt bestScoreInt{};
            uint32_t chosenNb = nbAlign;
            uint32_t chosenR = 1U;

            for (uint32_t nb : candNblks) {
                const uint64_t wForNb = weightInL1
                    ? l1WTotal64
                    : (static_cast<uint64_t>(coutAlign / c0B) * wTapsStream * (nb / 16U) * 512ULL);
                if (wForNb >= kL1UsableBytes) {
                    continue;
                }
                const uint32_t l1AvailA = kL1UsableBytes - static_cast<uint32_t>(wForNb);
                const uint32_t maxML0 = std::min({512U, kL0CDbElems / nb, kL0AbSlotBytes / (kEff * xB)});
                uint32_t maxR = std::max(1U, std::min(rPerCore, maxML0 / std::max(1U, xbL0Max)));
                while (maxR > 1U) {
                    const uint32_t mPadTry = AlignUpU32(maxR * xbL0Max, ubFixAlign);
                    const bool l0cOk = (mPadTry * nb <= kL0CDbElems);
                    const bool l0aOk = (mPadTry * c0Eff * xB <= kL0AbSlotBytes);
                    if (l1ANeed(maxR) <= l1AvailA && l0cOk && l0aOk && load3dPadOk(maxR) &&
                        ubNeeded(maxR, nb) <= kUbBudgetBytes) {
                        break;
                    }
                    --maxR;
                }
                const uint32_t mPadFinal = AlignUpU32(maxR * xbL0Max, ubFixAlign);
                if (ubNeeded(maxR, nb) > kUbBudgetBytes ||
                    (mPadFinal * nb > kL0CDbElems) ||
                    (mPadFinal * c0Eff * xB > kL0AbSlotBytes) ||
                    !load3dPadOk(maxR) ||
                    l1ANeed(maxR) > l1AvailA) {
                    continue;
                }

                const uint32_t mEff = maxR * xbTotal;
                const uint32_t nMt = CeilDivU32(rPerCore, maxR);
                const uint32_t nNt = CeilDivU32(cinCoreAlign16, nb);
                const uint32_t unbalN = (nNt > 1U && (cinCoreAlign16 % nb != 0U)) ? 1U : 0U;
                const uint32_t tinyPen = (mEff < 32U && rPerCore * xbTotal >= 32U) ? 1U : 0U;
                const double mPadRatio = static_cast<double>(AlignUpU32(mEff, ubFixAlign)) / std::max(1U, mEff);
                const double haloMult = (engineId == ENGINE_D_POLYPHASE)
                    ? (1.0 + 0.08 * static_cast<double>(nMt * (maxHaloTop + maxHaloBot)) / std::max(1U, rPerCore))
                    : 1.0;
                const double effPad = std::round(mPadRatio * haloMult * 1000.0) / 1000.0;

                if (xB == 2U && wB == 2U) {
                    TileScore sc = std::make_tuple(tinyPen, nMt * nNt, effPad, nNt, unbalN,
                                                   -static_cast<int64_t>(mEff) * static_cast<int64_t>(nb));
                    if (!foundTile || sc < bestScoreFp16) {
                        foundTile = true;
                        bestScoreFp16 = sc;
                        chosenNb = nb;
                        chosenR = maxR;
                    }
                } else {
                    TileScoreInt sc = std::make_tuple(tinyPen, nMt * nNt, nNt, effPad,
                                                      -static_cast<int64_t>(mEff) * static_cast<int64_t>(nb));
                    if (!foundTile || sc < bestScoreInt) {
                        foundTile = true;
                        bestScoreInt = sc;
                        chosenNb = nb;
                        chosenR = maxR;
                    }
                }
            }
            if (!foundTile) {
                return false;
            }
            nBlk = chosenNb;
            rowsMt = ((hasNegQw && (largeStride || in.sw == 1U)) ||
                      (largeStride && ((rowSrcStrideB % 32U) != 0U))) ? 1U : chosenR;
        }

        l1ASlot = l1ANeed(rowsMt);
        if (!weightInL1) {
            const uint32_t wTapsStream = perPhaseW ? maxPhaseTaps : (in.hk * in.wk);
            l1WTotal = static_cast<uint32_t>(
                static_cast<uint64_t>(coutAlign / c0B) * wTapsStream * (nBlk / 16U) * 512ULL);
        }
    }

    // 9. L1A double-buffering & L1 bit19 bank-half placement
    bool dblL1A = false;
    uint32_t l1A1Off = 0U;
    uint32_t l1WBase = l1ASlot;
    bool useL1BankHalf = false;

    if (static_cast<uint64_t>(2U) * l1ASlot + l1WTotal <= kL1UsableBytes) {
        dblL1A = true;
        if (l1ASlot <= kL1HalfBytes &&
            (static_cast<uint64_t>(kL1HalfBytes) + l1ASlot + l1WTotal <= kL1UsableBytes)) {
            l1A1Off = kL1HalfBytes;
            l1WBase = kL1HalfBytes + l1ASlot;
        } else {
            l1A1Off = l1ASlot;
            l1WBase = 2U * l1ASlot;
        }
    } else {
        if (l1ASlot <= kL1HalfBytes && l1WTotal <= (kL1UsableBytes - kL1HalfBytes)) {
            l1WBase = kL1HalfBytes;
            useL1BankHalf = true;
        } else {
            l1WBase = l1ASlot;
        }
    }

    if (static_cast<uint64_t>(l1WBase) + l1WTotal > kL1UsableBytes) {
        return false;
    }

    // 10. Clamp k_tile for L0A/L0B 2-slot DB (Engine A & C)
    if (engineId == ENGINE_A_GEMM_1X1_S1 || engineId == ENGINE_C_SUBPIXEL) {
        const uint32_t mPadMax = AlignUpU32(rowsMt * ((engineId == ENGINE_C_SUBPIXEL) ? xbTotal : 1U), ubFixAlign);
        const uint32_t nbEff = phasePackAllN ? AlignUpU32(in.sh * in.sw * effCinG, ubFixAlign) : nBlk;
        const uint32_t maxKa = (kL0AbSlotBytes / (mPadMax * xB)) / c0Eff * c0Eff;
        const uint32_t maxKb = (kL0AbSlotBytes / (nbEff * wB)) / c0Eff * c0Eff;
        kTile = std::max(c0Eff, std::min({kTile, maxKa, maxKb}));
    }

    // 11. Assemble flags (unitFlag enabled across all 4 engines: L0C->GM on A/B and NZ2DN L0C->UB on C/D)
    uint32_t flags = FLAG_USE_UNIT_FLAG;
    if (usePackH) {
        flags |= FLAG_USE_PACK_H;
    }
    if (stackBatches) {
        flags |= FLAG_STACK_BATCHES;
    }
    if (weightInL1) {
        flags |= FLAG_WEIGHT_IN_L1;
    }
    if (phasePackAllN) {
        flags |= FLAG_PHASE_PACK_ALL_N;
    }
    flags |= FLAG_POLYPHASE_WEIGHT;
    if ((isA16W8 && (effCoutG % 32U != 0U)) || (effCoutG % c0Eff != 0U)) {
        flags |= FLAG_PAD_COUT_C1A;
    }
    if (dblL1A) {
        flags |= FLAG_DOUBLE_BUF_L1A;
    }
    if (useL1BankHalf) {
        flags |= FLAG_USE_L1_BANK_HALF;
    }
    if (engineBFlatM) {
        flags |= FLAG_ENGINE_B_FLAT_M;
    }
    if (hasEmpty) {
        flags |= FLAG_HAS_EMPTY_PHASE;
    }
    if (hasNegQw) {
        flags |= FLAG_HAS_NEG_QW;
    }
    if (in.hasBias) {
        flags |= FLAG_HAS_BIAS;
    }
    if (in.enRelu) {
        flags |= FLAG_EN_RELU;
    }
    if (in.isOutNdhwc) {
        flags |= FLAG_OUT_NDHWC;
    }
    if (perPhaseW) {
        flags |= FLAG_PER_PHASE_W;
    }
    if (in.prefoldedPhaseBias) {
        flags |= FLAG_PREFOLDED_PHASE_BIAS;
    }

    // 12. Populate flat 512-byte ExtendConvTransposeTilingData
    td.set_core_num(coreNum);
    td.set_engine_id(engineId);
    td.set_batch(in.batch);
    td.set_depth(in.depth);
    td.set_groups(effGroups);
    td.set_cout_g(effCoutG);
    td.set_cin_g(effCinG);
    td.set_ori_cout(in.oriCout);
    td.set_ori_cin(in.oriCin);
    td.set_ho(in.ho);
    td.set_wo(in.wo);
    td.set_hi(hi);
    td.set_wi(wi);
    td.set_hk(in.hk);
    td.set_wk(in.wk);
    td.set_sh(in.sh);
    td.set_sw(in.sw);
    td.set_dh(in.dh);
    td.set_dw(in.dw);
    td.set_pt(in.pt);
    td.set_pb(in.pb);
    td.set_pl(in.pl);
    td.set_pr(in.pr);
    td.set_g_dim(gDim);
    td.set_b_dim(bDim);
    td.set_m_dim(mDim);
    td.set_n_dim(nDim);
    td.set_rows_per_mtile(rowsMt);
    td.set_n_blk(nBlk);
    td.set_k_tile(kTile);
    td.set_flags(flags);
    td.set_l1_a_slot_bytes(l1ASlot);
    td.set_l1_a1_off_bytes(l1A1Off);
    td.set_l1_w_base_bytes(l1WBase);
    td.set_l1_w_total_bytes(l1WTotal);
    td.set_a16w8_enlarge(enlarge);
    td.set_yb_total(ybTotal);
    td.set_xb_total(xbTotal);
    td.set_bbox_kh(bboxKh);
    td.set_bbox_kw(bboxKw);
    td.set_bbox_qh_max(bboxQh);
    td.set_bbox_qw_max(bboxQw);
    td.set_max_halo_top(maxHaloTop);
    td.set_max_halo_bot(maxHaloBot);
    td.set_quant_mode(in.quantMode);
    td.set_fixed_shift_val(NormalizeFixedShiftVal(xB, wB, static_cast<int64_t>(in.fixedShiftVal)));
    td.set_offset_x(effOffsetX);
    td.set_m_split_gran(mSplitGran);

    uint64_t phLo[kMaxFastPhases] = {0ULL};
    uint64_t phHi[kMaxFastPhases] = {0ULL};
    uint32_t phWOff[kMaxFastPhases] = {0U};

    // ph_woff_P stores the group-relative starting K1 fractal index of phase P in Polyphase-Native Fractal.
    uint32_t k1CurOff = 0U;
    const size_t fillCount = std::min(phases.size(), static_cast<size_t>(kMaxFastPhases));
    for (size_t idx = 0U; idx < fillCount; ++idx) {
        const auto& p = phases[idx];
        phLo[idx] =
            (static_cast<uint64_t>(p.subKh)) |
            (static_cast<uint64_t>(p.subKw) << 8) |
            (static_cast<uint64_t>(p.subDilh) << 16) |
            (static_cast<uint64_t>(p.subDilw) << 24) |
            (static_cast<uint64_t>(p.khMax) << 32) |
            (static_cast<uint64_t>(p.stepKh) << 40) |
            (static_cast<uint64_t>(p.kwMax) << 48) |
            (static_cast<uint64_t>(p.stepKw) << 56);
        phHi[idx] =
            (static_cast<uint64_t>(static_cast<uint8_t>(p.qhMax))) |
            (static_cast<uint64_t>(static_cast<uint8_t>(p.qwMax)) << 8) |
            (static_cast<uint64_t>(p.flagsP) << 16) |
            (static_cast<uint64_t>(p.outHCnt) << 32) |
            (static_cast<uint64_t>(p.outWCnt) << 48);
        phWOff[idx] = k1CurOff;
        if (p.wTaps > 0U) {
            k1CurOff += (coutAlign / c0B) * static_cast<uint32_t>(p.wTaps);
        }
    }

#define SET_PH_FIELDS(P)         \
    td.set_ph_lo_##P(phLo[P]);   \
    td.set_ph_hi_##P(phHi[P]);   \
    td.set_ph_woff_##P(phWOff[P])
    SET_PH_FIELDS(0);  SET_PH_FIELDS(1);  SET_PH_FIELDS(2);  SET_PH_FIELDS(3);
    SET_PH_FIELDS(4);  SET_PH_FIELDS(5);  SET_PH_FIELDS(6);  SET_PH_FIELDS(7);
    SET_PH_FIELDS(8);  SET_PH_FIELDS(9);  SET_PH_FIELDS(10); SET_PH_FIELDS(11);
    SET_PH_FIELDS(12); SET_PH_FIELDS(13); SET_PH_FIELDS(14); SET_PH_FIELDS(15);
#undef SET_PH_FIELDS
    return true;
}

static ge::graphStatus ExtendConvTransposeTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, CUBE_INNER_ERR_REPORT("ExtendConvTranspose", "TilingContext is null."),
                return ge::GRAPH_FAILED);
    const char* opName = context->GetNodeName();

    const auto* compileInfo = context->GetCompileInfo<ExtendConvTransposeCompileInfo>();
    OP_CHECK_IF(compileInfo == nullptr || compileInfo->core_num <= 0,
                CUBE_INNER_ERR_REPORT(opName, "Invalid compile info or core_num."),
                return ge::GRAPH_FAILED);

    Conv3dBpInputV2RunInfo runInfo{};
    OP_CHECK_IF(!SetRunInfoToV2(context, runInfo, optiling::OpTypeV2::kExtendConvTranspose),
                CUBE_INNER_ERR_REPORT(opName, "SetRunInfoToV2 failed."),
                return ge::GRAPH_FAILED);

    // Chip 52 ExtendConvTranspose supports 2D conv transpose (D=1 or batched depth with dk=1, stride_d=1, pad_d=0).
    OP_CHECK_IF(runInfo.kernel_d != 1 || runInfo.stride_d != 1 || runInfo.pad_h != 0 || runInfo.pad_t != 0 ||
                    runInfo.dedx_d != runInfo.dedy_d,
                CUBE_INNER_ERR_REPORT(opName,
                                      "Unsupported 3D depth params: dk=%d, sD=%d, padFront=%d, padBack=%d, di=%d, do=%d.",
                                      runInfo.kernel_d, runInfo.stride_d, runInfo.pad_h, runInfo.pad_t,
                                      runInfo.dedx_d, runInfo.dedy_d),
                return ge::GRAPH_FAILED);

    // Optional bias & scale detection (matches upstream ops-nn semantics).
    const auto* biasShape = context->GetOptionalInputShape(kBiasInputIdx);
    const bool hasBias = (biasShape != nullptr && biasShape->GetStorageShape().GetShapeSize() != 0);

    uint32_t quantMode = static_cast<uint32_t>(QuantMode::NO_QUANT);
    const auto* scaleShape = context->GetOptionalInputShape(kScaleInputIdx);
    if (scaleShape != nullptr && scaleShape->GetStorageShape().GetShapeSize() != 0) {
        quantMode = (scaleShape->GetStorageShape().GetShapeSize() == 1)
                        ? static_cast<uint32_t>(QuantMode::SCALAR_QUANT)
                        : static_cast<uint32_t>(QuantMode::VECTOR_QUANT);
    }

    const auto* attrs = context->GetAttrs();
    int32_t offsetX = 0;
    int64_t weightLayout = 0;
    int64_t prefoldedPhaseBiasAttr = 0;
    const int64_t rawShiftVal =
        (attrs != nullptr && attrs->GetAttrPointer<int64_t>(kFixedShiftValAttrIdx) != nullptr)
            ? *(attrs->GetAttrPointer<int64_t>(kFixedShiftValAttrIdx))
            : -1;
    if (attrs != nullptr) {
        const auto* offsetPtr = attrs->GetAttrPointer<int64_t>(kOffsetXAttrIdx);
        if (offsetPtr != nullptr) {
            offsetX = static_cast<int32_t>(static_cast<int8_t>(*offsetPtr));
        }
        if (attrs->GetAttrNum() > kWeightLayoutAttrIdx) {
            const auto* layoutPtr = attrs->GetAttrPointer<int64_t>(kWeightLayoutAttrIdx);
            if (layoutPtr != nullptr) {
                weightLayout = *layoutPtr;
            }
        }
        if (attrs->GetAttrNum() > kPrefoldedPhaseBiasAttrIdx) {
            const auto* prefoldPtr = attrs->GetAttrPointer<int64_t>(kPrefoldedPhaseBiasAttrIdx);
            if (prefoldPtr != nullptr) {
                prefoldedPhaseBiasAttr = *prefoldPtr;
            }
        }
    }
    const uint32_t fixedShiftVal = NormalizeFixedShiftVal(
        static_cast<uint32_t>(runInfo.a_dtype_bytes), static_cast<uint32_t>(runInfo.b_dtype_bytes), rawShiftVal);

    const ge::Format filterPrimaryFmt = static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo.filterFormat));
    const ge::Format yPrimaryFmt = static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo.yFormat));
    const bool isOutNdhwc = (yPrimaryFmt == ge::FORMAT_NDHWC);

    // Chip 52 single-output ExtendConvTranspose requires offline Polyphase-Native Fractal weights
    // produced by Conv2DTransposeFixpipeFusionPass: validate marker attr + exact 4D StorageShape
    // [G * K1_tot, N1_G, 16, C0_B] across all 3 dtypes (A16W16 / A16W8 / A8W8).
    OP_CHECK_IF(weightLayout != 1 || filterPrimaryFmt != ge::FORMAT_FRACTAL_Z,
                CUBE_INNER_ERR_REPORT(opName,
                                      "Expected Polyphase-Native Fractal filter (_convt52_weight_layout=1, "
                                      "FRACTAL_Z), got layout=%ld format=%d.",
                                      static_cast<long>(weightLayout), static_cast<int>(filterPrimaryFmt)),
                return ge::GRAPH_FAILED);
    // For asymmetric A8W8 (offset_x != 0, stride > 1), require offline prefolded per-phase INT32 bias
    // [sH * sW * oriCin] with marker _convt52_prefolded_phase_bias == 1 (fail-closed otherwise).
    OP_CHECK_IF(runInfo.stride_h <= 0 || runInfo.stride_w <= 0 || runInfo.stride_h > 64 || runInfo.stride_w > 64 ||
                    static_cast<int64_t>(runInfo.stride_h) * static_cast<int64_t>(runInfo.stride_w) > 256,
                CUBE_INNER_ERR_REPORT(opName, "Unsupported stride %dx%d for Chip 52 ExtendConvTranspose.",
                                      runInfo.stride_h, runInfo.stride_w),
                return ge::GRAPH_FAILED);
    const int64_t nPhasesChk = static_cast<int64_t>(runInfo.stride_h) * static_cast<int64_t>(runInfo.stride_w);
    const bool needPrefoldedBias =
        (runInfo.a_dtype_bytes == 1 && runInfo.b_dtype_bytes == 1 && offsetX != 0 && nPhasesChk > 1);
    OP_CHECK_IF(needPrefoldedBias && (prefoldedPhaseBiasAttr != 1 || !hasBias),
                CUBE_INNER_ERR_REPORT(opName,
                                      "Asymmetric A8W8 (offset_x=%d, stride=%dx%d) requires offline prefolded "
                                      "phase bias (_convt52_prefolded_phase_bias=1 and bias input).",
                                      offsetX, runInfo.stride_h, runInfo.stride_w),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!needPrefoldedBias && prefoldedPhaseBiasAttr != 0,
                CUBE_INNER_ERR_REPORT(opName,
                                      "Unexpected _convt52_prefolded_phase_bias=%ld for non-asymmetric/s=1 case.",
                                      static_cast<long>(prefoldedPhaseBiasAttr)),
                return ge::GRAPH_FAILED);
    if (needPrefoldedBias) {
        const auto* biasDesc = context->GetOptionalInputDesc(kBiasInputIdx);
        OP_CHECK_IF(biasDesc == nullptr || biasDesc->GetDataType() != ge::DT_INT32,
                    CUBE_INNER_ERR_REPORT(opName, "Prefolded phase bias must have dtype DT_INT32."),
                    return ge::GRAPH_FAILED);
        const auto& bStore = biasShape->GetStorageShape();
        OP_CHECK_IF(runInfo.dedx_cin <= 0 ||
                        static_cast<int64_t>(runInfo.dedx_cin) > (std::numeric_limits<int64_t>::max() / nPhasesChk),
                    CUBE_INNER_ERR_REPORT(opName, "Prefolded phase bias length overflows int64."),
                    return ge::GRAPH_FAILED);
        const int64_t expectedBiasLen = nPhasesChk * static_cast<int64_t>(runInfo.dedx_cin);
        OP_CHECK_IF(bStore.GetDimNum() != 1U || bStore.GetDim(0) != expectedBiasLen,
                    CUBE_INNER_ERR_REPORT(opName,
                                          "Invalid prefolded phase bias length: expected [%ld], got dimNum=%zu.",
                                          static_cast<long>(expectedBiasLen), bStore.GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    const auto* filterShape = context->GetInputShape(kFilterInputIdx);
    OP_CHECK_IF(filterShape == nullptr, CUBE_INNER_ERR_REPORT(opName, "filter shape is null."),
                return ge::GRAPH_FAILED);
    const auto& filterStorage = filterShape->GetStorageShape();
    const uint32_t chkC0A = (runInfo.a_dtype_bytes == 2) ? 16U : 32U;
    const uint32_t chkC0B = (runInfo.b_dtype_bytes == 2) ? 16U : 32U;
    const uint32_t chkC0Eff = std::max(chkC0A, chkC0B);
    const int64_t chkGroups = static_cast<int64_t>(runInfo.groups);
    const int64_t chkCoutG = static_cast<int64_t>(runInfo.dedy_cout) / chkGroups;
    const int64_t chkCinG = static_cast<int64_t>(runInfo.dedx_cin) / chkGroups;
    const int64_t chkK1Tot =
        static_cast<int64_t>(AlignUpU32(static_cast<uint32_t>(chkCoutG), chkC0Eff) / chkC0B) *
        static_cast<int64_t>(runInfo.kernel_h) * static_cast<int64_t>(runInfo.kernel_w);
    const int64_t chkN1G = static_cast<int64_t>(CeilDivU32(static_cast<uint32_t>(chkCinG), 16U));
    OP_CHECK_IF(filterStorage.GetDimNum() != 4U ||
                    filterStorage.GetDim(0) != chkGroups * chkK1Tot ||
                    filterStorage.GetDim(1) != chkN1G ||
                    filterStorage.GetDim(2) != 16 ||
                    filterStorage.GetDim(3) != static_cast<int64_t>(chkC0B),
                CUBE_INNER_ERR_REPORT(opName,
                                      "Invalid Polyphase-Native Fractal storage shape: expected [%ld, %ld, 16, %u].",
                                      static_cast<long>(chkGroups * chkK1Tot), static_cast<long>(chkN1G), chkC0B),
                return ge::GRAPH_FAILED);

    ConvT52HostInput hostIn;
    hostIn.coreCap = static_cast<uint32_t>(compileInfo->core_num);
    hostIn.batch = static_cast<uint32_t>(runInfo.batch_n);
    hostIn.depth = static_cast<uint32_t>(runInfo.dedx_d);
    hostIn.oriGroups = static_cast<uint32_t>(runInfo.groups);
    hostIn.oriCout = static_cast<uint32_t>(runInfo.dedy_cout);
    hostIn.oriCin = static_cast<uint32_t>(runInfo.dedx_cin);
    hostIn.ho = static_cast<uint32_t>(runInfo.dedy_h);
    hostIn.wo = static_cast<uint32_t>(runInfo.dedy_w);
    hostIn.hi = static_cast<uint32_t>(runInfo.dedx_h);
    hostIn.wi = static_cast<uint32_t>(runInfo.dedx_w);
    hostIn.hk = static_cast<uint32_t>(runInfo.kernel_h);
    hostIn.wk = static_cast<uint32_t>(runInfo.kernel_w);
    hostIn.sh = static_cast<uint32_t>(runInfo.stride_h);
    hostIn.sw = static_cast<uint32_t>(runInfo.stride_w);
    hostIn.dh = static_cast<uint32_t>(runInfo.dilation_h);
    hostIn.dw = static_cast<uint32_t>(runInfo.dilation_w);
    hostIn.pt = static_cast<uint32_t>(std::max(0, runInfo.pad_u));
    hostIn.pb = static_cast<uint32_t>(std::max(0, runInfo.pad_d));
    hostIn.pl = static_cast<uint32_t>(std::max(0, runInfo.pad_l));
    hostIn.pr = static_cast<uint32_t>(std::max(0, runInfo.pad_r));
    hostIn.xBytes = static_cast<uint32_t>(runInfo.a_dtype_bytes);
    hostIn.wBytes = static_cast<uint32_t>(runInfo.b_dtype_bytes);
    hostIn.yBytes = static_cast<uint32_t>(runInfo.c_dtype_bytes);
    hostIn.isPolyphaseWeight = true;
    hostIn.prefoldedPhaseBias = needPrefoldedBias;
    hostIn.isOutNdhwc = isOutNdhwc;
    hostIn.hasBias = hasBias;
    hostIn.enRelu = (runInfo.enRelu0 != 0U);
    hostIn.quantMode = quantMode;
    hostIn.fixedShiftVal = fixedShiftVal;
    hostIn.offsetX = offsetX;

    optiling::ExtendConvTransposeTilingData tilingData;
    OP_CHECK_IF(!PlanExtendConvTransposeChip52(hostIn, tilingData),
                CUBE_INNER_ERR_REPORT(opName, "PlanExtendConvTransposeChip52 failed."),
                return ge::GRAPH_FAILED);

    // Zero user workspace; reserve only platform lib API workspace if requested by runtime.
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, CUBE_INNER_ERR_REPORT(opName, "workspaces is null."),
                return ge::GRAPH_FAILED);
    size_t sysWorkspace = 0U;
    if (IsSocVersionFuse(context) && context->GetPlatformInfo() != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        sysWorkspace = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    }
    workspaces[0] = sysWorkspace;

    auto* rawTiling = context->GetRawTilingData();
    OP_CHECK_IF(rawTiling == nullptr, CUBE_INNER_ERR_REPORT(opName, "rawTiling is null."),
                return ge::GRAPH_FAILED);
    const size_t tilingDataSize = tilingData.GetDataSize();
    OP_CHECK_IF(tilingDataSize % sizeof(uint64_t) != 0U || tilingDataSize > rawTiling->GetCapacity(),
                CUBE_INNER_ERR_REPORT(opName, "Invalid tilingDataSize=%zu (cap=%zu).",
                                      tilingDataSize, rawTiling->GetCapacity()),
                return ge::GRAPH_FAILED);

    tilingData.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tilingDataSize);
    context->SetTilingKey(0U);
    context->SetBlockDim(tilingData.get_core_num());
    context->SetScheduleMode(1);

    OP_LOGD(opName,
            "ExtendConvTranspose Chip52 tiling: eng=%u cores=%u grid=%ux%ux%ux%u "
            "rMT=%u nBlk=%u kTile=%u flags=0x%x l1A=%u l1W=%u qMode=%u shift=%u",
            tilingData.get_engine_id(), tilingData.get_core_num(),
            tilingData.get_g_dim(), tilingData.get_b_dim(), tilingData.get_m_dim(), tilingData.get_n_dim(),
            tilingData.get_rows_per_mtile(), tilingData.get_n_blk(), tilingData.get_k_tile(),
            tilingData.get_flags(), tilingData.get_l1_a_slot_bytes(), tilingData.get_l1_w_total_bytes(),
            tilingData.get_quant_mode(), tilingData.get_fixed_shift_val());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForExtendConvTranspose(gert::TilingParseContext* context)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "platformInfoPtr is null."),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    auto compileInfoPtr = context->GetCompiledInfo<Conv3DBackpropV2CompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context->GetNodeName(), "compileInfo is null."),
                return ge::GRAPH_FAILED);
    PlatformUtil::ParseRuntimePlatformInfo(*compileInfoPtr, context->GetNodeName(), *platformInfoPtr);
    compileInfoPtr->core_num = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->shortSocVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    OP_LOGD(context->GetNodeName(), "ExtendConvTranspose compileInfo core_num=%d npuArch=%d",
            compileInfoPtr->core_num, compileInfoPtr->npuArch);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ExtendConvTranspose)
    .Tiling(ExtendConvTransposeTilingFunc)
    .TilingParse<ExtendConvTransposeCompileInfo>(TilingParseForExtendConvTranspose);

} // namespace Conv
} // namespace NN
} // namespace Ops
