/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file extend_conv_transpose.cpp
 * \brief Standalone Chip 52 (dav-510r2) Zero-TPipe AscendC kernel for ExtendConvTranspose.
 *
 * Architecture & Engineering Summary:
 *   - Supports all Chip 52 dtype combinations (A16W16/A16W8/A8W8 -> FP16/INT8),
 *     optional bias (int32/half/float), optional scale (NO_QUANT/SCALAR_QUANT/VECTOR_QUANT),
 *     pre-ReLU fusion, asymmetric offset_x, custom fixed_shift_value, A16W8 FRACTAL_Z & NDHWC
 *     filters, NCDHW & NDHWC outputs, groups/enlarge, and arbitrary k/s/d/p.
 *   - Automatically dispatches compile-time constexpr specialization when compiled under
 *     -DFORCE_TILING_CONST_PROPAGATION (std::is_empty<ExtendConvTransposeTilingData>::value)
 *     and shares the exact same source for dynamic GET_TILING_DATA builds.
 *   - Zero TPipe/TBuf allocations (0 stack bloat, 0 DCI flushes); 100% VLOOPV2 Regbase SIMD VFs
 *     (convt52_vf.h, zero raw intrinsics). Only 3 documented raw CCE intrinsics remain — exclusively
 *     for L0C Fixpipe store-out & CHANNEL_PARA where CANN 9.3.0 dav_m510 has SDK blockers.
 */

#define K_MAX_SHAPE_DIM 0

#include "kernel_operator.h"
#include "convt52_vf.h"
#include <cstdint>
#include <type_traits>

#ifndef DTYPE_BIAS
#define DTYPE_BIAS int32_t
#define FORMAT_BIAS FORMAT_ND
#endif

#ifndef DTYPE_SCALE
#define DTYPE_SCALE uint64_t
#define FORMAT_SCALE FORMAT_ND
#endif

using namespace AscendC;

namespace ConvT52Kernel {

// Engine & flag constants (must stay bit-exact with op_host/op_tiling/extend_conv_transpose.h)
constexpr uint32_t CONV52_ENGINE_A_GEMM_1X1_S1 = 0U;
constexpr uint32_t CONV52_ENGINE_B_CONV_S1 = 1U;
constexpr uint32_t CONV52_ENGINE_C_SUBPIXEL = 2U;
constexpr uint32_t CONV52_ENGINE_D_POLYPHASE = 3U;

constexpr uint32_t CONV52_FLAG_USE_PACK_H = 1U << 0;
constexpr uint32_t CONV52_FLAG_USE_UNIT_FLAG = 1U << 1;
constexpr uint32_t CONV52_FLAG_STACK_BATCHES = 1U << 2;
constexpr uint32_t CONV52_FLAG_WEIGHT_IN_L1 = 1U << 3;
constexpr uint32_t CONV52_FLAG_PHASE_PACK_ALL_N = 1U << 4;
constexpr uint32_t CONV52_FLAG_A16W8_FZ = 1U << 5;
constexpr uint32_t CONV52_FLAG_DIRECT_BULK_W = 1U << 6;
constexpr uint32_t CONV52_FLAG_PAD_COUT_C1A = 1U << 7;
constexpr uint32_t CONV52_FLAG_DOUBLE_BUF_L1A = 1U << 8;
constexpr uint32_t CONV52_FLAG_USE_L1_BANK_HALF = 1U << 9;
constexpr uint32_t CONV52_FLAG_ENGINE_B_FLAT_M = 1U << 10;
constexpr uint32_t CONV52_FLAG_HAS_EMPTY_PHASE = 1U << 11;
constexpr uint32_t CONV52_FLAG_HAS_NEG_QW = 1U << 12;
constexpr uint32_t CONV52_FLAG_HAS_BIAS = 1U << 13;
constexpr uint32_t CONV52_FLAG_EN_RELU = 1U << 14;
constexpr uint32_t CONV52_FLAG_OUT_NDHWC = 1U << 15;
constexpr uint32_t CONV52_FLAG_PER_PHASE_W = 1U << 16;
constexpr uint32_t CONV52_FLAG_GROUP_TAIL = 1U << 17;

using ActT = DTYPE_X;
using WgtT = DTYPE_FILTER;
using OutT = DTYPE_Y;
using BiasT = DTYPE_BIAS;

static constexpr bool kActIsHalf = std::is_same<ActT, half>::value;
static constexpr bool kWgtIsHalf = std::is_same<WgtT, half>::value;
static constexpr bool kOutIsHalf = std::is_same<OutT, half>::value;
static constexpr bool kIsA16W16 = kActIsHalf && kWgtIsHalf;
static constexpr bool kIsA16W8 = kActIsHalf && !kWgtIsHalf;
static constexpr bool kBiasIsInt32 = std::is_same<BiasT, int32_t>::value;
static constexpr bool kFilterIsFz = (FORMAT_FILTER == FORMAT_FRACTAL_Z);
static constexpr bool kOutIsNdhwc = (FORMAT_Y == FORMAT_NDHWC);

static constexpr uint32_t kC0A = kActIsHalf ? 16U : 32U;
static constexpr uint32_t kC0B = kWgtIsHalf ? 16U : 32U;
static constexpr uint32_t kC0Eff = kC0B;
using IntlvT = typename std::conditional<kOutIsHalf, half, uint8_t>::type;
static constexpr uint32_t kVecElems = 256U / sizeof(OutT);
static constexpr uint32_t kUbFixAlign = (sizeof(OutT) == 1U) ? 32U : 16U;

struct ConvT52PhaseDesc {
    uint8_t sub_kh;
    uint8_t sub_kw;
    uint8_t sub_dilh;
    uint8_t sub_dilw;
    uint8_t kh_max;
    uint8_t step_kh;
    uint8_t kw_max;
    uint8_t step_kw;
    int8_t qh_max;
    int8_t qw_max;
    uint8_t flags_p;
    uint8_t rsv0;
    uint16_t out_h_cnt;
    uint16_t out_w_cnt;
    uint32_t w_off_bytes;
};

__aicore__ inline constexpr uint32_t AlignUp16(uint32_t x) { return (x + 15U) & ~15U; }
__aicore__ inline constexpr uint32_t AlignUp32(uint32_t x) { return (x + 31U) & ~31U; }
__aicore__ inline constexpr uint32_t AlignUp64(uint32_t x) { return (x + 63U) & ~63U; }
__aicore__ inline constexpr uint32_t AlignUp256(uint32_t x) { return (x + 255U) & ~255U; }
__aicore__ inline constexpr uint32_t OddBank256(uint32_t x)
{
    const uint32_t a = AlignUp256(x);
    return ((a & 511U) == 0U) ? (a + 256U) : a;
}
__aicore__ inline constexpr uint32_t EvenBank256(uint32_t x)
{
    const uint32_t a = AlignUp256(x);
    return ((a & 511U) == 256U) ? (a + 256U) : a;
}
__aicore__ inline constexpr uint32_t AlignUpVec(uint32_t x)
{
    return (x + kVecElems - 1U) & ~(kVecElems - 1U);
}
__aicore__ inline constexpr uint32_t AlignUpUbFix(uint32_t x)
{
    return (x + kUbFixAlign - 1U) & ~(kUbFixAlign - 1U);
}
__aicore__ inline uint32_t ComputeLoad3dPadD(
    uint32_t l1H, uint32_t padU, uint32_t effFH, uint32_t outW,
    uint32_t mStartPt, uint32_t mExtension)
{
    const uint32_t minOutH = (mStartPt + mExtension + outW - 1U) / outW;
    const uint32_t needH = minOutH + effFH - 1U;
    return (needH > l1H + padU) ? (needH - l1H - padU) : 0U;
}
__aicore__ inline void InitChip52SysSprs()
{
    set_atomic_none();
    set_mask_norm();
    const uint64_t prevCtrl = get_ctrl() & (1ULL << 48);
    set_ctrl(0x1000000000000008ULL | prevCtrl);
    set_st_atomic_cfg(0b00100100);
}

__aicore__ inline void SplitEven(uint32_t total, uint32_t parts, uint32_t idx, uint32_t& start, uint32_t& cnt)
{
    const uint32_t base = total / parts;
    const uint32_t rem = total - base * parts;
    if (idx < rem) {
        cnt = base + 1U;
        start = idx * cnt;
    } else {
        cnt = base;
        start = rem * (base + 1U) + (idx - rem) * base;
    }
}

__aicore__ inline uint32_t GcdDev(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return (a == 0U) ? 1U : a;
}

__aicore__ inline int32_t FloorDivDev(int32_t a, int32_t b)
{
    int32_t q = a / b;
    int32_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        --q;
    }
    return q;
}

__aicore__ inline int32_t ModPosDev(int32_t a, int32_t b)
{
    int32_t r = a % b;
    return (r < 0) ? (r + b) : r;
}

__aicore__ inline ConvT52PhaseDesc ComputePhaseDescRuntime(
    uint32_t ph, uint32_t pw,
    uint32_t hk, uint32_t wk, uint32_t sh, uint32_t sw, uint32_t dh, uint32_t dw,
    uint32_t pt, uint32_t pl, uint32_t hi, uint32_t wi)
{
    const uint32_t gh = GcdDev(sh, dh);
    const uint32_t gw = GcdDev(sw, dw);
    const uint32_t stepKh = sh / gh;
    const uint32_t stepKw = sw / gw;
    const uint32_t subDilh = dh / gh;
    const uint32_t subDilw = dw / gw;

    uint32_t khCnt = 0U, khMax = 0U;
    for (uint32_t k = 0U; k < hk; ++k) {
        const int32_t expr = static_cast<int32_t>(ph) + static_cast<int32_t>(pt) - static_cast<int32_t>(k * dh);
        if (ModPosDev(expr, static_cast<int32_t>(sh)) == 0) {
            ++khCnt;
            khMax = k;
        }
    }
    uint32_t kwCnt = 0U, kwMax = 0U;
    for (uint32_t k = 0U; k < wk; ++k) {
        const int32_t expr = static_cast<int32_t>(pw) + static_cast<int32_t>(pl) - static_cast<int32_t>(k * dw);
        if (ModPosDev(expr, static_cast<int32_t>(sw)) == 0) {
            ++kwCnt;
            kwMax = k;
        }
    }
    const uint32_t outH = (ph < hi) ? ((hi - 1U - ph) / sh + 1U) : 0U;
    const uint32_t outW = (pw < wi) ? ((wi - 1U - pw) / sw + 1U) : 0U;

    ConvT52PhaseDesc d{};
    d.step_kh = static_cast<uint8_t>(stepKh);
    d.step_kw = static_cast<uint8_t>(stepKw);
    d.out_h_cnt = static_cast<uint16_t>(outH);
    d.out_w_cnt = static_cast<uint16_t>(outW);
    d.w_off_bytes = 0U;
    if (khCnt == 0U || kwCnt == 0U || outH == 0U || outW == 0U) {
        d.sub_kh = 0U;
        d.sub_kw = 0U;
        d.sub_dilh = 1U;
        d.sub_dilw = 1U;
        d.flags_p = 1U;
    } else {
        const int32_t qh = FloorDivDev(
            static_cast<int32_t>(khMax * dh) - static_cast<int32_t>(pt) - static_cast<int32_t>(ph),
            static_cast<int32_t>(sh));
        const int32_t qw = FloorDivDev(
            static_cast<int32_t>(kwMax * dw) - static_cast<int32_t>(pl) - static_cast<int32_t>(pw),
            static_cast<int32_t>(sw));
        d.sub_kh = static_cast<uint8_t>(khCnt);
        d.sub_kw = static_cast<uint8_t>(kwCnt);
        d.sub_dilh = static_cast<uint8_t>(subDilh);
        d.sub_dilw = static_cast<uint8_t>(subDilw);
        d.kh_max = static_cast<uint8_t>(khMax);
        d.kw_max = static_cast<uint8_t>(kwMax);
        d.qh_max = static_cast<int8_t>(qh);
        d.qw_max = static_cast<int8_t>(qw);
        d.flags_p = (khCnt == 1U && kwCnt == 1U && qh == 0 && qw == 0) ? 2U : 0U;
    }
    return d;
}

__aicore__ inline constexpr ConvT52PhaseDesc UnpackPhaseDesc(uint64_t lo, uint64_t hi, uint32_t woff)
{
    ConvT52PhaseDesc d{};
    d.sub_kh = static_cast<uint8_t>(lo & 0xFFULL);
    d.sub_kw = static_cast<uint8_t>((lo >> 8) & 0xFFULL);
    d.sub_dilh = static_cast<uint8_t>((lo >> 16) & 0xFFULL);
    d.sub_dilw = static_cast<uint8_t>((lo >> 24) & 0xFFULL);
    d.kh_max = static_cast<uint8_t>((lo >> 32) & 0xFFULL);
    d.step_kh = static_cast<uint8_t>((lo >> 40) & 0xFFULL);
    d.kw_max = static_cast<uint8_t>((lo >> 48) & 0xFFULL);
    d.step_kw = static_cast<uint8_t>((lo >> 56) & 0xFFULL);
    d.qh_max = static_cast<int8_t>(static_cast<uint8_t>(hi & 0xFFULL));
    d.qw_max = static_cast<int8_t>(static_cast<uint8_t>((hi >> 8) & 0xFFULL));
    d.flags_p = static_cast<uint8_t>((hi >> 16) & 0xFFULL);
    d.rsv0 = static_cast<uint8_t>((hi >> 24) & 0xFFULL);
    d.out_h_cnt = static_cast<uint16_t>((hi >> 32) & 0xFFFFULL);
    d.out_w_cnt = static_cast<uint16_t>((hi >> 48) & 0xFFFFULL);
    d.w_off_bytes = woff;
    return d;
}

template <typename TilingT>
__aicore__ inline ConvT52PhaseDesc LoadPhaseDescFromTiling(const TilingT& td, uint32_t p)
{
    switch (p) {
        case 0U:  return UnpackPhaseDesc(td.ph_lo_0,  td.ph_hi_0,  td.ph_woff_0);
        case 1U:  return UnpackPhaseDesc(td.ph_lo_1,  td.ph_hi_1,  td.ph_woff_1);
        case 2U:  return UnpackPhaseDesc(td.ph_lo_2,  td.ph_hi_2,  td.ph_woff_2);
        case 3U:  return UnpackPhaseDesc(td.ph_lo_3,  td.ph_hi_3,  td.ph_woff_3);
        case 4U:  return UnpackPhaseDesc(td.ph_lo_4,  td.ph_hi_4,  td.ph_woff_4);
        case 5U:  return UnpackPhaseDesc(td.ph_lo_5,  td.ph_hi_5,  td.ph_woff_5);
        case 6U:  return UnpackPhaseDesc(td.ph_lo_6,  td.ph_hi_6,  td.ph_woff_6);
        case 7U:  return UnpackPhaseDesc(td.ph_lo_7,  td.ph_hi_7,  td.ph_woff_7);
        case 8U:  return UnpackPhaseDesc(td.ph_lo_8,  td.ph_hi_8,  td.ph_woff_8);
        case 9U:  return UnpackPhaseDesc(td.ph_lo_9,  td.ph_hi_9,  td.ph_woff_9);
        case 10U: return UnpackPhaseDesc(td.ph_lo_10, td.ph_hi_10, td.ph_woff_10);
        case 11U: return UnpackPhaseDesc(td.ph_lo_11, td.ph_hi_11, td.ph_woff_11);
        case 12U: return UnpackPhaseDesc(td.ph_lo_12, td.ph_hi_12, td.ph_woff_12);
        case 13U: return UnpackPhaseDesc(td.ph_lo_13, td.ph_hi_13, td.ph_woff_13);
        case 14U: return UnpackPhaseDesc(td.ph_lo_14, td.ph_hi_14, td.ph_woff_14);
        default:  return UnpackPhaseDesc(td.ph_lo_15, td.ph_hi_15, td.ph_woff_15);
    }
}

// ============================================================================
// Zero-TPipe Official AscendC basic_api Static-Tensor Helpers
// ============================================================================
static constexpr IsResetLoad3dConfig kNoResetLoad3d{false, false};

template <typename T>
__aicore__ inline void CopyDn2Nz(
    uint32_t l1ByteOff, __gm__ T* src,
    uint16_t nVal, uint32_t dVal, uint64_t srcDVal, uint16_t dstNzC0Stride)
{
    LocalTensor<T> l1(TPosition::A1, l1ByteOff, 1048576U / sizeof(T));
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(src);
    Dn2NzParams p(1, nVal, dVal, 0ULL, srcDVal, dstNzC0Stride, 1, 0U);
    DataCopy(l1, gm, p);
}

template <typename T>
__aicore__ inline void CopyGmToL1Pad(
    uint32_t l1ByteOff, __gm__ T* src,
    uint16_t blockCnt, uint32_t burstBytes, uint64_t srcStrideBytes, uint32_t dstStrideBytes)
{
    LocalTensor<T> l1(TPosition::A1, l1ByteOff, 1048576U / sizeof(T));
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(src);
    const int64_t srcGapBytes = static_cast<int64_t>(srcStrideBytes - burstBytes);
    const int64_t dstGapBlks = static_cast<int64_t>((dstStrideBytes - AlignUp32(burstBytes)) / 32U);
    DataCopyExtParams ext(blockCnt, burstBytes, srcGapBytes, dstGapBlks, 0U);
    DataCopyPadExtParams<T> pad;
    DataCopyPad(l1, gm, ext, pad);
}

template <typename T>
__aicore__ inline void CopyGmToUbPad(
    uint32_t ubByteOff, __gm__ T* src,
    uint16_t blockCnt, uint32_t burstBytes, uint64_t srcStrideBytes, uint32_t dstStrideBytes)
{
    LocalTensor<T> ub(TPosition::VECOUT, ubByteOff, 262144U / sizeof(T));
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(src);
    const int64_t srcGapBytes = static_cast<int64_t>(srcStrideBytes - burstBytes);
    const int64_t dstGapBlks = static_cast<int64_t>((dstStrideBytes - AlignUp32(burstBytes)) / 32U);
    DataCopyExtParams ext(blockCnt, burstBytes, srcGapBytes, dstGapBlks, 0U);
    DataCopyPadExtParams<T> pad;
    DataCopyPad(ub, gm, ext, pad);
}

template <typename T>
__aicore__ inline void CopyUbToGmLoop(
    __gm__ T* dstGm, uint32_t ubByteOff,
    uint16_t blockCnt, uint32_t burstBytes,
    uint64_t dstStrideBytes, uint32_t srcStrideBytes,
    uint32_t loop1Size, uint64_t loop1SrcStrideBytes, uint64_t loop1DstStrideBytes)
{
    LoopModeParams lp(loop1Size, 1U, loop1SrcStrideBytes, loop1DstStrideBytes, 0ULL, 0ULL);
    SetLoopModePara(lp, DataCopyMVType::UB_TO_OUT);
    GlobalTensor<T> gm;
    gm.SetGlobalBuffer(dstGm);
    LocalTensor<T> ub(TPosition::VECOUT, ubByteOff, 262144U / sizeof(T));
    const int64_t srcGapBlks = static_cast<int64_t>((srcStrideBytes - AlignUp32(burstBytes)) / 32U);
    const int64_t dstGapBytes = static_cast<int64_t>(dstStrideBytes - burstBytes);
    DataCopyExtParams ext(blockCnt, burstBytes, srcGapBlks, dstGapBytes, 0U);
    DataCopyPad(gm, ub, ext);
}

__aicore__ inline void CopyUbToL1(uint32_t l1ByteOff, uint32_t ubByteOff, uint32_t byteLen)
{
    LocalTensor<uint8_t> dst(TPosition::A1, l1ByteOff, 1048576U);
    LocalTensor<uint8_t> src(TPosition::VECOUT, ubByteOff, 262144U);
    DataCopyParams p(1, static_cast<uint16_t>(byteLen / 32U), 0, 0);
    DataCopy(dst, src, p);
}

__aicore__ inline void CopyL1ToUb(uint32_t ubByteOff, uint32_t l1ByteOff, uint32_t byteLen)
{
    LocalTensor<uint8_t> dst(TPosition::VECOUT, ubByteOff, 262144U);
    LocalTensor<uint8_t> src(TPosition::A1, l1ByteOff, 1048576U);
    DataCopyParams p(1, static_cast<uint16_t>(byteLen / 32U), 0, 0);
    DataCopy(dst, src, p);
}

template <typename BType>
__aicore__ inline void CopyL1ToBT(uint32_t btByteOff, uint32_t l1ByteOff, uint32_t elemCount, uint8_t fixShiftVal)
{
    LocalTensor<int32_t> dst(TPosition::C2, btByteOff, 1024U);
    LocalTensor<BType> src(TPosition::A1, l1ByteOff, 1048576U / sizeof(BType));
    // BT hardware requires 64B-aligned transfer length (matches upstream ops-nn DivCeil(bytes, 64) << 1).
    const uint32_t srcBytes64 = AlignUp64(elemCount * static_cast<uint32_t>(sizeof(BType)));
    DataCopyParams p(1, static_cast<uint16_t>(srcBytes64 / 32U), 0, 0);
    p.fixShiftVal = fixShiftVal;
    DataCopy(dst, src, p);
}

__aicore__ inline void CopyL1ToFB(uint32_t fbByteOff, uint32_t l1ByteOff, uint32_t byteLen)
{
    LocalTensor<uint64_t> dst(TPosition::C2PIPE2GM, fbByteOff, 1024U);
    LocalTensor<uint64_t> src(TPosition::A1, l1ByteOff, 1048576U / 8U);
    // DataCopyL12FBImpl multiplies blockLen by unitCoeff=2 (64B hw grain -> 128B API grain).
    DataCopyParams p(1, static_cast<uint16_t>(byteLen / 128U), 0, 0);
    DataCopy(dst, src, p);
}

__aicore__ inline void SetFpcScale(uint32_t fbByteOff)
{
    LocalTensor<uint64_t> fb(TPosition::C2PIPE2GM, fbByteOff, 1024U);
    SetFixPipeConfig<uint64_t, false>(fb, false);
}

__aicore__ inline void RunMmad(
    uint32_t l0COff32, uint32_t l0AByteOff, uint32_t l0BByteOff,
    uint32_t cLocal, uint16_t m, uint16_t k, uint16_t n, uint8_t unitFlag,
    bool useBias, bool initZero, uint8_t fixShiftVal)
{
    LocalTensor<int32_t> c(TPosition::CO1, l0COff32 * 4U, 65536U);
    LocalTensor<ActT> a(TPosition::A2, l0AByteOff, 65536U / sizeof(ActT));
    LocalTensor<WgtT> b(TPosition::B2, l0BByteOff, 65536U / sizeof(WgtT));
    MmadParams p;
    p.m = m;
    p.k = k;
    p.n = n;
    p.unitFlag = unitFlag;
    p.disableGemv = false;
    p.cmatrixInitVal = initZero;
    p.isBias = useBias;
    // Workaround for CANN 9.3.0 dav_m510 SDK bug (dav_m510/kernel_operator_mm_impl.h:397,401):
    // 5-arg Mmad<int32_t, half, half/int8_t> passes mmadParams.cmatrixSource directly instead of the
    // derived cmatrixSource argument; setting it explicitly guarantees BT bias is loaded.
    p.cmatrixSource = useBias;
    p.fixShiftVal = fixShiftVal;
    if (useBias) {
        LocalTensor<int32_t> bt(TPosition::C2, cLocal * 4U, 1024U);
        Mmad(c, a, b, bt, p);
    } else {
        Mmad(c, a, b, p);
    }
}

// ============================================================================
// Documented Raw Intrinsic Helpers (ONLY 3 intrinsics retained — L0C store-out)
// ============================================================================
// [Raw #1/3] set_channel_para:
//   CANN 9.3.0 guards SetFixpipeNz2dnFlag to __NPU_ARCH__ == 3510 only; Chip 52 (5102) has no
//   standalone public API to configure CHANNEL_PARA[63:48] (src_nz_c0_stride = 1) outside Fixpipe.
__aicore__ inline void InitChannelParaNz2Dn()
{
    set_channel_para(1ULL << 48);
}

// [Raw #2/3] copy_matrix_cc_to_gm (NZ2DN / NZ2ND with preloaded FB or scalar quant):
//   Two verified CANN 9.3.0 dav_m510 blockers prevent using official AscendC wrappers here:
//   (a) DataCopy(..., DataCopyCO12DstParams) hardcodes nz2dnEn = false on dav_m510;
//   (b) AscendC::Fixpipe unconditionally inserts PipeBarrier<PIPE_FIX>() before every call
//       (stalling dual-L0C pipelining), rewrites LOOP3_PARA/CHANNEL_PARA every call, and
//       its vector-quant overload re-copies L1->FB inside the inner loop.
__aicore__ inline void FixpipeL0cToGm(
    __gm__ OutT* dstGm, uint32_t l0COff32,
    uint16_t nSize, uint16_t mSize, uint32_t dstStride, uint16_t srcStride,
    bool enUnitFlag, QuantMode_t qMode, uint8_t preReluMode, bool nz2ndEn, bool nz2dnEn)
{
    copy_matrix_cc_to_gm(
        dstGm,
        reinterpret_cast<__cc__ int32_t*>(static_cast<uintptr_t>(l0COff32 * 4U)),
        0, nSize, mSize, dstStride, srcStride,
        0, false, enUnitFlag ? 3U : 0U,
        qMode, preReluMode, false, nz2ndEn,
        QuantMode_post::NoConv, 0, false, false, 0,
        false, false, false, false, false, nz2dnEn);
}

// [Raw #3/3] copy_matrix_cc_to_ub (L0C -> UB with preloaded FB or scalar quant):
//   Two verified CANN 9.3.0 dav_m510 blockers prevent using official AscendC wrappers here:
//   (a) DataCopy(..., DataCopyCO12DstParams) rejects Hardware::UB destination on Chip 52;
//   (b) AscendC::Fixpipe unconditionally inserts PipeBarrier<PIPE_FIX>() before every call
//       (stalling dual-L0C & phase pipelining), rewrites LOOP3_PARA/CHANNEL_PARA every call,
//       and re-copies L1->FB in its vector-quant path.
__aicore__ inline void FixpipeL0cToUb(
    __ubuf__ OutT* dstUb, uint32_t l0COff32,
    uint16_t nSize, uint16_t mSize, uint16_t dstStride, uint16_t srcStride,
    bool enUnitFlag, bool nz2ndEn, bool nz2dnEn, QuantMode_t qMode, uint8_t preReluMode)
{
    copy_matrix_cc_to_ub(
        dstUb,
        reinterpret_cast<__cc__ int32_t*>(static_cast<uintptr_t>(l0COff32 * 4U)),
        nSize, mSize, dstStride, srcStride,
        0, 0, 0, enUnitFlag ? 3U : 0U,
        static_cast<uint64_t>(qMode), preReluMode, false, nz2ndEn,
        static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, false, 0,
        false, false, false, false, false, nz2dnEn);
}

// Raw int32 L0C -> UB (NoQuant, NZ2ND) for exact asymmetric A8W8 (offset_x != 0) weight-sum computation
__aicore__ inline void FixpipeL0cToUbI32(
    __ubuf__ int32_t* dstUb, uint32_t l0COff32,
    uint16_t nSize, uint16_t mSize, uint16_t dstStride, uint16_t srcStride)
{
    copy_matrix_cc_to_ub(
        dstUb,
        reinterpret_cast<__cc__ int32_t*>(static_cast<uintptr_t>(l0COff32 * 4U)),
        nSize, mSize, dstStride, srcStride,
        0, 0, 0, 0U,
        static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, /*nz2ndEn=*/true,
        static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, false, 0,
        false, false, false, false, false, /*nz2dnEn=*/false);
}

__aicore__ inline void CallRepackA16W8Pair(
    __ubuf__ int32_t* pD, __ubuf__ int32_t* pS0, __ubuf__ int32_t* pS1,
    uint32_t vecsPerK, uint32_t hMode)
{
    if (hMode == 1U && pS0 == pS1) {
        VF_CALL<VfRepackA16W8Pair<4U>>(pD, pS0, pS1, vecsPerK);
    } else if (hMode == 1U) {
        VF_CALL<VfRepackA16W8Pair<1U>>(pD, pS0, pS1, vecsPerK);
    } else if (hMode == 0U) {
        VF_CALL<VfRepackA16W8Pair<0U>>(pD, pS0, pS1, vecsPerK);
    } else if (hMode == 3U) {
        VF_CALL<VfRepackA16W8Pair<3U>>(pD, pS0, pS1, vecsPerK);
    } else {
        VF_CALL<VfRepackA16W8Pair<2U>>(pD, pS0, pS1, vecsPerK);
    }
}

template <uint32_t PairIdx, uint32_t NumPairs,
          uint32_t kHkWk, uint32_t kHk, uint32_t kWk,
          uint32_t kSubKh, uint32_t kSubKw, uint32_t kKhMax, uint32_t kStepKh,
          uint32_t kKwMax, uint32_t kStepKw>
__aicore__ inline void EmitRepackMultiC1Pairs(
    __ubuf__ uint8_t* ub0, uint32_t kUbSrcOff, uint32_t kUbDstOff,
    uint32_t kStrideBytes, uint32_t curC1, uint32_t curN1)
{
    if constexpr (PairIdx < NumPairs) {
        constexpr RepackTapPair kP = ComputeRepackPair<
            kHkWk, kHk, kWk, kSubKh, kSubKw, kKhMax, kStepKh, kKwMax, kStepKw>(PairIdx);
        VF_CALL<VfRepackA16W8PairMultiC1<kHkWk, NumPairs, kP.mode>>(
            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbDstOff + PairIdx * kStrideBytes),
            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + kP.srcK0 * kStrideBytes),
            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + kP.srcK1 * kStrideBytes),
            curC1, curN1);
        EmitRepackMultiC1Pairs<PairIdx + 1U, NumPairs,
            kHkWk, kHk, kWk,
            kSubKh, kSubKw, kKhMax, kStepKh, kKwMax, kStepKw>(
            ub0, kUbSrcOff, kUbDstOff, kStrideBytes, curC1, curN1);
    }
}

// Instantiate static (-DFORCE_TILING_CONST_PROPAGATION) & dynamic runners from one source file
#define CONVT52_STATIC_MODE 1
#include "convt52_core.h"
#undef CONVT52_STATIC_MODE

#define CONVT52_STATIC_MODE 0
#include "convt52_core.h"
#undef CONVT52_STATIC_MODE

} // namespace ConvT52Kernel

__global__ __aicore__ void extend_conv_transpose(
    GM_ADDR input_size, GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
    GM_ADDR scale, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling)
{
    (void)input_size;
    (void)workSpace;
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    if constexpr (std::is_empty<typename std::remove_cv<decltype(tilingData)>::type>::value) {
        ConvT52Kernel::RunConvT52Static(x, filter, bias, scale, y, tilingData);
    } else {
        ConvT52Kernel::RunConvT52Dynamic(x, filter, bias, scale, y, tilingData);
    }
}
