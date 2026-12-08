/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONVT52_VF_H
#define CONVT52_VF_H

#include "kernel_operator.h"
#include <cstdint>

// Compact Regbase SIMD Vector Functions for Chip 52 (dav-510r2).
// Strictly compliant with:
//   1. AscendC::Reg official basic_api interfaces (LoadAlign/StoreAlign/LoadUnAlign/StoreUnAlign/
//      UnalignRegForLoad/UnalignRegForStore/Scatter/LocalMemBar; zero raw CCE intrinsics).
//   2. Ascend C VLOOPV2 hardware loop admission rules:
//      - ONLY canonical `for (uint16_t i = 0; i < N; ++i)` loops (zero `while`, zero `?:`, zero runtime `if`
//        inside loop bodies, nesting depth <= 3).
//   3. Hardware 2-way interleaved store (StoreDist::DIST_INTLV_B16) for FP16 sW = 2/4 and
//      Reg::Interleave<uint8_t> + StoreDist::DIST_NORM_B8 for INT8 sW = 2/4.

using namespace AscendC;

// Zero 256B-aligned UB region (numVecs * 256 bytes)
__simd_vf__ inline void VfZero256B(__ubuf__ half* dst, const uint32_t numVecs)
{
    const uint16_t nVec16 = static_cast<uint16_t>(numVecs);
    Reg::MaskReg pm = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> vZero;
    Reg::Duplicate<half, half>(vZero, static_cast<half>(0.0f));
    for (uint16_t i = 0; i < nVec16; ++i) {
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + static_cast<uint32_t>(i) * 128U, vZero, pm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fast 256B/c UB-to-UB copy (numVecs * 256 bytes)
__simd_vf__ inline void VfCopy256B(__ubuf__ half* dst, __ubuf__ half* src, const uint32_t numVecs)
{
    const uint16_t nVec16 = static_cast<uint16_t>(numVecs);
    Reg::MaskReg pm = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::RegTensor<half> v;
    for (uint16_t i = 0; i < nVec16; ++i) {
        const uint32_t off = static_cast<uint32_t>(i) * 128U;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v, src + off);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + off, v, pm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fill UB channel blocks [nCh, vecsPerCh * kVecElems] with per-channel scalar values from constBuf[0..nCh)
// Used for EMPTY phases (e.g. S13 k=1 s=2, S23 d=2 s=2) -> ZERO Cube MACs!
template <typename OutT, bool kOutIsHalf>
__simd_vf__ inline void VfFillPerChannel(
    __ubuf__ OutT* dst, __ubuf__ OutT* chConst,
    const uint32_t nCh, const uint32_t vecsPerCh)
{
    constexpr uint32_t kVE = 256U / sizeof(OutT);
    using StoreT = typename std::conditional<kOutIsHalf, half, uint8_t>::type;
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t vecs16 = static_cast<uint16_t>(vecsPerCh);
    const uint32_t chStride = vecsPerCh * kVE;
    Reg::MaskReg pm = Reg::CreateMask<StoreT, Reg::MaskPattern::ALL>();
    __ubuf__ StoreT* dstS = reinterpret_cast<__ubuf__ StoreT*>(dst);
    __ubuf__ StoreT* srcS = reinterpret_cast<__ubuf__ StoreT*>(chConst);
    for (uint16_t c = 0; c < nCh16; ++c) {
        Reg::RegTensor<StoreT> v;
        if constexpr (kOutIsHalf) {
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, srcS + static_cast<uint32_t>(c));
        } else {
            Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_BRC_B8>(v, srcS + static_cast<uint32_t>(c));
        }
        __ubuf__ StoreT* p = dstS + static_cast<uint32_t>(c) * chStride;
        for (uint16_t vi = 0; vi < vecs16; ++vi) {
            if constexpr (kOutIsHalf) {
                Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(p + static_cast<uint32_t>(vi) * kVE, v, pm);
            } else {
                Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_NORM_B8>(p + static_cast<uint32_t>(vi) * kVE, v, pm);
            }
        }
    }
}

// 1-stage horizontal 2-way interleave for sW = 2:
// Interleaves src0[c, 0..ubM) and src1[c, 0..ubM) -> dst[c, 0..2*ubM).
// FP16 uses hardware StoreDist::DIST_INTLV_B16; INT8 uses silicon-proven Reg::Interleave<uint8_t> + 2x DIST_NORM_B8.
template <typename IntlvT, bool kOutIsHalf>
__simd_vf__ inline void VfIntlv2(
    __ubuf__ IntlvT* dst, __ubuf__ IntlvT* src0, __ubuf__ IntlvT* src1,
    const uint32_t nCh, const uint32_t vecsPerCh)
{
    constexpr uint32_t kVE = 256U / sizeof(IntlvT);
    const uint16_t totalVecs16 = static_cast<uint16_t>(nCh * vecsPerCh);
    Reg::MaskReg pm = Reg::CreateMask<IntlvT, Reg::MaskPattern::ALL>();
    Reg::RegTensor<IntlvT> va, vb;
    if constexpr (kOutIsHalf) {
        for (uint16_t i = 0; i < totalVecs16; ++i) {
            const uint32_t sOff = static_cast<uint32_t>(i) * kVE;
            const uint32_t dOff = static_cast<uint32_t>(i) * (2U * kVE);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(va, src0 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(vb, src1 + sOff);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_INTLV_B16>(dst + dOff, va, vb, pm);
        }
    } else {
        Reg::RegTensor<IntlvT> lo, hi;
        for (uint16_t i = 0; i < totalVecs16; ++i) {
            const uint32_t sOff = static_cast<uint32_t>(i) * kVE;
            const uint32_t dOff = static_cast<uint32_t>(i) * (2U * kVE);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(va, src0 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(vb, src1 + sOff);
            Reg::Interleave<IntlvT>(lo, hi, va, vb);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_NORM_B8>(dst + dOff, lo, pm);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_NORM_B8>(dst + dOff + kVE, hi, pm);
        }
    }
}

// 2-stage interleave for sW = 4:
// FP16 uses 2x Reg::Interleave + 2x StoreDist::DIST_INTLV_B16; INT8 uses 4x Reg::Interleave + 4x DIST_NORM_B8.
template <typename IntlvT, bool kOutIsHalf>
__simd_vf__ inline void VfIntlv4(
    __ubuf__ IntlvT* dst, __ubuf__ IntlvT* s0, __ubuf__ IntlvT* s1,
    __ubuf__ IntlvT* s2, __ubuf__ IntlvT* s3,
    const uint32_t nCh, const uint32_t vecsPerCh)
{
    constexpr uint32_t kVE = 256U / sizeof(IntlvT);
    const uint16_t totalVecs16 = static_cast<uint16_t>(nCh * vecsPerCh);
    Reg::MaskReg pm = Reg::CreateMask<IntlvT, Reg::MaskPattern::ALL>();
    Reg::RegTensor<IntlvT> p0, p1, p2, p3, e0, e1, o0, o1;
    if constexpr (kOutIsHalf) {
        for (uint16_t i = 0; i < totalVecs16; ++i) {
            const uint32_t sOff = static_cast<uint32_t>(i) * kVE;
            const uint32_t dOff = static_cast<uint32_t>(i) * (4U * kVE);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p0, s0 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p1, s1 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p2, s2 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p3, s3 + sOff);
            Reg::Interleave<IntlvT>(e0, e1, p0, p2);
            Reg::Interleave<IntlvT>(o0, o1, p1, p3);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_INTLV_B16>(dst + dOff, e0, o0, pm);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_INTLV_B16>(dst + dOff + 2U * kVE, e1, o1, pm);
        }
    } else {
        Reg::RegTensor<IntlvT> r0, r1, r2, r3;
        for (uint16_t i = 0; i < totalVecs16; ++i) {
            const uint32_t sOff = static_cast<uint32_t>(i) * kVE;
            const uint32_t dOff = static_cast<uint32_t>(i) * (4U * kVE);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p0, s0 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p1, s1 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p2, s2 + sOff);
            Reg::LoadAlign<IntlvT, Reg::LoadDist::DIST_NORM>(p3, s3 + sOff);
            Reg::Interleave<IntlvT>(e0, e1, p0, p2);
            Reg::Interleave<IntlvT>(o0, o1, p1, p3);
            Reg::Interleave<IntlvT>(r0, r1, e0, o0);
            Reg::Interleave<IntlvT>(r2, r3, e1, o1);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_NORM_B8>(dst + dOff, r0, pm);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_NORM_B8>(dst + dOff + kVE, r1, pm);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_NORM_B8>(dst + dOff + 2U * kVE, r2, pm);
            Reg::StoreAlign<IntlvT, Reg::StoreDist::DIST_NORM_B8>(dst + dOff + 3U * kVE, r3, pm);
        }
    }
}

// 3-way interleave for sW = 3 via GSU Reg::Scatter (128 elems/iter, ~1.8x faster than VSELR SLIDE!)
template <typename IntlvT, bool kOutIsHalf>
__simd_vf__ inline void VfIntlv3(
    __ubuf__ IntlvT* dst, __ubuf__ IntlvT* s0, __ubuf__ IntlvT* s1, __ubuf__ IntlvT* s2,
    const uint32_t nCh, const uint32_t chunks128PerCh, const uint32_t srcChElems, const uint32_t dstChElems)
{
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t chunks16 = static_cast<uint16_t>(chunks128PerCh);
    Reg::MaskReg pm16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int16_t> rI;
    Reg::Arange<int16_t>(rI, static_cast<int16_t>(0));
    Reg::RegTensor<uint16_t>& rU16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(rI);
    Reg::RegTensor<uint16_t> off0, off1, off2;
    Reg::Muls(off0, rU16, static_cast<uint16_t>(3), pm16);
    Reg::Adds(off1, off0, static_cast<uint16_t>(1), pm16);
    Reg::Adds(off2, off0, static_cast<uint16_t>(2), pm16);
    for (uint16_t c = 0; c < nCh16; ++c) {
        const uint32_t sChOff = static_cast<uint32_t>(c) * srcChElems;
        const uint32_t dChOff = static_cast<uint32_t>(c) * dstChElems;
        for (uint16_t bi = 0; bi < chunks16; ++bi) {
            const uint32_t sOff = sChOff + static_cast<uint32_t>(bi) * 128U;
            const uint32_t dOff = dChOff + static_cast<uint32_t>(bi) * 384U;
            if constexpr (kOutIsHalf) {
                Reg::RegTensor<half> v0, v1, v2;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v0, s0 + sOff);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v1, s1 + sOff);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v2, s2 + sOff);
                Reg::Scatter<half, uint16_t>(dst + dOff, v0, off0, pm16);
                Reg::Scatter<half, uint16_t>(dst + dOff, v1, off1, pm16);
                Reg::Scatter<half, uint16_t>(dst + dOff, v2, off2, pm16);
            } else {
                Reg::RegTensor<uint8_t> v0, v1, v2;
                Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK_B8>(v0, s0 + sOff);
                Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK_B8>(v1, s1 + sOff);
                Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK_B8>(v2, s2 + sOff);
                Reg::Scatter<uint8_t, uint16_t>(dst + dOff, v0, off0, pm16);
                Reg::Scatter<uint8_t, uint16_t>(dst + dOff, v1, off1, pm16);
                Reg::Scatter<uint8_t, uint16_t>(dst + dOff, v2, off2, pm16);
            }
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Helper: copy one long unaligned row using pure uint16_t VLOOPV2 + optional constexpr tail (zero while/branch!)
template <typename IntlvT, bool kHasTail>
__simd_callee__ inline void CopyLongRowUnAlign(
    __ubuf__ IntlvT*& pd, Reg::UnalignRegForStore& us,
    __ubuf__ IntlvT*& ps, Reg::UnalignRegForLoad& ul,
    Reg::RegTensor<IntlvT>& v, const uint16_t nFull16, const uint32_t tailElems)
{
    constexpr uint32_t kVE = 256U / sizeof(IntlvT);
    for (uint16_t k = 0; k < nFull16; ++k) {
        Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v, ul, ps, kVE);
        Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v, us, kVE);
    }
    if constexpr (kHasTail) {
        Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v, ul, ps, tailElems);
        Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v, us, tailElems);
    }
}

// Fast H-row packing for sH = 1 (2x load-ahead unroll hides 4c VLDAS RAW stalls; 100% VLOOPV2-clean!)
template <typename IntlvT, bool kLongRow = false, bool kHasTail = false, bool kOddRows = false>
__simd_vf__ inline void VfPackH1(
    __ubuf__ IntlvT* dstBase, __ubuf__ IntlvT* srcRh0,
    const uint32_t nCh, const uint32_t curRows, const uint32_t rowElems,
    const uint32_t srcRowStride, const uint32_t srcChElems, const uint32_t dstChElems)
{
    constexpr uint32_t kVE = 256U / sizeof(IntlvT);
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t curRows16 = static_cast<uint16_t>(curRows);
    const uint16_t rowPairs16 = static_cast<uint16_t>(curRows >> 1);
    const uint16_t nFull16 = static_cast<uint16_t>(rowElems / kVE);
    const uint32_t tailElems = rowElems - static_cast<uint32_t>(nFull16) * kVE;
    Reg::RegTensor<IntlvT> v0, v1;
    Reg::UnalignRegForLoad ul0, ul1;
    Reg::UnalignRegForStore us;
    for (uint16_t c = 0; c < nCh16; ++c) {
        __ubuf__ IntlvT* p0B = srcRh0 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* pd = dstBase + static_cast<uint32_t>(c) * dstChElems;
        if constexpr (!kLongRow) {
            for (uint16_t rp = 0; rp < rowPairs16; ++rp) {
                const uint32_t r2 = static_cast<uint32_t>(rp) * 2U;
                __ubuf__ IntlvT* pa = p0B + r2 * srcRowStride;
                __ubuf__ IntlvT* pb = pa + srcRowStride;
                Reg::LoadUnAlignPre(ul0, pa);
                Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, pa, rowElems);
                Reg::LoadUnAlignPre(ul1, pb);
                Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, ul1, pb, rowElems);
                Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, rowElems);
            }
            if constexpr (kOddRows) {
                __ubuf__ IntlvT* pa = p0B + static_cast<uint32_t>(rowPairs16 * 2U) * srcRowStride;
                Reg::LoadUnAlignPre(ul0, pa);
                Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, pa, rowElems);
                Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
            }
        } else {
            for (uint16_t r = 0; r < curRows16; ++r) {
                __ubuf__ IntlvT* p0 = p0B + static_cast<uint32_t>(r) * srcRowStride;
                Reg::LoadUnAlignPre(ul0, p0);
                CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, ul0, v0, nFull16, tailElems);
            }
        }
        Reg::StoreUnAlignPost<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
    }
}

// Optimized H-row packing for sH = 2:
// kDropLast & kSingleFull (256B < rowBytes <= 512B) are compile-time -> 0 branches, 0 inner VLOOP, 0 RAW stalls!
template <typename IntlvT, bool kContig, bool kLongRow = false, bool kHasTail = false, bool kDropLast = false, bool kSingleFull = false>
__simd_vf__ inline void VfPackH2(
    __ubuf__ IntlvT* dstBase, __ubuf__ IntlvT* srcRh0, __ubuf__ IntlvT* srcRh1,
    const uint32_t nCh, const uint32_t curRows, const uint32_t rowElems,
    const uint32_t srcRowStride, const uint32_t srcChElems, const uint32_t dstChElems)
{
    constexpr uint32_t kVE = 256U / sizeof(IntlvT);
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t fullPairs16 = static_cast<uint16_t>(kDropLast ? (curRows - 1U) : curRows);
    const uint16_t nFull16 = static_cast<uint16_t>(rowElems / kVE);
    const uint32_t tailElems = rowElems - static_cast<uint32_t>(nFull16) * kVE;
    Reg::RegTensor<IntlvT> v0, v1, v2, v3;
    Reg::UnalignRegForLoad ul0, ul1;
    Reg::UnalignRegForStore us;
    for (uint16_t c = 0; c < nCh16; ++c) {
        __ubuf__ IntlvT* p0Base = srcRh0 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* p1Base = srcRh1 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* pd = dstBase + static_cast<uint32_t>(c) * dstChElems;
        if constexpr (kContig) {
            __ubuf__ IntlvT* p0 = p0Base;
            __ubuf__ IntlvT* p1 = p1Base;
            Reg::LoadUnAlignPre(ul0, p0);
            Reg::LoadUnAlignPre(ul1, p1);
            for (uint16_t r = 0; r < fullPairs16; ++r) {
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, rowElems);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, ul1, p1, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, rowElems);
                } else if constexpr (kSingleFull && kHasTail) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, kVE);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, ul0, p0, tailElems);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v2, ul1, p1, kVE);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v3, ul1, p1, tailElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, kVE);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, tailElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v2, us, kVE);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v3, us, tailElems);
                } else {
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, ul0, v0, nFull16, tailElems);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p1, ul1, v1, nFull16, tailElems);
                }
            }
            if constexpr (kDropLast) {
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                } else if constexpr (kSingleFull && kHasTail) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, kVE);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, ul0, p0, tailElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, kVE);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, tailElems);
                } else {
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, ul0, v0, nFull16, tailElems);
                }
            }
        } else {
            for (uint16_t r = 0; r < fullPairs16; ++r) {
                __ubuf__ IntlvT* p0 = p0Base + static_cast<uint32_t>(r) * srcRowStride;
                __ubuf__ IntlvT* p1 = p1Base + static_cast<uint32_t>(r) * srcRowStride;
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlignPre(ul0, p0);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, rowElems);
                    Reg::LoadUnAlignPre(ul1, p1);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, ul1, p1, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, rowElems);
                } else if constexpr (kSingleFull && kHasTail) {
                    Reg::LoadUnAlignPre(ul0, p0);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, kVE);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, ul0, p0, tailElems);
                    Reg::LoadUnAlignPre(ul1, p1);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v2, ul1, p1, kVE);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v3, ul1, p1, tailElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, kVE);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, tailElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v2, us, kVE);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v3, us, tailElems);
                } else {
                    Reg::LoadUnAlignPre(ul0, p0);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, ul0, v0, nFull16, tailElems);
                    Reg::LoadUnAlignPre(ul1, p1);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p1, ul1, v1, nFull16, tailElems);
                }
            }
            if constexpr (kDropLast) {
                __ubuf__ IntlvT* p0 = p0Base + static_cast<uint32_t>(fullPairs16) * srcRowStride;
                Reg::LoadUnAlignPre(ul0, p0);
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                } else if constexpr (kSingleFull && kHasTail) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, ul0, p0, kVE);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, ul0, p0, tailElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, kVE);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, tailElems);
                } else {
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, ul0, v0, nFull16, tailElems);
                }
            }
        }
        Reg::StoreUnAlignPost<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
    }
}

template <typename IntlvT, bool kContig, bool kLongRow = false, bool kHasTail = false>
__simd_vf__ inline void VfPackH3(
    __ubuf__ IntlvT* dstBase, __ubuf__ IntlvT* s0, __ubuf__ IntlvT* s1, __ubuf__ IntlvT* s2,
    const uint32_t nCh, const uint32_t curRows, const uint32_t rowElems,
    const uint32_t srcRowStride, const uint32_t srcChElems, const uint32_t dstChElems)
{
    constexpr uint32_t kVE = 256U / sizeof(IntlvT);
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t curRows16 = static_cast<uint16_t>(curRows);
    const uint16_t nFull16 = static_cast<uint16_t>(rowElems / kVE);
    const uint32_t tailElems = rowElems - static_cast<uint32_t>(nFull16) * kVE;
    Reg::RegTensor<IntlvT> v0, v1, v2;
    Reg::UnalignRegForLoad u0, u1, u2;
    Reg::UnalignRegForStore us;
    for (uint16_t c = 0; c < nCh16; ++c) {
        __ubuf__ IntlvT* p0B = s0 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* p1B = s1 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* p2B = s2 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* pd = dstBase + static_cast<uint32_t>(c) * dstChElems;
        if constexpr (kContig) {
            __ubuf__ IntlvT* p0 = p0B;
            __ubuf__ IntlvT* p1 = p1B;
            __ubuf__ IntlvT* p2 = p2B;
            Reg::LoadUnAlignPre(u0, p0);
            Reg::LoadUnAlignPre(u1, p1);
            Reg::LoadUnAlignPre(u2, p2);
            for (uint16_t r = 0; r < curRows16; ++r) {
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, u0, p0, rowElems);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, u1, p1, rowElems);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v2, u2, p2, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v2, us, rowElems);
                } else {
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, u0, v0, nFull16, tailElems);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p1, u1, v1, nFull16, tailElems);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p2, u2, v2, nFull16, tailElems);
                }
            }
        } else {
            for (uint16_t r = 0; r < curRows16; ++r) {
                __ubuf__ IntlvT* p0 = p0B + static_cast<uint32_t>(r) * srcRowStride;
                __ubuf__ IntlvT* p1 = p1B + static_cast<uint32_t>(r) * srcRowStride;
                __ubuf__ IntlvT* p2 = p2B + static_cast<uint32_t>(r) * srcRowStride;
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlignPre(u0, p0);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, u0, p0, rowElems);
                    Reg::LoadUnAlignPre(u1, p1);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, u1, p1, rowElems);
                    Reg::LoadUnAlignPre(u2, p2);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v2, u2, p2, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v2, us, rowElems);
                } else {
                    Reg::LoadUnAlignPre(u0, p0);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, u0, v0, nFull16, tailElems);
                    Reg::LoadUnAlignPre(u1, p1);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p1, u1, v1, nFull16, tailElems);
                    Reg::LoadUnAlignPre(u2, p2);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p2, u2, v2, nFull16, tailElems);
                }
            }
        }
        Reg::StoreUnAlignPost<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
    }
}

template <typename IntlvT, bool kContig, bool kLongRow = false, bool kHasTail = false>
__simd_vf__ inline void VfPackH4(
    __ubuf__ IntlvT* dstBase, __ubuf__ IntlvT* s0, __ubuf__ IntlvT* s1,
    __ubuf__ IntlvT* s2, __ubuf__ IntlvT* s3,
    const uint32_t nCh, const uint32_t curRows, const uint32_t rowElems,
    const uint32_t srcRowStride, const uint32_t srcChElems, const uint32_t dstChElems)
{
    constexpr uint32_t kVE = 256U / sizeof(IntlvT);
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t curRows16 = static_cast<uint16_t>(curRows);
    const uint16_t nFull16 = static_cast<uint16_t>(rowElems / kVE);
    const uint32_t tailElems = rowElems - static_cast<uint32_t>(nFull16) * kVE;
    Reg::RegTensor<IntlvT> v0, v1, v2, v3;
    Reg::UnalignRegForLoad u0, u1, u2, u3;
    Reg::UnalignRegForStore us;
    for (uint16_t c = 0; c < nCh16; ++c) {
        __ubuf__ IntlvT* p0B = s0 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* p1B = s1 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* p2B = s2 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* p3B = s3 + static_cast<uint32_t>(c) * srcChElems;
        __ubuf__ IntlvT* pd = dstBase + static_cast<uint32_t>(c) * dstChElems;
        if constexpr (kContig) {
            __ubuf__ IntlvT* p0 = p0B;
            __ubuf__ IntlvT* p1 = p1B;
            __ubuf__ IntlvT* p2 = p2B;
            __ubuf__ IntlvT* p3 = p3B;
            Reg::LoadUnAlignPre(u0, p0);
            Reg::LoadUnAlignPre(u1, p1);
            Reg::LoadUnAlignPre(u2, p2);
            Reg::LoadUnAlignPre(u3, p3);
            for (uint16_t r = 0; r < curRows16; ++r) {
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, u0, p0, rowElems);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, u1, p1, rowElems);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v2, u2, p2, rowElems);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v3, u3, p3, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v2, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v3, us, rowElems);
                } else {
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, u0, v0, nFull16, tailElems);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p1, u1, v1, nFull16, tailElems);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p2, u2, v2, nFull16, tailElems);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p3, u3, v3, nFull16, tailElems);
                }
            }
        } else {
            for (uint16_t r = 0; r < curRows16; ++r) {
                __ubuf__ IntlvT* p0 = p0B + static_cast<uint32_t>(r) * srcRowStride;
                __ubuf__ IntlvT* p1 = p1B + static_cast<uint32_t>(r) * srcRowStride;
                __ubuf__ IntlvT* p2 = p2B + static_cast<uint32_t>(r) * srcRowStride;
                __ubuf__ IntlvT* p3 = p3B + static_cast<uint32_t>(r) * srcRowStride;
                if constexpr (!kLongRow) {
                    Reg::LoadUnAlignPre(u0, p0);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v0, u0, p0, rowElems);
                    Reg::LoadUnAlignPre(u1, p1);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v1, u1, p1, rowElems);
                    Reg::LoadUnAlignPre(u2, p2);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v2, u2, p2, rowElems);
                    Reg::LoadUnAlignPre(u3, p3);
                    Reg::LoadUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(v3, u3, p3, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v0, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v1, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v2, us, rowElems);
                    Reg::StoreUnAlign<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v3, us, rowElems);
                } else {
                    Reg::LoadUnAlignPre(u0, p0);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p0, u0, v0, nFull16, tailElems);
                    Reg::LoadUnAlignPre(u1, p1);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p1, u1, v1, nFull16, tailElems);
                    Reg::LoadUnAlignPre(u2, p2);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p2, u2, v2, nFull16, tailElems);
                    Reg::LoadUnAlignPre(u3, p3);
                    CopyLongRowUnAlign<IntlvT, kHasTail>(pd, us, p3, u3, v3, nFull16, tailElems);
                }
            }
        }
        Reg::StoreUnAlignPost<IntlvT, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
    }
}

// Generic 32B-multiple aligned H-row packing for sH = 2/3/4 (handles ANY 32B-aligned row width!)
// ZERO VLDAS / VSTAI / UST0 hazards! Pure aligned LoadAlign + predicated StoreAlign + 100% VLOOPV2!
template <uint32_t kRowU32, bool kDropLast = false>
__simd_vf__ inline void VfPackH2Align(
    __ubuf__ uint32_t* dstBase, __ubuf__ uint32_t* srcRh0, __ubuf__ uint32_t* srcRh1,
    const uint32_t nCh, const uint32_t curRows, const uint32_t srcRowU32,
    const uint32_t srcChU32, const uint32_t dstChU32)
{
    constexpr uint32_t kFull = kRowU32 / 64U;
    constexpr uint32_t kRem  = kRowU32 & 63U;
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t curRows16 = static_cast<uint16_t>(curRows);
    const uint16_t fullPairs16 = static_cast<uint16_t>(kDropLast ? (curRows - 1U) : curRows);
    Reg::RegTensor<uint32_t> v0, v1;

    if constexpr (kRowU32 == 8U || kRowU32 == 16U || kRowU32 == 32U || kRowU32 == 64U) {
        constexpr Reg::MaskPattern kPat = (kRowU32 == 8U)  ? Reg::MaskPattern::VL8  :
                                          (kRowU32 == 16U) ? Reg::MaskPattern::VL16 :
                                          (kRowU32 == 32U) ? Reg::MaskPattern::VL32 :
                                                             Reg::MaskPattern::ALL;
        Reg::MaskReg pmRow = Reg::CreateMask<uint32_t, kPat>();
        for (uint16_t c = 0; c < nCh16; ++c) {
            __ubuf__ uint32_t* p0 = srcRh0 + static_cast<uint32_t>(c) * srcChU32;
            __ubuf__ uint32_t* p1 = srcRh1 + static_cast<uint32_t>(c) * srcChU32;
            __ubuf__ uint32_t* pd = dstBase + static_cast<uint32_t>(c) * dstChU32;
            for (uint16_t r = 0; r < fullPairs16; ++r) {
                const uint32_t r32 = static_cast<uint32_t>(r);
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, p0 + r32 * srcRowU32);
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v1, p1 + r32 * srcRowU32);
                Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (2U * r32) * kRowU32, v0, pmRow);
                Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (2U * r32 + 1U) * kRowU32, v1, pmRow);
            }
            if constexpr (kDropLast) {
                const uint32_t fp32 = static_cast<uint32_t>(fullPairs16);
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, p0 + fp32 * srcRowU32);
                Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (2U * fp32) * kRowU32, v0, pmRow);
            }
        }
    } else {
        Reg::MaskReg pmAll = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg pm32  = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL32>();
        Reg::MaskReg pm16  = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL16>();
        Reg::MaskReg pm8   = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL8>();
        Reg::RegTensor<uint32_t> vr0, vr1, vr2, vr3;
        auto copyOneRow = [&](__ubuf__ uint32_t* d, __ubuf__ uint32_t* s) __aicore__ {
            // Load-ahead across multi-chunk wide rows (eliminates 4-cycle VLD->VST RAW stalls!)
            constexpr uint32_t kOffR32 = kFull * 64U;
            constexpr uint32_t kOffR16 = kOffR32 + ((kRem & 32U) ? 32U : 0U);
            constexpr uint32_t kOffR8  = kOffR16 + ((kRem & 16U) ? 16U : 0U);
            if constexpr (kFull <= 2U) {
                if constexpr (kFull >= 1U) Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(vr0, s);
                if constexpr (kFull >= 2U) Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(vr1, s + 64U);
                if constexpr ((kRem & 32U) != 0U) Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(vr2, s + kOffR32);
                if constexpr ((kRem & 16U) != 0U) Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(vr3, s + kOffR16);
                if constexpr (kFull >= 1U) Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d, vr0, pmAll);
                if constexpr (kFull >= 2U) Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + 64U, vr1, pmAll);
                if constexpr ((kRem & 32U) != 0U) Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + kOffR32, vr2, pm32);
                if constexpr ((kRem & 16U) != 0U) Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + kOffR16, vr3, pm16);
                if constexpr ((kRem & 8U) != 0U) {
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, s + kOffR8);
                    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + kOffR8, v0, pm8);
                }
            } else {
                uint32_t off = 0U;
                #pragma unroll
                for (uint16_t k = 0; k < static_cast<uint16_t>(kFull); ++k) {
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, s + off);
                    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + off, v0, pmAll);
                    off += 64U;
                }
                if constexpr ((kRem & 32U) != 0U) {
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, s + off);
                    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + off, v0, pm32);
                    off += 32U;
                }
                if constexpr ((kRem & 16U) != 0U) {
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, s + off);
                    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + off, v0, pm16);
                    off += 16U;
                }
                if constexpr ((kRem & 8U) != 0U) {
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, s + off);
                    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(d + off, v0, pm8);
                }
            }
        };
        // Split even (rh=0) and odd (rh=1) row passes to halve AuxScalar pointer regs (avoids S88!)
        for (uint16_t c = 0; c < nCh16; ++c) {
            __ubuf__ uint32_t* p0 = srcRh0 + static_cast<uint32_t>(c) * srcChU32;
            __ubuf__ uint32_t* p1 = srcRh1 + static_cast<uint32_t>(c) * srcChU32;
            __ubuf__ uint32_t* pd = dstBase + static_cast<uint32_t>(c) * dstChU32;
            for (uint16_t r = 0; r < curRows16; ++r) {
                const uint32_t r32 = static_cast<uint32_t>(r);
                copyOneRow(pd + (2U * r32) * kRowU32, p0 + r32 * srcRowU32);
            }
            for (uint16_t r = 0; r < fullPairs16; ++r) {
                const uint32_t r32 = static_cast<uint32_t>(r);
                copyOneRow(pd + (2U * r32 + 1U) * kRowU32, p1 + r32 * srcRowU32);
            }
        }
    }
}

template <uint32_t kRowU32>
__simd_vf__ inline void VfPackH3Align(
    __ubuf__ uint32_t* dstBase, __ubuf__ uint32_t* s0, __ubuf__ uint32_t* s1, __ubuf__ uint32_t* s2,
    const uint32_t nCh, const uint32_t curRows, const uint32_t srcRowU32,
    const uint32_t srcChU32, const uint32_t dstChU32)
{
    constexpr Reg::MaskPattern kPat = (kRowU32 == 8U)  ? Reg::MaskPattern::VL8  :
                                      (kRowU32 == 16U) ? Reg::MaskPattern::VL16 :
                                      (kRowU32 == 32U) ? Reg::MaskPattern::VL32 :
                                                         Reg::MaskPattern::ALL;
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t curRows16 = static_cast<uint16_t>(curRows);
    Reg::MaskReg pmRow = Reg::CreateMask<uint32_t, kPat>();
    Reg::RegTensor<uint32_t> v0, v1, v2;
    for (uint16_t c = 0; c < nCh16; ++c) {
        __ubuf__ uint32_t* p0 = s0 + static_cast<uint32_t>(c) * srcChU32;
        __ubuf__ uint32_t* p1 = s1 + static_cast<uint32_t>(c) * srcChU32;
        __ubuf__ uint32_t* p2 = s2 + static_cast<uint32_t>(c) * srcChU32;
        __ubuf__ uint32_t* pd = dstBase + static_cast<uint32_t>(c) * dstChU32;
        for (uint16_t r = 0; r < curRows16; ++r) {
            const uint32_t r32 = static_cast<uint32_t>(r);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, p0 + r32 * srcRowU32);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v1, p1 + r32 * srcRowU32);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v2, p2 + r32 * srcRowU32);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (3U * r32) * kRowU32, v0, pmRow);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (3U * r32 + 1U) * kRowU32, v1, pmRow);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (3U * r32 + 2U) * kRowU32, v2, pmRow);
        }
    }
}

template <uint32_t kRowU32>
__simd_vf__ inline void VfPackH4Align(
    __ubuf__ uint32_t* dstBase, __ubuf__ uint32_t* s0, __ubuf__ uint32_t* s1,
    __ubuf__ uint32_t* s2, __ubuf__ uint32_t* s3,
    const uint32_t nCh, const uint32_t curRows, const uint32_t srcRowU32,
    const uint32_t srcChU32, const uint32_t dstChU32)
{
    constexpr Reg::MaskPattern kPat = (kRowU32 == 8U)  ? Reg::MaskPattern::VL8  :
                                      (kRowU32 == 16U) ? Reg::MaskPattern::VL16 :
                                      (kRowU32 == 32U) ? Reg::MaskPattern::VL32 :
                                                         Reg::MaskPattern::ALL;
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t curRows16 = static_cast<uint16_t>(curRows);
    Reg::MaskReg pmRow = Reg::CreateMask<uint32_t, kPat>();
    Reg::RegTensor<uint32_t> v0, v1, v2, v3;
    for (uint16_t c = 0; c < nCh16; ++c) {
        __ubuf__ uint32_t* p0 = s0 + static_cast<uint32_t>(c) * srcChU32;
        __ubuf__ uint32_t* p1 = s1 + static_cast<uint32_t>(c) * srcChU32;
        __ubuf__ uint32_t* p2 = s2 + static_cast<uint32_t>(c) * srcChU32;
        __ubuf__ uint32_t* p3 = s3 + static_cast<uint32_t>(c) * srcChU32;
        __ubuf__ uint32_t* pd = dstBase + static_cast<uint32_t>(c) * dstChU32;
        for (uint16_t r = 0; r < curRows16; ++r) {
            const uint32_t r32 = static_cast<uint32_t>(r);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, p0 + r32 * srcRowU32);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v1, p1 + r32 * srcRowU32);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v2, p2 + r32 * srcRowU32);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v3, p3 + r32 * srcRowU32);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (4U * r32) * kRowU32, v0, pmRow);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (4U * r32 + 1U) * kRowU32, v1, pmRow);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (4U * r32 + 2U) * kRowU32, v2, pmRow);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + (4U * r32 + 3U) * kRowU32, v3, pmRow);
        }
    }
}

// ============================================================================
// Compact Fractal Row/Block Copy Helpers for Small-Cin Phase-Packed N-Fusion
// (Polyphase-Native Fractal -> N-packed L1; unified across A16W16 / A16W8 / A8W8)
// ============================================================================
// Copy curC1 full 512B fractals (16 rows x 32B = 2 x 256B aligned vectors each).
__simd_vf__ inline void VfCopyFractals512B(
    __ubuf__ uint32_t* pDst, __ubuf__ uint32_t* pSrc,
    const uint32_t curC1, const uint32_t dstC1StepU32, const uint32_t srcC1StepU32)
{
    const uint16_t curC1_16 = static_cast<uint16_t>(curC1);
    Reg::MaskReg pmAll = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> v0, v1;
    for (uint16_t c1 = 0; c1 < curC1_16; ++c1) {
        __ubuf__ uint32_t* ps = pSrc + static_cast<uint32_t>(c1) * srcC1StepU32;
        __ubuf__ uint32_t* pd = pDst + static_cast<uint32_t>(c1) * dstC1StepU32;
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v0, ps);
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v1, ps + 64U);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd, v0, pmAll);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pd + 64U, v1, pmAll);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Copy 8/4/2/1 contiguous 32B fractal rows across curC1 outer blocks via 100% VLOOPV2-clean masked VLD/VST.
// Zero runtime branches inside the VF loop -> compiles to a 2-instruction hardware VLOOPV2 (VLD + VST).
template <Reg::MaskPattern kPat>
__simd_vf__ inline void VfCopyRowsMask32B(
    __ubuf__ uint32_t* pDst, __ubuf__ uint32_t* pSrc,
    const uint32_t curC1, const uint32_t dstC1StepU32, const uint32_t srcC1StepU32)
{
    const uint16_t curC1_16 = static_cast<uint16_t>(curC1);
    Reg::MaskReg pm = Reg::CreateMask<uint32_t, kPat>();
    Reg::RegTensor<uint32_t> v;
    for (uint16_t c1 = 0; c1 < curC1_16; ++c1) {
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_NORM>(v, pSrc + static_cast<uint32_t>(c1) * srcC1StepU32);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_NORM_B32>(pDst + static_cast<uint32_t>(c1) * dstC1StepU32, v, pm);
    }
}

// Copy nRows (1..16) 16B A16W8 half-blocks (4 x uint32_t per 32B fractal row) across curC1B pairs.
// Used for Engine D A16W8 phasePackAllN with bounding-box holes where src/dst half parities differ.
__simd_vf__ inline void VfCopyA16W8HalfBlock16B(
    __ubuf__ uint32_t* pDst, __ubuf__ uint32_t* pSrc,
    const uint32_t curC1B, const uint32_t nRows,
    const uint32_t dstC1StepU32, const uint32_t srcC1StepU32)
{
    const uint16_t curC1_16 = static_cast<uint16_t>(curC1B);
    const uint16_t nRows16 = static_cast<uint16_t>(nRows);
    Reg::RegTensor<uint32_t> v;
    Reg::UnalignRegForLoad ul;
    Reg::UnalignRegForStore us;
    for (uint16_t c1 = 0; c1 < curC1_16; ++c1) {
        __ubuf__ uint32_t* psB = pSrc + static_cast<uint32_t>(c1) * srcC1StepU32;
        __ubuf__ uint32_t* pdB = pDst + static_cast<uint32_t>(c1) * dstC1StepU32;
        for (uint16_t r = 0; r < nRows16; ++r) {
            __ubuf__ uint32_t* ps = psB + static_cast<uint32_t>(r) * 8U;
            __ubuf__ uint32_t* pd = pdB + static_cast<uint32_t>(r) * 8U;
            Reg::LoadUnAlignPre(ul, ps);
            Reg::LoadUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(v, ul, ps, 4U);
            Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v, us, 4U);
            Reg::StoreUnAlignPost<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Replicate small-Cin bias (int32) or scale (uint64) across nPhases into packed N-dim (Phase-Packed N-Fusion)
__simd_vf__ inline void VfReplicateU32(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src,
    const uint32_t elemsPerPhase, const uint32_t nPhases)
{
    const uint16_t nPh16 = static_cast<uint16_t>(nPhases);
    Reg::RegTensor<uint32_t> v;
    Reg::UnalignRegForLoad ul;
    Reg::UnalignRegForStore us;
    __ubuf__ uint32_t* pd = dst;
    for (uint16_t p = 0; p < nPh16; ++p) {
        __ubuf__ uint32_t* ps = src;
        Reg::LoadUnAlignPre(ul, ps);
        Reg::LoadUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(v, ul, ps, elemsPerPhase);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v, us, elemsPerPhase);
    }
    Reg::StoreUnAlignPost<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}


// Replicate small-Cin FP16 bias (uint16) across nPhases into packed N-dim (Phase-Packed N-Fusion)
__simd_vf__ inline void VfReplicateU16(
    __ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
    const uint32_t elemsPerPhase, const uint32_t nPhases)
{
    const uint16_t nPh16 = static_cast<uint16_t>(nPhases);
    Reg::RegTensor<uint16_t> v;
    Reg::UnalignRegForLoad ul;
    Reg::UnalignRegForStore us;
    __ubuf__ uint16_t* pd = dst;
    for (uint16_t p = 0; p < nPh16; ++p) {
        __ubuf__ uint16_t* ps = src;
        Reg::LoadUnAlignPre(ul, ps);
        Reg::LoadUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(v, ul, ps, elemsPerPhase);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v, us, elemsPerPhase);
    }
    Reg::StoreUnAlignPost<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fill mRows NDHWC rows of width rowStrideU32 (multiple of 8 uint32 = 32B) with a single channel-const row.
// 100% VLOOPV2-clean (zero runtime branches). Used for FORMAT_Y == FORMAT_NDHWC empty phases.
__simd_vf__ inline void VfFillRowNdhwc(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* srcRow,
    const uint32_t mRows, const uint32_t rowStrideU32)
{
    const uint16_t mRows16 = static_cast<uint16_t>(mRows);
    Reg::RegTensor<uint32_t> v;
    Reg::UnalignRegForLoad ul;
    Reg::UnalignRegForStore us;
    for (uint16_t r = 0; r < mRows16; ++r) {
        __ubuf__ uint32_t* ps = srcRow;
        __ubuf__ uint32_t* pd = dst + static_cast<uint32_t>(r) * rowStrideU32;
        Reg::LoadUnAlignPre(ul, ps);
        Reg::LoadUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(v, ul, ps, rowStrideU32);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, v, us, rowStrideU32);
        Reg::StoreUnAlignPost<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pd, us, 0);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// General stride-W single-phase scatter for sW > 4 (NCDHW fallback):
// Scatters src[c, bi*128 + i] -> dst[c, (bi*128 + i) * sW + rw] via GSU Reg::Scatter (100% VLOOPV2!).
template <typename IntlvT, bool kOutIsHalf>
__simd_vf__ inline void VfScatterPhase(
    __ubuf__ IntlvT* dst, __ubuf__ IntlvT* src,
    const uint32_t nCh, const uint32_t chunks128PerCh,
    const uint32_t srcChElems, const uint32_t dstChElems,
    const uint32_t sW, const uint32_t rw)
{
    const uint16_t nCh16 = static_cast<uint16_t>(nCh);
    const uint16_t chunks16 = static_cast<uint16_t>(chunks128PerCh);
    const uint32_t dstChunkStride = 128U * sW;
    Reg::MaskReg pm16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int16_t> rI;
    Reg::Arange<int16_t>(rI, static_cast<int16_t>(0));
    Reg::RegTensor<uint16_t>& rU16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(rI);
    Reg::RegTensor<uint16_t> off;
    Reg::Muls(off, rU16, static_cast<uint16_t>(sW), pm16);
    Reg::Adds(off, off, static_cast<uint16_t>(rw), pm16);
    for (uint16_t c = 0; c < nCh16; ++c) {
        const uint32_t sChOff = static_cast<uint32_t>(c) * srcChElems;
        const uint32_t dChOff = static_cast<uint32_t>(c) * dstChElems;
        for (uint16_t bi = 0; bi < chunks16; ++bi) {
            const uint32_t sOff = sChOff + static_cast<uint32_t>(bi) * 128U;
            const uint32_t dOff = dChOff + static_cast<uint32_t>(bi) * dstChunkStride;
            if constexpr (kOutIsHalf) {
                Reg::RegTensor<half> v;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v, src + sOff);
                Reg::Scatter<half, uint16_t>(dst + dOff, v, off, pm16);
            } else {
                Reg::RegTensor<uint8_t> v;
                Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK_B8>(v, src + sOff);
                Reg::Scatter<uint8_t, uint16_t>(dst + dOff, v, off, pm16);
            }
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ============================================================================
// Compact INT32/BYTE Helpers for Asymmetric A8W8 (offset_x != 0) Compensation
// ============================================================================
// Fill numVecs * 256B with a packed 4-byte pattern (e.g. uint8_t(offsetX) * 0x01010101U)
__simd_vf__ inline void VfFillI32(__ubuf__ int32_t* dst, const int32_t val, const uint32_t numVecs)
{
    const uint16_t nVec16 = static_cast<uint16_t>(numVecs);
    Reg::MaskReg pm = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> v;
    Reg::Duplicate(v, val, pm);
    for (uint16_t i = 0; i < nVec16; ++i) {
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(dst + static_cast<uint32_t>(i) * 64U, v, pm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Elementwise INT32 add: dst[i] = a[i] + b[i] (numVecs * 64 int32 elements)
__simd_vf__ inline void VfAddI32(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* a, __ubuf__ int32_t* b, const uint32_t numVecs)
{
    const uint16_t nVec16 = static_cast<uint16_t>(numVecs);
    Reg::MaskReg pm = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> va, vb, vc;
    for (uint16_t i = 0; i < nVec16; ++i) {
        const uint32_t off = static_cast<uint32_t>(i) * 64U;
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(va, a + off);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(vb, b + off);
        Reg::Add<int32_t>(vc, va, vb, pm);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(dst + off, vc, pm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Elementwise INT32 sub: dst[i] = a[i] - b[i] (numVecs * 64 int32 elements)
__simd_vf__ inline void VfSubI32(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* a, __ubuf__ int32_t* b, const uint32_t numVecs)
{
    const uint16_t nVec16 = static_cast<uint16_t>(numVecs);
    Reg::MaskReg pm = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> va, vb, vc;
    for (uint16_t i = 0; i < nVec16; ++i) {
        const uint32_t off = static_cast<uint32_t>(i) * 64U;
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(va, a + off);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(vb, b + off);
        Reg::Sub<int32_t>(vc, va, vb, pm);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(dst + off, vc, pm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Phase-packed N-fusion asymmetric offset_x bias compensation (pure Vector, elemsPerPhase <= 16, nPhases <= 16):
// Given packedOx[p * elems + c] and origBias[0..elems), computes:
//   dstPacked[p * elems + c] = origBias[c] + sum_q packedOx[q * elems + c] - packedOx[p * elems + c]
__simd_vf__ inline void VfPhasePackOffsetBiasI32(
    __ubuf__ int32_t* dstPacked, __ubuf__ int32_t* origBias, __ubuf__ int32_t* packedOx,
    const uint32_t elemsPerPhase, const uint32_t nPhases)
{
    const uint16_t nPh16 = static_cast<uint16_t>(nPhases);
    Reg::MaskReg pm = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> vSum, vCur, vOut;
    Reg::UnalignRegForLoad ul;
    Reg::UnalignRegForStore us;

    __ubuf__ int32_t* pBias = origBias;
    Reg::LoadUnAlignPre(ul, pBias);
    Reg::LoadUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(vSum, ul, pBias, elemsPerPhase);

    __ubuf__ int32_t* pScan = packedOx;
    Reg::LoadUnAlignPre(ul, pScan);
    for (uint16_t p = 0; p < nPh16; ++p) {
        Reg::LoadUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(vCur, ul, pScan, elemsPerPhase);
        Reg::Add<int32_t>(vSum, vSum, vCur, pm);
    }

    __ubuf__ int32_t* pSub = packedOx;
    __ubuf__ int32_t* pDst = dstPacked;
    Reg::LoadUnAlignPre(ul, pSub);
    for (uint16_t p = 0; p < nPh16; ++p) {
        Reg::LoadUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(vCur, ul, pSub, elemsPerPhase);
        Reg::Sub<int32_t>(vOut, vSum, vCur, pm);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pDst, vOut, us, elemsPerPhase);
    }
    Reg::StoreUnAlignPost<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(pDst, us, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

#endif // CONVT52_VF_H
