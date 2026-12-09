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
 * \file convt52_core.h
 * \brief Single-source Chip 52 ExtendConvTranspose execution body.
 *        Included twice by extend_conv_transpose.cpp with CONVT52_STATIC_MODE={1,0}
 *        so static (-DFORCE_TILING_CONST_PROPAGATION) gets full constexpr specialization
 *        and dead-code elimination while dynamic tiling shares the exact same source.
 */

#if !defined(CONVT52_STATIC_MODE)
#error "CONVT52_STATIC_MODE must be defined to 0 or 1 before including convt52_core.h"
#endif

#if CONVT52_STATIC_MODE
#define CT_CONST constexpr
#define CT_IF if constexpr
#define CT_FIELD(name) (TilingT::name)
#define CT_RUNNER_NAME RunConvT52Static
#else
#define CT_CONST const
#define CT_IF if
#define CT_FIELD(name) (td.name)
#define CT_RUNNER_NAME RunConvT52Dynamic
#endif

#if CONVT52_STATIC_MODE
template <typename TilingT, uint32_t P>
__aicore__ inline constexpr ConvT52PhaseDesc GetPhaseDescStatic()
{
    if constexpr (P == 0U)       return UnpackPhaseDesc(TilingT::ph_lo_0,  TilingT::ph_hi_0,  TilingT::ph_woff_0);
    else if constexpr (P == 1U)  return UnpackPhaseDesc(TilingT::ph_lo_1,  TilingT::ph_hi_1,  TilingT::ph_woff_1);
    else if constexpr (P == 2U)  return UnpackPhaseDesc(TilingT::ph_lo_2,  TilingT::ph_hi_2,  TilingT::ph_woff_2);
    else if constexpr (P == 3U)  return UnpackPhaseDesc(TilingT::ph_lo_3,  TilingT::ph_hi_3,  TilingT::ph_woff_3);
    else if constexpr (P == 4U)  return UnpackPhaseDesc(TilingT::ph_lo_4,  TilingT::ph_hi_4,  TilingT::ph_woff_4);
    else if constexpr (P == 5U)  return UnpackPhaseDesc(TilingT::ph_lo_5,  TilingT::ph_hi_5,  TilingT::ph_woff_5);
    else if constexpr (P == 6U)  return UnpackPhaseDesc(TilingT::ph_lo_6,  TilingT::ph_hi_6,  TilingT::ph_woff_6);
    else if constexpr (P == 7U)  return UnpackPhaseDesc(TilingT::ph_lo_7,  TilingT::ph_hi_7,  TilingT::ph_woff_7);
    else if constexpr (P == 8U)  return UnpackPhaseDesc(TilingT::ph_lo_8,  TilingT::ph_hi_8,  TilingT::ph_woff_8);
    else if constexpr (P == 9U)  return UnpackPhaseDesc(TilingT::ph_lo_9,  TilingT::ph_hi_9,  TilingT::ph_woff_9);
    else if constexpr (P == 10U) return UnpackPhaseDesc(TilingT::ph_lo_10, TilingT::ph_hi_10, TilingT::ph_woff_10);
    else if constexpr (P == 11U) return UnpackPhaseDesc(TilingT::ph_lo_11, TilingT::ph_hi_11, TilingT::ph_woff_11);
    else if constexpr (P == 12U) return UnpackPhaseDesc(TilingT::ph_lo_12, TilingT::ph_hi_12, TilingT::ph_woff_12);
    else if constexpr (P == 13U) return UnpackPhaseDesc(TilingT::ph_lo_13, TilingT::ph_hi_13, TilingT::ph_woff_13);
    else if constexpr (P == 14U) return UnpackPhaseDesc(TilingT::ph_lo_14, TilingT::ph_hi_14, TilingT::ph_woff_14);
    else                         return UnpackPhaseDesc(TilingT::ph_lo_15, TilingT::ph_hi_15, TilingT::ph_woff_15);
}

template <typename TilingT, uint32_t P, uint32_t NPhases>
__aicore__ inline void RepackA16W8AllPhasesStatic(
    __ubuf__ uint8_t* ub0, uint32_t kUbSrcOff, uint32_t kUbDstOff,
    uint32_t l1WBase, uint32_t c1Start, uint32_t curC1, uint32_t curN1)
{
    if constexpr (P < NPhases) {
        constexpr ConvT52PhaseDesc pd = GetPhaseDescStatic<TilingT, P>();
        if constexpr (pd.sub_kh > 0U && pd.sub_kw > 0U) {
            constexpr uint32_t kHk = TilingT::hk;
            constexpr uint32_t kWk = TilingT::wk;
            constexpr uint32_t kHkWk = kHk * kWk;
            constexpr uint32_t kNTaps = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
            if constexpr (kNTaps >= 2U && kNTaps <= 4U) {
                VF_CALL<VfRepackA16W8PhaseStatic<
                    kHkWk, kHk, kWk,
                    pd.sub_kh, pd.sub_kw, pd.kh_max, pd.step_kh, pd.kw_max, pd.step_kw>>(
                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbDstOff),
                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff),
                    curC1, curN1);
            } else {
                const uint32_t kStrideBytes = curN1 * 512U;
                EmitRepackMultiC1Pairs<0U, kNTaps,
                    kHkWk, kHk, kWk,
                    pd.sub_kh, pd.sub_kw, pd.kh_max, pd.step_kh, pd.kw_max, pd.step_kw>(
                    ub0, kUbSrcOff, kUbDstOff, kStrideBytes, curC1, curN1);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            const uint32_t chunkOutBytes = curC1 * kNTaps * curN1 * 512U;
            const uint32_t dstL1Off = l1WBase + pd.w_off_bytes + c1Start * kNTaps * curN1 * 512U;
            CopyUbToL1(dstL1Off, kUbDstOff, chunkOutBytes);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        RepackA16W8AllPhasesStatic<TilingT, P + 1U, NPhases>(
            ub0, kUbSrcOff, kUbDstOff, l1WBase, c1Start, curC1, curN1);
    }
}
#endif

template <typename TilingT>
__aicore__ inline void CT_RUNNER_NAME(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR scale, GM_ADDR y,
    const TilingT& td)
{
    (void)td;
    const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
    CT_CONST uint32_t coreNum = CT_FIELD(core_num);
    if (blk >= coreNum) {
        return;
    }
    AscendC::InitSocState();
    AscendC::ResetLoopModePara(AscendC::DataCopyMVType::OUT_TO_L1);

    // Load tiling fields (100% constexpr under -DFORCE_TILING_CONST_PROPAGATION)
    CT_CONST uint32_t engineId = CT_FIELD(engine_id);
    CT_CONST uint32_t batch = CT_FIELD(batch);
    CT_CONST uint32_t depth = CT_FIELD(depth);
    CT_CONST uint32_t groups = CT_FIELD(groups);
    CT_CONST uint32_t coutG = CT_FIELD(cout_g);
    CT_CONST uint32_t cinG = CT_FIELD(cin_g);
    CT_CONST uint32_t oriCout = CT_FIELD(ori_cout);
    CT_CONST uint32_t oriCin = CT_FIELD(ori_cin);
    CT_CONST uint32_t ho = CT_FIELD(ho);
    CT_CONST uint32_t wo = CT_FIELD(wo);
    CT_CONST uint32_t hi = CT_FIELD(hi);
    CT_CONST uint32_t wi = CT_FIELD(wi);
    CT_CONST uint32_t hk = CT_FIELD(hk);
    CT_CONST uint32_t wk = CT_FIELD(wk);
    CT_CONST uint32_t sH = CT_FIELD(sh);
    CT_CONST uint32_t sW = CT_FIELD(sw);
    CT_CONST uint32_t dH = CT_FIELD(dh);
    CT_CONST uint32_t dW = CT_FIELD(dw);
    CT_CONST uint32_t padT = CT_FIELD(pt);
    CT_CONST uint32_t padL = CT_FIELD(pl);
    CT_CONST uint32_t gDim = CT_FIELD(g_dim);
    CT_CONST uint32_t bDim = CT_FIELD(b_dim);
    CT_CONST uint32_t mDim = CT_FIELD(m_dim);
    CT_CONST uint32_t nDim = CT_FIELD(n_dim);
    CT_CONST uint32_t rowsMT = CT_FIELD(rows_per_mtile);
    CT_CONST uint32_t nBlkCfg = CT_FIELD(n_blk);
    CT_CONST uint32_t kTileCfg = CT_FIELD(k_tile);
    CT_CONST uint32_t flags = CT_FIELD(flags);
    CT_CONST uint32_t l1A1Off = CT_FIELD(l1_a1_off_bytes);
    CT_CONST uint32_t l1WBase = CT_FIELD(l1_w_base_bytes);
    CT_CONST uint32_t ybTotal = CT_FIELD(yb_total);
    CT_CONST uint32_t xbTotal = CT_FIELD(xb_total);
    CT_CONST uint32_t bboxKh = CT_FIELD(bbox_kh);
    CT_CONST uint32_t bboxKw = CT_FIELD(bbox_kw);
    CT_CONST int32_t bboxQh = CT_FIELD(bbox_qh_max);
    CT_CONST int32_t bboxQw = CT_FIELD(bbox_qw_max);
    CT_CONST uint32_t maxHaloT = CT_FIELD(max_halo_top);
    CT_CONST uint32_t maxHaloB = CT_FIELD(max_halo_bot);
    CT_CONST uint32_t quantMode = CT_FIELD(quant_mode);
    CT_CONST uint32_t fixedShiftVal = CT_FIELD(fixed_shift_val);
    CT_CONST int32_t offsetX = CT_FIELD(offset_x);
    CT_CONST uint32_t mSplitGranCfg = CT_FIELD(m_split_gran);

    CT_CONST bool usePackH = (flags & CONV52_FLAG_USE_PACK_H) != 0U;
    CT_CONST bool useUnitFlag = (flags & CONV52_FLAG_USE_UNIT_FLAG) != 0U;
    CT_CONST bool stackBatches = (flags & CONV52_FLAG_STACK_BATCHES) != 0U;
    CT_CONST bool weightInL1 = (flags & CONV52_FLAG_WEIGHT_IN_L1) != 0U;
    CT_CONST bool phasePackAllN = (flags & CONV52_FLAG_PHASE_PACK_ALL_N) != 0U;
    CT_CONST bool padCoutC1a = (flags & CONV52_FLAG_PAD_COUT_C1A) != 0U;
    CT_CONST bool dblL1A = (flags & CONV52_FLAG_DOUBLE_BUF_L1A) != 0U;
    CT_CONST bool engineBFlatM = (flags & CONV52_FLAG_ENGINE_B_FLAT_M) != 0U;
    CT_CONST bool hasEmptyPhase = (flags & CONV52_FLAG_HAS_EMPTY_PHASE) != 0U;
    CT_CONST bool hasNegQw = (flags & CONV52_FLAG_HAS_NEG_QW) != 0U;
    CT_CONST bool hasBias = (flags & CONV52_FLAG_HAS_BIAS) != 0U;
    CT_CONST bool enRelu = (flags & CONV52_FLAG_EN_RELU) != 0U;
    CT_CONST bool perPhaseW = (flags & CONV52_FLAG_PER_PHASE_W) != 0U;
    CT_CONST bool hasGroupTail = (flags & CONV52_FLAG_GROUP_TAIL) != 0U;
    CT_CONST bool isLargeStride = (sH > 4U || sW > 4U || (sH * sW > 16U));
    CT_CONST uint8_t preReluMode = enRelu ? 1U : 0U;
    CT_CONST uint8_t mmadShiftVal = (kIsA16W16 || kIsA16W8) ? static_cast<uint8_t>(fixedShiftVal) : 0U;
    CT_CONST uint8_t btShiftVal =
        (!kBiasIsInt32 && kIsA16W16) ? static_cast<uint8_t>(58U - fixedShiftVal) : 0U;
    CT_CONST bool isVecQuant = (quantMode == 2U);
    CT_CONST bool isScalarQuant = (quantMode == 1U);
    CT_CONST QuantMode_t fixQuantMode = kOutIsHalf
                                            ? (isVecQuant ? QuantMode_t::VDEQF16 : QuantMode_t::DEQF16)
                                            : (isVecQuant ? QuantMode_t::VREQ8 : QuantMode_t::REQ8);

    // 4D core coordinate decoding: blk = ((gIdx * bDim + bIdx) * mDim + mIdx) * nDim + nIdx
    const uint32_t nIdx = blk % nDim;
    const uint32_t tmp0 = blk / nDim;
    const uint32_t mIdx = tmp0 % mDim;
    const uint32_t tmp1 = tmp0 / mDim;
    const uint32_t bIdx = tmp1 % bDim;
    const uint32_t gIdx = tmp1 / bDim;

    uint32_t gStart = 0U, gCnt = 0U;
    SplitEven(groups, gDim, gIdx, gStart, gCnt);
    const uint32_t bdTotal = batch * depth;
    uint32_t bStart = 0U, bCnt = 0U;
    SplitEven(bdTotal, bDim, bIdx, bStart, bCnt);
    CT_CONST uint32_t nSplitGran =
        (!kOutIsNdhwc && (engineId == CONV52_ENGINE_C_SUBPIXEL || engineId == CONV52_ENGINE_D_POLYPHASE))
            ? kUbFixAlign
            : 16U;
    CT_CONST uint32_t n1G = (cinG + 15U) / 16U;
    CT_CONST uint32_t nUnitsG = (cinG + nSplitGran - 1U) / nSplitGran;
    uint32_t nUnitStart = 0U, nUnitCore = 0U;
    SplitEven(nUnitsG, nDim, nIdx, nUnitStart, nUnitCore);
    if (gCnt == 0U || bCnt == 0U || nUnitCore == 0U) {
        return;
    }

    const uint32_t cStart = nUnitStart * nSplitGran;
    const uint32_t cinCoreNom = (cStart >= cinG)
                                    ? 0U
                                    : (((cinG - cStart) < nUnitCore * nSplitGran) ? (cinG - cStart)
                                                                                   : (nUnitCore * nSplitGran));
    const uint32_t cinCoreAlign16 = nUnitCore * nSplitGran;
    if (cinCoreNom == 0U) {
        return;
    }
    CT_CONST uint32_t coutAlign = (coutG + kC0Eff - 1U) / kC0Eff * kC0Eff;
    CT_CONST uint32_t cinTotal = oriCin;
    CT_CONST uint32_t coutTotal = oriCout;
    CT_CONST uint32_t hkWk = hk * wk;

    // Direct GM & SRAM pointers (zero TPipe / zero stack bloat)
    __gm__ ActT* gX = reinterpret_cast<__gm__ ActT*>(x);
    __gm__ WgtT* gW = reinterpret_cast<__gm__ WgtT*>(filter);
    __gm__ BiasT* gBias = reinterpret_cast<__gm__ BiasT*>(bias);
    __gm__ uint64_t* gScale = reinterpret_cast<__gm__ uint64_t*>(scale);
    __gm__ OutT* gY = reinterpret_cast<__gm__ OutT*>(y);
    __ubuf__ uint8_t* ub0 = reinterpret_cast<__ubuf__ uint8_t*>(0);

    // Top 16 KiB of L1 reserved for bias/scale/zero/offsetX scratch (1008 KiB .. 1024 KiB)
    constexpr uint32_t kL1BiasOff = 1032192U;     // 1008 KiB (4 KiB = up to 1024 int32)
    constexpr uint32_t kL1ScaleOff = 1036288U;    // 1012 KiB (8 KiB = up to 1024 uint64)
    constexpr uint32_t kL1ZeroScratch = 1044480U; // 1020 KiB (2 KiB = 4 fractals)
    constexpr uint32_t kL1OxScratch = 1046528U;   // 1022 KiB (1 KiB = 2 fractals of int8 offsetX)
    constexpr uint32_t kL1BiasTmp = 1047552U;     // 1023 KiB (1 KiB = up to 256 int32 temp bias)
    // UB scratch strictly below 248 KiB framework reservation (232 KiB .. 248 KiB)
    constexpr uint32_t kUbZeroOff = 232U * 1024U;  // 4 KiB
    constexpr uint32_t kUbConstOff = 236U * 1024U; // 4 KiB
    constexpr uint32_t kUbTmpSmOff = 240U * 1024U; // 4 KiB
    constexpr uint32_t kUbTmp2Off = 244U * 1024U;  // 4 KiB

    // Configure invariant Fixpipe & Load3D SPRs ONCE at kernel prologue!
    SetFixpipeNz2ndFlag(1, 0, 0);
    InitChannelParaNz2Dn();
    if constexpr (std::is_same<ActT, int8_t>::value) {
        SetLoadDataPaddingValue<ActT>(static_cast<ActT>(offsetX));
    } else {
        SetLoadDataPaddingValue<ActT>(static_cast<ActT>(0));
    }
    CT_IF (!isVecQuant) {
        uint64_t rawDeq = 0x3F800000ULL;
        CT_IF (isScalarQuant) {
            GlobalTensor<uint64_t> scaleGm;
            scaleGm.SetGlobalBuffer(gScale, 1U);
            rawDeq = scaleGm.GetValue(0U);
        }
        const uint8_t shiftVal = kIsA16W16 ? static_cast<uint8_t>(58U - fixedShiftVal) : 0U;
        if (shiftVal != 0U) {
            constexpr uint64_t kExpMask = 0xFFULL << 23;
            const uint64_t origExp = (rawDeq & kExpMask) >> 23;
            if (origExp < static_cast<uint64_t>(shiftVal)) {
                rawDeq &= ~(0x7FFFFFFFULL); // underflow / zero scale -> 0.0f
            } else {
                const uint64_t newExp = (origExp - static_cast<uint64_t>(shiftVal)) & 0xFFULL;
                rawDeq = (rawDeq & ~kExpMask) | (newExp << 23);
            }
        } else if (!isScalarQuant) {
            rawDeq = 0x37800000ULL;
        }
        SetFixpipePreQuantFlag(rawDeq);
    }

    // Deduplicated VF wrappers (1 single .vector.thread stub per VF -> tiny .text & low ICache pressure)
    auto callZero256B = [&](uint32_t ubOff, uint32_t numVecs) __aicore__ {
        __ubuf__ half* p = reinterpret_cast<__ubuf__ half*>(ub0 + ubOff);
        VF_CALL<VfZero256B>(p, numVecs);
    };
    auto callRepU32 = [&](uint32_t dstOff, uint32_t srcOff, uint32_t elems, uint32_t nPh) __aicore__ {
        __ubuf__ uint32_t* pd = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + dstOff);
        __ubuf__ uint32_t* ps = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + srcOff);
        VF_CALL<VfReplicateU32>(pd, ps, elems, nPh);
    };
    auto callRepU16 = [&](uint32_t dstOff, uint32_t srcOff, uint32_t elems, uint32_t nPh) __aicore__ {
        __ubuf__ uint16_t* pd = reinterpret_cast<__ubuf__ uint16_t*>(ub0 + dstOff);
        __ubuf__ uint16_t* ps = reinterpret_cast<__ubuf__ uint16_t*>(ub0 + srcOff);
        VF_CALL<VfReplicateU16>(pd, ps, elems, nPh);
    };
    auto callFillCh = [&](uint32_t dstOff, uint32_t cLoc, uint32_t nCh, uint32_t vecs) __aicore__ {
        __ubuf__ OutT* pd = reinterpret_cast<__ubuf__ OutT*>(ub0 + dstOff);
        __ubuf__ OutT* pc = reinterpret_cast<__ubuf__ OutT*>(ub0 + kUbConstOff) + cLoc;
        VF_CALL<VfFillPerChannel<OutT, kOutIsHalf>>(pd, pc, nCh, vecs);
    };

    CT_CONST bool kNeedOffsetComp =
        std::is_same<ActT, int8_t>::value && std::is_same<WgtT, int8_t>::value &&
        (offsetX != 0) && (sH * sW > 1U) &&
        (engineId == CONV52_ENGINE_C_SUBPIXEL || engineId == CONV52_ENGINE_D_POLYPHASE);
    CT_CONST bool kNeedZeroScratch =
        (hasEmptyPhase && !phasePackAllN) ||
        padCoutC1a ||
        ((cinG % nSplitGran) != 0U) ||
        (phasePackAllN && (((sH * sW * cinG) % kUbFixAlign) != 0U)) ||
        hasGroupTail ||
        kNeedOffsetComp ||
        (phasePackAllN && (engineId == CONV52_ENGINE_D_POLYPHASE) && !kFilterIsFz);

    CT_IF (kNeedZeroScratch) {
        callZero256B(kUbZeroOff, 16U);
        PipeBarrier<PIPE_ALL>();
    }

    auto zeroL1Bytes = [&](uint32_t dstOff, uint32_t totalBytes) __aicore__ {
        uint32_t done = 0U;
        while (done < totalBytes) {
            const uint32_t chunk = ((totalBytes - done) < 4096U) ? (totalBytes - done) : 4096U;
            CopyUbToL1(dstOff + done, kUbZeroOff, chunk);
            done += chunk;
        }
    };

    auto getGroupCinReal = [&](uint32_t gCur) __aicore__ -> uint32_t {
        CT_IF (!hasGroupTail) {
            return cinG;
        } else {
            const uint32_t off = gCur * cinG;
            return (off >= oriCin) ? 0U : (((oriCin - off) < cinG) ? (oriCin - off) : cinG);
        }
    };
    auto getGroupCoutReal = [&](uint32_t gCur) __aicore__ -> uint32_t {
        CT_IF (!hasGroupTail) {
            return coutG;
        } else {
            const uint32_t off = gCur * coutG;
            return (off >= oriCout) ? 0U : (((oriCout - off) < coutG) ? (oriCout - off) : coutG);
        }
    };
    auto getGroupCinCore = [&](uint32_t gCur) __aicore__ -> uint32_t {
        CT_IF (!hasGroupTail) {
            return cinCoreNom;
        } else {
            const uint32_t gCin = getGroupCinReal(gCur);
            if (cStart >= gCin) {
                return 0U;
            }
            const uint32_t rem = gCin - cStart;
            return (rem < nUnitCore * nSplitGran) ? rem : (nUnitCore * nSplitGran);
        }
    };

    // Helper: load Bias & Scale ONCE per group into BT & FB (only active components!)
    auto loadGroupBiasScale = [&](uint32_t gCur, uint32_t curCinCore) __aicore__ {
        CT_IF (!hasBias && !isVecQuant) {
            (void)gCur;
            (void)curCinCore;
            return;
        }
        const uint64_t gChOff = static_cast<uint64_t>(gCur) * cinG + cStart;
        CT_CONST uint32_t nPh = phasePackAllN ? (sH * sW) : 1U;
        const uint32_t effN = curCinCore * nPh;
        const uint32_t effNFix = (nSplitGran == 32U) ? AlignUpUbFix(effN) : AlignUp16(effN);

        CT_IF (phasePackAllN) {
            CT_IF (hasBias) {
                CopyGmToUbPad<BiasT>(kUbTmpSmOff, gBias + gChOff, 1, curCinCore * sizeof(BiasT),
                                     curCinCore * sizeof(BiasT), AlignUp32(curCinCore * sizeof(BiasT)));
            }
            CT_IF (isVecQuant) {
                CopyGmToUbPad<uint64_t>(kUbTmpSmOff + 256U, gScale + gChOff, 1, curCinCore * 8U,
                                        curCinCore * 8U, AlignUp32(curCinCore * 8U));
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            callZero256B(kUbTmpSmOff + 512U, 6U);
            CT_IF (hasBias) {
                if constexpr (sizeof(BiasT) == 4U) {
                    callRepU32(kUbTmpSmOff + 512U, kUbTmpSmOff, curCinCore, nPh);
                } else {
                    callRepU16(kUbTmpSmOff + 512U, kUbTmpSmOff, curCinCore, nPh);
                }
            }
            CT_IF (isVecQuant) {
                callRepU32(kUbTmpSmOff + 1024U, kUbTmpSmOff + 256U, curCinCore * 2U, nPh);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CT_IF (hasBias) {
                CopyUbToL1(kL1BiasOff, kUbTmpSmOff + 512U, AlignUp16(effNFix) * static_cast<uint32_t>(sizeof(BiasT)));
            }
            CT_IF (isVecQuant) {
                CopyUbToL1(kL1ScaleOff, kUbTmpSmOff + 1024U, effNFix * 8U);
            }
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
            CT_IF (hasBias) {
                CopyL1ToBT<BiasT>(0U, kL1BiasOff, effNFix, btShiftVal);
            }
            CT_IF (isVecQuant) {
                CopyL1ToFB(0U, kL1ScaleOff, effNFix * 8U);
            }
            PipeBarrier<PIPE_ALL>();
            CT_IF (isVecQuant) {
                SetFpcScale(0U);
            }
        } else {
            const uint32_t bsN = (hasEmptyPhase && sizeof(OutT) == 1U) ? AlignUp32(curCinCore) : effNFix;
            const uint32_t biasCopyBytes = AlignUp16(bsN) * static_cast<uint32_t>(sizeof(BiasT));
            const uint32_t scaleCopyBytes = bsN * 8U;
            bool didZero = false;
            CT_IF (hasBias) {
                if (curCinCore * sizeof(BiasT) < biasCopyBytes) {
                    zeroL1Bytes(kL1BiasOff, biasCopyBytes);
                    didZero = true;
                }
            }
            CT_IF (isVecQuant) {
                if (curCinCore < bsN) {
                    zeroL1Bytes(kL1ScaleOff, scaleCopyBytes);
                    didZero = true;
                }
            }
            if (didZero) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            CT_IF (hasBias) {
                CopyGmToL1Pad<BiasT>(kL1BiasOff, gBias + gChOff, 1, curCinCore * sizeof(BiasT),
                                     curCinCore * sizeof(BiasT), AlignUp32(curCinCore * sizeof(BiasT)));
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            CT_IF (isVecQuant) {
                CopyGmToL1Pad<uint64_t>(kL1ScaleOff, gScale + gChOff, 1, curCinCore * 8U,
                                        curCinCore * 8U, AlignUp32(curCinCore * 8U));
                SetFlag<HardEvent::MTE2_FIX>(EVENT_ID0);
            }
            CT_IF (hasBias) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                CopyL1ToBT<BiasT>(0U, kL1BiasOff, bsN, btShiftVal);
            }
            CT_IF (isVecQuant) {
                WaitFlag<HardEvent::MTE2_FIX>(EVENT_ID0);
                CopyL1ToFB(0U, kL1ScaleOff, bsN * 8U);
            }
            PipeBarrier<PIPE_ALL>();
            CT_IF (isVecQuant) {
                SetFpcScale(0U);
            }
        }
    };

    // Helper: compute exact per-channel empty-phase constant via hardware 0*0+bias+quant+relu!
    // Uses mSize = kUbFixAlign (32B-aligned for both FP16 & INT8) into ub0+0 (free before main loop),
    // then copies row 0 to kUbConstOff so FIX_L0C_TO_UB strictly satisfies 32B mSize & nSize alignment.
    auto computeEmptyPhaseConst = [&](uint32_t curCinCore, bool effHasBias) __aicore__ {
        const uint32_t emptyN = AlignUpUbFix(curCinCore);
        const uint32_t emptyN1 = emptyN / 16U;
        const uint32_t emptyM = kUbFixAlign;
        const uint32_t emptyM1 = emptyM / 16U;
        CopyUbToL1(kL1ZeroScratch, kUbZeroOff, 2048U);
        SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
        LocalTensor<ActT> l0AZero(TPosition::A2, 0U, 65536U / sizeof(ActT));
        LocalTensor<ActT> l1AZero(TPosition::A1, kL1ZeroScratch, 1048576U / sizeof(ActT));
        LoadData(l0AZero, l1AZero, LoadData2DParamsV2(
            0, 0, static_cast<uint16_t>(emptyM1), static_cast<uint16_t>(kC0Eff / kC0A),
            static_cast<uint16_t>(emptyM1), static_cast<uint16_t>(emptyM1), false, 0));
        LocalTensor<WgtT> l1BZero(TPosition::B1, kL1ZeroScratch, 1048576U / sizeof(WgtT));
        for (uint32_t ni = 0U; ni < emptyN1; ++ni) {
            LocalTensor<WgtT> l0BZero(TPosition::B2, ni * 512U, 65536U / sizeof(WgtT));
            LoadData(l0BZero, l1BZero, LoadData2DParamsV2(0, 0, 1, 1, 1, 1, false, 0));
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        RunMmad(0U, 0U, 0U, 0U, static_cast<uint16_t>(emptyM), static_cast<uint16_t>(kC0Eff),
                static_cast<uint16_t>(emptyN), 0U, effHasBias, !effHasBias, mmadShiftVal);
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        CT_IF (isVecQuant) {
            PipeBarrier<PIPE_FIX>();
            SetFpcScale(0U);
        }
        FixpipeL0cToUb(
            reinterpret_cast<__ubuf__ OutT*>(ub0), 0U,
            static_cast<uint16_t>(emptyN), static_cast<uint16_t>(emptyM),
            static_cast<uint16_t>(emptyN), static_cast<uint16_t>(emptyM),
            false, /*nz2ndEn=*/true, /*nz2dnEn=*/false, fixQuantMode, preReluMode);
        SetFlag<HardEvent::FIX_V>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_V>(EVENT_ID0);
        VF_CALL<VfCopy256B>(
            reinterpret_cast<__ubuf__ half*>(ub0 + kUbConstOff),
            reinterpret_cast<__ubuf__ half*>(ub0),
            AlignUp256(emptyN * static_cast<uint32_t>(sizeof(OutT))) / 256U);
        PipeBarrier<PIPE_ALL>();
    };

    auto drainL0 = [&](uint32_t& l0Toggle) __aicore__ {
        if (l0Toggle >= 1U) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        }
        if (l0Toggle >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        }
        l0Toggle = 0U;
    };

    // Helper: run K-blocked Load2D GEMM (Engines A & C) with persistent L0A/L0B DB & unitFlag 2->3
    auto runGemmK = [&](uint32_t l1AOff, uint32_t l1BOff, uint32_t mPad16, uint32_t nBlkPad16,
                        uint32_t bStart16, uint32_t bRowStride16, uint32_t cLocal,
                        uint32_t l0CSlotOff32, uint32_t kTotal, bool enUF, bool useBiasRun, uint32_t& l0Toggle) __aicore__ {
        const uint32_t m1 = mPad16 / 16U;
        const uint32_t n1 = nBlkPad16 / 16U;
        LocalTensor<ActT> l1AT(TPosition::A1, l1AOff, 1048576U / sizeof(ActT));
        LocalTensor<WgtT> l1BT(TPosition::B1, l1BOff, 1048576U / sizeof(WgtT));
        const uint32_t nKBlocks = (kTotal + kTileCfg - 1U) / kTileCfg;

        for (uint32_t kb = 0U; kb < nKBlocks; ++kb) {
            const uint32_t kOff = kb * kTileCfg;
            const uint32_t curK = ((kTotal - kOff) < kTileCfg) ? (kTotal - kOff) : kTileCfg;
            const uint32_t slot = l0Toggle & 1U;
            const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t aSlotOff = slot * 32768U;
            const uint32_t bSlotOff = slot * 32768U;

            if (l0Toggle >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(ev);
            }
            LocalTensor<ActT> l0AT(TPosition::A2, aSlotOff, 65536U / sizeof(ActT));
            LocalTensor<WgtT> l0BT(TPosition::B2, bSlotOff, 65536U / sizeof(WgtT));
            LoadData(l0AT, l1AT, LoadData2DParamsV2(
                0, static_cast<uint16_t>(kOff / kC0A),
                static_cast<uint16_t>(m1), static_cast<uint16_t>(curK / kC0A),
                static_cast<uint16_t>(m1), static_cast<uint16_t>(m1), false, 0));
            LoadData(l0BT, l1BT, LoadData2DParamsV2(
                static_cast<uint16_t>(bStart16), static_cast<uint16_t>(kOff / kC0B),
                static_cast<uint16_t>(n1), static_cast<uint16_t>(curK / kC0B),
                static_cast<uint16_t>(bRowStride16), static_cast<uint16_t>(n1), false, 0));

            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);

            const uint8_t uf = enUF ? ((kb + 1U == nKBlocks) ? 3U : 2U) : 0U;
            RunMmad(l0CSlotOff32, aSlotOff, bSlotOff, cLocal,
                    static_cast<uint16_t>(mPad16), static_cast<uint16_t>(curK), static_cast<uint16_t>(nBlkPad16),
                    uf, (kb == 0U) && useBiasRun, (kb == 0U) && !useBiasRun, mmadShiftVal);
            SetFlag<HardEvent::M_MTE1>(ev);
            ++l0Toggle;
        }
    };

    // Helper: run K-blocked Load3Dv2 Conv (Engines B & D) with hoisted SPR + persistent L0 DB + unitFlag 2->3
    auto runConv3DK = [&](uint32_t l1AOff, uint32_t l1BOff,
                          uint32_t l1H, uint32_t l1W,
                          uint32_t fH, uint32_t fW, uint32_t dilH, uint32_t dilW,
                          uint32_t padU, uint32_t padD, uint32_t padLIn, uint32_t padRIn,
                          uint32_t mStartPt, uint32_t mPad16, uint32_t nBlkPad16,
                          uint32_t bStart16, uint32_t bRowStride16, uint32_t cLocal,
                          uint32_t l0CSlotOff32, bool enUF, bool useBiasRun, uint32_t& l0Toggle) __aicore__ {
        const uint32_t m1 = mPad16 / 16U;
        const uint32_t n1 = nBlkPad16 / 16U;
        const uint32_t kTotal = coutAlign * fH * fW;
        uint32_t maxKA = (32768U / (mPad16 * sizeof(ActT))) & ~(kC0Eff - 1U);
        uint32_t maxKB = (32768U / (nBlkPad16 * sizeof(WgtT))) & ~(kC0Eff - 1U);
        uint32_t kTile = kTileCfg;
        if (maxKA < kTile) {
            kTile = maxKA;
        }
        if (maxKB < kTile) {
            kTile = maxKB;
        }
        if (kTile < kC0Eff) {
            kTile = kC0Eff;
        }

        LocalTensor<ActT> l1AT(TPosition::A1, l1AOff, 1048576U / sizeof(ActT));
        LocalTensor<WgtT> l1BT(TPosition::B1, l1BOff, 1048576U / sizeof(WgtT));
        const uint32_t nKBlocks = (kTotal + kTile - 1U) / kTile;

        SetLoadDataRepeat(LoadDataRepeatParam(0, 1, 0, static_cast<uint16_t>(m1)));
        const uint8_t padList[4] = {
            static_cast<uint8_t>(padLIn), static_cast<uint8_t>(padRIn),
            static_cast<uint8_t>(padU), static_cast<uint8_t>(padD)
        };
        SetFmatrix(static_cast<uint16_t>(l1H), static_cast<uint16_t>(l1W), padList, FmatrixMode::FMATRIX_LEFT);

        for (uint32_t kb = 0U; kb < nKBlocks; ++kb) {
            const uint32_t kOff = kb * kTile;
            const uint32_t curK = ((kTotal - kOff) < kTile) ? (kTotal - kOff) : kTile;
            const uint32_t slot = l0Toggle & 1U;
            const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t aSlotOff = slot * 32768U;
            const uint32_t bSlotOff = slot * 32768U;

            if (l0Toggle >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(ev);
            }
            LocalTensor<ActT> l0AT(TPosition::A2, aSlotOff, 65536U / sizeof(ActT));
            LocalTensor<WgtT> l0BT(TPosition::B2, bSlotOff, 65536U / sizeof(WgtT));
            LoadData3DParamsV2<ActT> l3dP;
            l3dP.channelSize = static_cast<uint16_t>(coutAlign);
            l3dP.kExtension = static_cast<uint16_t>(curK);
            l3dP.mExtension = static_cast<uint16_t>(mPad16);
            l3dP.kStartPt = static_cast<uint16_t>(kOff);
            l3dP.mStartPt = static_cast<uint16_t>(mStartPt);
            l3dP.strideW = 1;
            l3dP.strideH = 1;
            l3dP.filterW = static_cast<uint8_t>(fW);
            l3dP.filterH = static_cast<uint8_t>(fH);
            l3dP.dilationFilterW = static_cast<uint8_t>(dilW);
            l3dP.dilationFilterH = static_cast<uint8_t>(dilH);
            l3dP.enTranspose = false;
            l3dP.filterSizeW = false;
            l3dP.filterSizeH = false;
            l3dP.fMatrixCtrl = false;
            LoadData<ActT, kNoResetLoad3d>(l0AT, l1AT, l3dP);
            LoadData(l0BT, l1BT, LoadData2DParamsV2(
                static_cast<uint16_t>(bStart16), static_cast<uint16_t>(kOff / kC0B),
                static_cast<uint16_t>(n1), static_cast<uint16_t>(curK / kC0B),
                static_cast<uint16_t>(bRowStride16), static_cast<uint16_t>(n1), false, 0));

            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);

            const uint8_t uf = enUF ? ((kb + 1U == nKBlocks) ? 3U : 2U) : 0U;
            RunMmad(l0CSlotOff32, aSlotOff, bSlotOff, cLocal,
                    static_cast<uint16_t>(mPad16), static_cast<uint16_t>(curK), static_cast<uint16_t>(nBlkPad16),
                    uf, (kb == 0U) && useBiasRun, (kb == 0U) && !useBiasRun, mmadShiftVal);
            SetFlag<HardEvent::M_MTE1>(ev);
            ++l0Toggle;
        }
    };

    // Helper: pre-zero partial/trailing c1_a strips in L1A BEFORE CopyDn2Nz (poison-safe for arbitrary gCoutReal!)
    auto preZeroTrailingC1a = [&](uint32_t l1AOff, uint32_t stripRows, uint32_t gCoutReal) __aicore__ {
        CT_IF (padCoutC1a) {
            const uint32_t fullC1 = gCoutReal / kC0A;
            const uint32_t totC1 = coutAlign / kC0A;
            if (fullC1 < totC1) {
                const uint32_t stripBytes = stripRows * 32U;
                zeroL1Bytes(l1AOff + fullC1 * stripBytes, (totC1 - fullC1) * stripBytes);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    };

    // Helper: pre-zero partial/trailing c1_b strip in L1W when !kFilterIsFz and gCoutReal % kC0B != 0
    auto preZeroTrailingC1b = [&](uint32_t l1WOff, uint32_t nTaps, uint32_t nPad16, uint32_t gCoutReal) __aicore__ {
        if constexpr (!kFilterIsFz) {
            CT_IF (padCoutC1a) {
                const uint32_t fullC1B = gCoutReal / kC0B;
                const uint32_t totC1B = coutAlign / kC0B;
                if (fullC1B < totC1B) {
                    const uint32_t stripBytes = nTaps * nPad16 * 32U;
                    zeroL1Bytes(l1WOff + fullC1B * stripBytes, (totC1B - fullC1B) * stripBytes);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
        }
    };

    // Helper: for A16W8 with NDHWC filter and nTaps > 1, repack L1W K-order from [c1_32, tap, c0_32]
    // (produced by CopyDn2Nz<int8_t>) to [c1_16, tap, c0_16] paired into 32B K-fractals (expected by fp16 Load3Dv2).
    // Caller must have already waited on MTE2_MTE1 for l1WOff.
    auto repackL1W_A16W8_Ndhwc = [&](uint32_t l1WOff, uint32_t nTaps, uint32_t curN1) __aicore__ {
        if constexpr (kIsA16W8 && !kFilterIsFz) {
            if (nTaps <= 1U) {
                return;
            }
            constexpr uint32_t kUbSrcOff = 256U;
            constexpr uint32_t kUbDstOff = 116U * 1024U;
            const uint32_t c1_32_tot = coutAlign / 32U;
            const uint32_t bytesPerC1 = nTaps * curN1 * 512U;
            uint32_t c1Chunk = (112U * 1024U) / bytesPerC1;
            if (c1Chunk == 0U) {
                c1Chunk = 1U;
            }
            if (c1Chunk > c1_32_tot) {
                c1Chunk = c1_32_tot;
            }
            const uint32_t kStrideBytes = curN1 * 512U;
            const uint32_t vecsPerK = curN1 * 2U;
            for (uint32_t c1Start = 0U; c1Start < c1_32_tot; c1Start += c1Chunk) {
                const uint32_t curC1 = ((c1_32_tot - c1Start) < c1Chunk) ? (c1_32_tot - c1Start) : c1Chunk;
                const uint32_t chunkBytes = curC1 * bytesPerC1;
                const uint32_t curL1Off = l1WOff + c1Start * bytesPerC1;
                CopyL1ToUb(kUbSrcOff, curL1Off, chunkBytes);
                SetFlag<HardEvent::MTE1_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_V>(EVENT_ID0);
                for (uint32_t c = 0U; c < curC1; ++c) {
                    const uint32_t cBaseK = c * nTaps;
                    for (uint32_t p = 0U; p < nTaps; ++p) {
                        const uint32_t i0 = p * 2U;
                        const uint32_t i1 = i0 + 1U;
                        const uint32_t k0 = cBaseK + ((i0 < nTaps) ? i0 : (i0 - nTaps));
                        const uint32_t h0 = (i0 < nTaps) ? 0U : 1U;
                        const uint32_t k1 = cBaseK + ((i1 < nTaps) ? i1 : (i1 - nTaps));
                        const uint32_t h1 = (i1 < nTaps) ? 0U : 1U;
                        CallRepackA16W8Pair(
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbDstOff + (cBaseK + p) * kStrideBytes),
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + k0 * kStrideBytes),
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + k1 * kStrideBytes),
                            vecsPerK, (h0 << 1) | h1);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                CopyUbToL1(curL1Off, kUbDstOff, chunkBytes);
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
    };

    // ========================================================================
    // ENGINE A (0): Direct 1x1 s=1 GEMM (0 Load3Dv2, 0 UB, direct FIX -> GM!)
    // ========================================================================
    CT_IF (engineId == CONV52_ENGINE_A_GEMM_1X1_S1) {
        CT_CONST uint32_t hw = ho * wo;
        CT_CONST uint32_t dHw = depth * hw;
        const uint32_t nBlk = (nBlkCfg < cinCoreAlign16) ? nBlkCfg : cinCoreAlign16;
        const bool dblL0C = (2U * nBlk * AlignUp16(rowsMT) * 4U <= 262144U);
        const uint32_t l0CStride32 = dblL0C ? 32768U : 0U;

        auto loadWeightA = [&](uint32_t gi, uint32_t cLoc, uint32_t curNReal, uint32_t curNPad16, uint32_t gCoutReal) __aicore__ {
            const uint32_t curN1 = curNPad16 / 16U;
            const uint32_t absN1 = (cStart + cLoc) / 16U;
            if constexpr (kFilterIsFz) {
                CT_CONST uint32_t c1B = coutAlign / 32U;
                const uint64_t gWOff = (static_cast<uint64_t>(gi) * c1B * n1G + absN1) * 512U;
                CopyGmToL1Pad<WgtT>(l1WBase, gW + gWOff, static_cast<uint16_t>(c1B),
                                    curN1 * 512U, static_cast<uint64_t>(n1G) * 512U, curN1 * 512U);
            } else {
                preZeroTrailingC1b(l1WBase, 1U, curNPad16, gCoutReal);
                const uint64_t gWOff = static_cast<uint64_t>(gi) * coutG * cinG + (cStart + cLoc);
                CopyDn2Nz<WgtT>(l1WBase, gW + gWOff, static_cast<uint16_t>(curNReal), gCoutReal,
                                static_cast<uint64_t>(cinG), static_cast<uint16_t>(curNPad16));
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        };

        for (uint32_t gi = gStart; gi < gStart + gCnt; ++gi) {
            const uint32_t curCinCore = getGroupCinCore(gi);
            const uint32_t gCoutReal = getGroupCoutReal(gi);
            if (curCinCore == 0U || gCoutReal == 0U) {
                continue;
            }
            const uint32_t curCinAlign16 = AlignUp16(curCinCore);
            const uint32_t nTiles = (curCinAlign16 + nBlk - 1U) / nBlk;
            loadGroupBiasScale(gi, curCinCore);
            uint32_t curFpcOff = 0U;

            CT_IF (weightInL1) {
                loadWeightA(gi, 0U, curCinCore, curCinAlign16, gCoutReal);
            }

            const uint32_t mGranA = (mSplitGranCfg > 0U) ? mSplitGranCfg : 1U;
            const uint32_t mUnitsA = (hw + mGranA - 1U) / mGranA;
            uint32_t uStartA = 0U, uCntA = 0U;
            SplitEven(mUnitsA, mDim, mIdx, uStartA, uCntA);
            const uint64_t mStart64 = static_cast<uint64_t>(uStartA) * mGranA;
            if (uCntA == 0U || mStart64 >= hw) {
                continue;
            }
            const uint64_t mEnd64 = static_cast<uint64_t>(uStartA + uCntA) * mGranA;
            const uint32_t mStartCore = static_cast<uint32_t>(mStart64);
            const uint32_t mCntCore = static_cast<uint32_t>(((mEnd64 < hw) ? mEnd64 : hw) - mStart64);

            const uint32_t outerNTiles = weightInL1 ? 1U : nTiles;
            for (uint32_t ntOuter = 0U; ntOuter < outerNTiles; ++ntOuter) {
                CT_IF (!weightInL1) {
                    const uint32_t cLocOut = ntOuter * nBlk;
                    const uint32_t curNOut = ((curCinCore - cLocOut) < nBlk) ? (curCinCore - cLocOut) : nBlk;
                    loadWeightA(gi, cLocOut, curNOut, AlignUp16(curNOut), gCoutReal);
                }
                for (uint32_t bdLocal = 0U; bdLocal < bCnt; ++bdLocal) {
                    const uint32_t bd = bStart + ((bdLocal + blk) % bCnt);
                    const uint32_t bi = bd / depth;
                    const uint32_t diIdx = bd - bi * depth;
                    const uint64_t xBase = (static_cast<uint64_t>(bi) * coutTotal + static_cast<uint64_t>(gi) * coutG) * dHw +
                                           static_cast<uint64_t>(diIdx) * hw;
                    const uint64_t yBaseDn = (static_cast<uint64_t>(bi) * cinTotal + static_cast<uint64_t>(gi) * cinG + cStart) * dHw +
                                             static_cast<uint64_t>(diIdx) * hw;
                    const uint64_t yBaseNd = static_cast<uint64_t>(bd) * hw * cinTotal +
                                             static_cast<uint64_t>(gi) * cinG + cStart;
                    const uint32_t nMTiles = (mCntCore + rowsMT - 1U) / rowsMT;
                    const uint32_t swzStep = ((nMTiles % 3U) != 0U) ? 3U : 1U;
                    auto mtPhys = [&](uint32_t idx) __aicore__ -> uint32_t {
                        return (nMTiles > 1U) ? ((idx + blk * swzStep) % nMTiles) : 0U;
                    };

                    auto issueLoadA = [&](uint32_t mt, uint32_t aSlot) __aicore__ {
                        const uint32_t mOff = mStartCore + mt * rowsMT;
                        const uint32_t mReal = ((mStartCore + mCntCore - mOff) < rowsMT) ? (mStartCore + mCntCore - mOff) : rowsMT;
                        const uint32_t mPad16 = AlignUp16(mReal);
                        const uint32_t aOff = aSlot ? l1A1Off : 0U;
                        preZeroTrailingC1a(aOff, mPad16, gCoutReal);
                        CopyDn2Nz<ActT>(aOff, gX + xBase + mOff, static_cast<uint16_t>(mReal), gCoutReal,
                                        static_cast<uint64_t>(dHw), static_cast<uint16_t>(mPad16));
                    };

                    uint32_t cToggle = 0U;
                    uint32_t l0Toggle = 0U;
                    issueLoadA(mtPhys(0U), 0U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

                    for (uint32_t mtIdx = 0U; mtIdx < nMTiles; ++mtIdx) {
                        const uint32_t mt = mtPhys(mtIdx);
                        const uint32_t aSlot = dblL1A ? (mtIdx & 1U) : 0U;
                        const auto evA = aSlot ? EVENT_ID3 : EVENT_ID2;
                        const uint32_t aOff = aSlot ? l1A1Off : 0U;
                        const uint32_t mOff = mStartCore + mt * rowsMT;
                        const uint32_t mReal = ((mStartCore + mCntCore - mOff) < rowsMT) ? (mStartCore + mCntCore - mOff) : rowsMT;
                        const uint32_t mPad16 = AlignUp16(mReal);

                        WaitFlag<HardEvent::MTE2_MTE1>(evA);

                        if (dblL1A && (mtIdx + 1U < nMTiles)) {
                            const uint32_t nextSlot = (mtIdx + 1U) & 1U;
                            const auto evNext = nextSlot ? EVENT_ID3 : EVENT_ID2;
                            if (mtIdx >= 1U) {
                                WaitFlag<HardEvent::MTE1_MTE2>(evNext);
                            }
                            issueLoadA(mtPhys(mtIdx + 1U), nextSlot);
                            SetFlag<HardEvent::MTE2_MTE1>(evNext);
                        }

                        const uint32_t ntBeg = weightInL1 ? 0U : ntOuter;
                        const uint32_t ntEnd = weightInL1 ? nTiles : (ntOuter + 1U);
                        for (uint32_t nt = ntBeg; nt < ntEnd; ++nt) {
                            const uint32_t cLocal = nt * nBlk;
                            const uint32_t curNReal = ((curCinCore - cLocal) < nBlk) ? (curCinCore - cLocal) : nBlk;
                            const uint32_t curNPad16 = AlignUp16(curNReal);
                            const uint32_t bStart16 = weightInL1 ? (cLocal / 16U) : 0U;
                            const uint32_t bRowStride16 = weightInL1 ? (curCinAlign16 / 16U) : (curNPad16 / 16U);
                            const uint32_t cSlot = dblL0C ? (cToggle & 1U) : 0U;
                            const auto evC = cSlot ? EVENT_ID3 : EVENT_ID2;
                            const uint32_t cOff32 = cSlot * l0CStride32;

                            if (!useUnitFlag && (dblL0C ? (cToggle >= 2U) : (cToggle >= 1U))) {
                                WaitFlag<HardEvent::FIX_M>(evC);
                            }
                            runGemmK(aOff, l1WBase, mPad16, curNPad16, bStart16, bRowStride16,
                                     cLocal, cOff32, coutAlign, useUnitFlag, hasBias, l0Toggle);
                            if (!useUnitFlag) {
                                SetFlag<HardEvent::M_FIX>(evC);
                                WaitFlag<HardEvent::M_FIX>(evC);
                            }
                            CT_IF (isVecQuant) {
                                const uint32_t wantFpc = cLocal * 8U;
                                if (wantFpc != curFpcOff) {
                                    PipeBarrier<PIPE_FIX>();
                                    SetFpcScale(wantFpc);
                                    curFpcOff = wantFpc;
                                }
                            }
                            if constexpr (kOutIsNdhwc) {
                                FixpipeL0cToGm(
                                    gY + yBaseNd + static_cast<uint64_t>(mOff) * cinTotal + cLocal,
                                    cOff32, static_cast<uint16_t>(curNReal), static_cast<uint16_t>(mReal),
                                    cinTotal, static_cast<uint16_t>(mPad16),
                                    useUnitFlag, fixQuantMode, preReluMode, /*nz2ndEn=*/true, /*nz2dnEn=*/false);
                            } else {
                                FixpipeL0cToGm(
                                    gY + yBaseDn + static_cast<uint64_t>(cLocal) * dHw + mOff,
                                    cOff32, static_cast<uint16_t>(curNReal), static_cast<uint16_t>(mReal),
                                    dHw, static_cast<uint16_t>(mPad16),
                                    useUnitFlag, fixQuantMode, preReluMode, /*nz2ndEn=*/false, /*nz2dnEn=*/true);
                            }
                            if (!useUnitFlag) {
                                SetFlag<HardEvent::FIX_M>(evC);
                            }
                            ++cToggle;
                        }
                        if (dblL1A && (mtIdx + 1U < nMTiles)) {
                            if (mtIdx + 2U < nMTiles) {
                                SetFlag<HardEvent::MTE1_MTE2>(evA);
                            }
                        } else if (!dblL1A && (mtIdx + 1U < nMTiles)) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                            issueLoadA(mtPhys(mtIdx + 1U), 0U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        }
                    }
                    drainL0(l0Toggle);
                    if (!useUnitFlag) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
                        if (dblL0C && cToggle >= 2U) {
                            WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        return;

    // ========================================================================
    // ENGINE B (1): Direct Stride-1 Conv (sH=sW=1, k>1, arbitrary d/p/g, 0 UB!)
    // ========================================================================
    } else CT_IF (engineId == CONV52_ENGINE_B_CONV_S1) {
#if CONVT52_STATIC_MODE
        constexpr ConvT52PhaseDesc ph0 = GetPhaseDescStatic<TilingT, 0U>();
#else
        const ConvT52PhaseDesc ph0 = LoadPhaseDescFromTiling(td, 0U);
#endif
        CT_CONST uint32_t fH = ph0.sub_kh;
        CT_CONST uint32_t fW = ph0.sub_kw;
        CT_CONST uint32_t dilH = ph0.sub_dilh;
        CT_CONST uint32_t dilW = ph0.sub_dilw;
        CT_CONST int32_t qhMax = static_cast<int32_t>(ph0.qh_max);
        CT_CONST int32_t qwMax = static_cast<int32_t>(ph0.qw_max);
        CT_CONST uint32_t padLConv = (qwMax > 0) ? static_cast<uint32_t>(qwMax) : 0U;
        CT_CONST uint32_t wShift = (qwMax < 0) ? static_cast<uint32_t>(-qwMax) : 0U;
        CT_CONST uint32_t effFW = (fW - 1U) * dilW + 1U;
        CT_CONST uint32_t needW = wi + effFW - 1U;
        CT_CONST uint32_t maxUsedCols = (needW > padLConv) ? (needW - padLConv) : 1U;
        CT_CONST uint32_t l1WCols = ((wo - wShift) > maxUsedCols) ? maxUsedCols : (wo - wShift);
        CT_CONST uint32_t padRConv = (needW > l1WCols + padLConv) ? (needW - l1WCols - padLConv) : 0U;
        CT_CONST uint32_t effFH = (fH - 1U) * dilH + 1U;
        CT_CONST uint32_t hwIn = ho * wo;
        CT_CONST uint32_t hwOut = hi * wi;
        CT_CONST uint32_t dHwIn = depth * hwIn;
        CT_CONST uint32_t dHwOut = depth * hwOut;
        const uint32_t nBlk = (nBlkCfg < cinCoreAlign16) ? nBlkCfg : cinCoreAlign16;
        const uint32_t maxMPad = engineBFlatM ? AlignUp16(rowsMT) : AlignUp16(rowsMT * wi);
        const bool dblL0C = (2U * nBlk * maxMPad * 4U <= 262144U);
        const uint32_t l0CStride32 = dblL0C ? 32768U : 0U;

        auto loadWeightB = [&](uint32_t gi, uint32_t cLoc, uint32_t curNReal, uint32_t curNPad16, uint32_t gCoutReal) __aicore__ {
            const uint32_t curN1 = curNPad16 / 16U;
            const uint32_t absN1 = (cStart + cLoc) / 16U;
            if constexpr (kFilterIsFz) {
                CT_CONST uint32_t k1B = (coutAlign / 32U) * hkWk;
                const uint64_t gWOff = (static_cast<uint64_t>(gi) * k1B * n1G + absN1) * 512U;
                CopyGmToL1Pad<WgtT>(l1WBase, gW + gWOff, static_cast<uint16_t>(k1B),
                                    curN1 * 512U, static_cast<uint64_t>(n1G) * 512U, curN1 * 512U);
            } else {
                preZeroTrailingC1b(l1WBase, hkWk, curNPad16, gCoutReal);
                const uint64_t gWBase = static_cast<uint64_t>(gi) * coutG * hkWk * cinG + (cStart + cLoc);
                for (uint32_t t = 0U; t < hkWk; ++t) {
                    const uint32_t kh = hk - 1U - (t / wk);
                    const uint32_t kw = wk - 1U - (t % wk);
                    const uint64_t tapOff = static_cast<uint64_t>(kh * wk + kw) * cinG;
                    CopyDn2Nz<WgtT>(l1WBase + t * curNPad16 * 32U, gW + gWBase + tapOff,
                                    static_cast<uint16_t>(curNReal), gCoutReal,
                                    static_cast<uint64_t>(hkWk) * cinG, static_cast<uint16_t>(hkWk * curNPad16));
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            repackL1W_A16W8_Ndhwc(l1WBase, hkWk, curN1);
        };

        for (uint32_t gi = gStart; gi < gStart + gCnt; ++gi) {
            const uint32_t curCinCore = getGroupCinCore(gi);
            const uint32_t gCoutReal = getGroupCoutReal(gi);
            if (curCinCore == 0U || gCoutReal == 0U) {
                continue;
            }
            const uint32_t curCinAlign16 = AlignUp16(curCinCore);
            const uint32_t nTiles = (curCinAlign16 + nBlk - 1U) / nBlk;
            loadGroupBiasScale(gi, curCinCore);
            uint32_t curFpcOff = 0U;

            CT_IF (weightInL1) {
                loadWeightB(gi, 0U, curCinCore, curCinAlign16, gCoutReal);
            }

            const uint32_t outerNTiles = weightInL1 ? 1U : nTiles;
            for (uint32_t ntOuter = 0U; ntOuter < outerNTiles; ++ntOuter) {
                CT_IF (!weightInL1) {
                    const uint32_t cLocOut = ntOuter * nBlk;
                    const uint32_t curNOut = ((curCinCore - cLocOut) < nBlk) ? (curCinCore - cLocOut) : nBlk;
                    loadWeightB(gi, cLocOut, curNOut, AlignUp16(curNOut), gCoutReal);
                }

                CT_IF (engineBFlatM) {
                    const uint32_t mGranB = (mSplitGranCfg > 0U) ? mSplitGranCfg : 32U;
                    const uint32_t nUnitsB = (hwOut + mGranB - 1U) / mGranB;
                    uint32_t uStart = 0U, uCnt = 0U;
                    SplitEven(nUnitsB, mDim, mIdx, uStart, uCnt);
                    const uint64_t mStart64 = static_cast<uint64_t>(uStart) * mGranB;
                    if (uCnt == 0U || mStart64 >= hwOut) {
                        continue;
                    }
                    const uint64_t mEnd64 = static_cast<uint64_t>(uStart + uCnt) * mGranB;
                    const uint32_t mStartCore = static_cast<uint32_t>(mStart64);
                    const uint32_t mCntCore = static_cast<uint32_t>(((mEnd64 < hwOut) ? mEnd64 : hwOut) - mStart64);

                    for (uint32_t bdLocal = 0U; bdLocal < bCnt; ++bdLocal) {
                        const uint32_t bd = bStart + ((bdLocal + blk) % bCnt);
                        const uint32_t bi = bd / depth;
                        const uint32_t diIdx = bd - bi * depth;
                        const uint64_t xBase = (static_cast<uint64_t>(bi) * coutTotal + static_cast<uint64_t>(gi) * coutG) * dHwIn +
                                               static_cast<uint64_t>(diIdx) * hwIn;
                        const uint64_t yBaseDn = (static_cast<uint64_t>(bi) * cinTotal + static_cast<uint64_t>(gi) * cinG + cStart) * dHwOut +
                                                 static_cast<uint64_t>(diIdx) * hwOut;
                        const uint64_t yBaseNd = static_cast<uint64_t>(bd) * hwOut * cinTotal +
                                                 static_cast<uint64_t>(gi) * cinG + cStart;
                        const uint32_t nMTiles = (mCntCore + rowsMT - 1U) / rowsMT;
                        const uint32_t swzStep = ((nMTiles % 3U) != 0U) ? 3U : 1U;
                        auto mtPhys = [&](uint32_t idx) __aicore__ -> uint32_t {
                            return (nMTiles > 1U) ? ((idx + blk * swzStep) % nMTiles) : 0U;
                        };

                        struct FlatStripInfo { uint32_t l1H, padU, padD, m0, mReal, mPad16, mStartPt; };
                        auto loadFlatStrip = [&](uint32_t mt, uint32_t aSlot) __aicore__ -> FlatStripInfo {
                            const uint32_t m0 = mStartCore + mt * rowsMT;
                            const uint32_t mReal = ((mStartCore + mCntCore - m0) < rowsMT) ? (mStartCore + mCntCore - m0) : rowsMT;
                            const uint32_t mPad16 = AlignUp16(mReal);
                            const uint32_t r0 = m0 / wi;
                            const uint32_t c0 = m0 - r0 * wi;
                            const uint32_t spanRowsReal = (c0 + mReal + wi - 1U) / wi;
                            const int32_t hoMin = static_cast<int32_t>(r0) - qhMax;
                            const int32_t hoMax = static_cast<int32_t>(r0 + spanRowsReal - 1U) - qhMax + static_cast<int32_t>(effFH - 1U);
                            const uint32_t gmR0 = (hoMin > 0) ? ((static_cast<uint32_t>(hoMin) < ho) ? static_cast<uint32_t>(hoMin) : (ho - 1U)) : 0U;
                            const uint32_t gmR1 = (hoMax + 1 < static_cast<int32_t>(ho)) ? ((hoMax + 1 > 0) ? static_cast<uint32_t>(hoMax + 1) : 1U) : ho;
                            const uint32_t l1H = (gmR1 > gmR0) ? (gmR1 - gmR0) : 1U;
                            const uint32_t padU = (hoMin < static_cast<int32_t>(gmR0)) ? static_cast<uint32_t>(static_cast<int32_t>(gmR0) - hoMin) : 0U;
                            const uint32_t rowSkip = (hoMin > static_cast<int32_t>(gmR0)) ? static_cast<uint32_t>(hoMin - static_cast<int32_t>(gmR0)) : 0U;
                            const uint32_t mStartPt = rowSkip * wi + c0;
                            const uint32_t padD = ComputeLoad3dPadD(l1H, padU, effFH, wi, mStartPt, mPad16);
                            const uint32_t aOff = aSlot ? l1A1Off : 0U;
                            preZeroTrailingC1a(aOff, l1H * l1WCols, gCoutReal);
                            if (wShift == 0U && l1WCols == wo) {
                                CopyDn2Nz<ActT>(aOff, gX + xBase + static_cast<uint64_t>(gmR0) * wo,
                                                static_cast<uint16_t>(l1H * wo), gCoutReal,
                                                static_cast<uint64_t>(dHwIn), static_cast<uint16_t>(l1H * wo));
                            } else {
                                for (uint32_t rr = 0U; rr < l1H; ++rr) {
                                    CopyDn2Nz<ActT>(aOff + rr * l1WCols * 32U,
                                                    gX + xBase + static_cast<uint64_t>(gmR0 + rr) * wo + wShift,
                                                    static_cast<uint16_t>(l1WCols), gCoutReal,
                                                    static_cast<uint64_t>(dHwIn), static_cast<uint16_t>(l1H * l1WCols));
                                }
                            }
                            return FlatStripInfo{l1H, padU, padD, m0, mReal, mPad16, mStartPt};
                        };

                        uint32_t cToggle = 0U;
                        uint32_t l0Toggle = 0U;
                        FlatStripInfo curInfo = loadFlatStrip(mtPhys(0U), 0U);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        FlatStripInfo nextInfo = curInfo;

                        for (uint32_t mtIdx = 0U; mtIdx < nMTiles; ++mtIdx) {
                            const uint32_t aSlot = dblL1A ? (mtIdx & 1U) : 0U;
                            const auto evA = aSlot ? EVENT_ID3 : EVENT_ID2;
                            const uint32_t aOff = aSlot ? l1A1Off : 0U;

                            WaitFlag<HardEvent::MTE2_MTE1>(evA);

                            if (dblL1A && (mtIdx + 1U < nMTiles)) {
                                const uint32_t nextSlot = (mtIdx + 1U) & 1U;
                                const auto evNext = nextSlot ? EVENT_ID3 : EVENT_ID2;
                                if (mtIdx >= 1U) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(evNext);
                                }
                                nextInfo = loadFlatStrip(mtPhys(mtIdx + 1U), nextSlot);
                                SetFlag<HardEvent::MTE2_MTE1>(evNext);
                            }

                            const uint32_t ntBeg = weightInL1 ? 0U : ntOuter;
                            const uint32_t ntEnd = weightInL1 ? nTiles : (ntOuter + 1U);
                            for (uint32_t nt = ntBeg; nt < ntEnd; ++nt) {
                                const uint32_t cLocal = nt * nBlk;
                                const uint32_t curNReal = ((curCinCore - cLocal) < nBlk) ? (curCinCore - cLocal) : nBlk;
                                const uint32_t curNPad16 = AlignUp16(curNReal);
                                const uint32_t bStart16 = weightInL1 ? (cLocal / 16U) : 0U;
                                const uint32_t bRowStride16 = weightInL1 ? (curCinAlign16 / 16U) : (curNPad16 / 16U);
                                const uint32_t cSlot = dblL0C ? (cToggle & 1U) : 0U;
                                const auto evC = cSlot ? EVENT_ID3 : EVENT_ID2;
                                const uint32_t cOff32 = cSlot * l0CStride32;

                                if (!useUnitFlag && (dblL0C ? (cToggle >= 2U) : (cToggle >= 1U))) {
                                    WaitFlag<HardEvent::FIX_M>(evC);
                                }
                                runConv3DK(aOff, l1WBase, curInfo.l1H, l1WCols, fH, fW, dilH, dilW,
                                           curInfo.padU, curInfo.padD, padLConv, padRConv,
                                           curInfo.mStartPt, curInfo.mPad16, curNPad16,
                                           bStart16, bRowStride16, cLocal, cOff32, useUnitFlag, hasBias, l0Toggle);
                                if (!useUnitFlag) {
                                    SetFlag<HardEvent::M_FIX>(evC);
                                    WaitFlag<HardEvent::M_FIX>(evC);
                                }
                                CT_IF (isVecQuant) {
                                    const uint32_t wantFpc = cLocal * 8U;
                                    if (wantFpc != curFpcOff) {
                                        PipeBarrier<PIPE_FIX>();
                                        SetFpcScale(wantFpc);
                                        curFpcOff = wantFpc;
                                    }
                                }
                                if constexpr (kOutIsNdhwc) {
                                    FixpipeL0cToGm(
                                        gY + yBaseNd + static_cast<uint64_t>(curInfo.m0) * cinTotal + cLocal,
                                        cOff32, static_cast<uint16_t>(curNReal), static_cast<uint16_t>(curInfo.mReal),
                                        cinTotal, static_cast<uint16_t>(curInfo.mPad16),
                                        useUnitFlag, fixQuantMode, preReluMode, /*nz2ndEn=*/true, /*nz2dnEn=*/false);
                                } else {
                                    FixpipeL0cToGm(
                                        gY + yBaseDn + static_cast<uint64_t>(cLocal) * dHwOut + curInfo.m0,
                                        cOff32, static_cast<uint16_t>(curNReal), static_cast<uint16_t>(curInfo.mReal),
                                        dHwOut, static_cast<uint16_t>(curInfo.mPad16),
                                        useUnitFlag, fixQuantMode, preReluMode, /*nz2ndEn=*/false, /*nz2dnEn=*/true);
                                }
                                if (!useUnitFlag) {
                                    SetFlag<HardEvent::FIX_M>(evC);
                                }
                                ++cToggle;
                            }

                            if (dblL1A && (mtIdx + 1U < nMTiles)) {
                                if (mtIdx + 2U < nMTiles) {
                                    SetFlag<HardEvent::MTE1_MTE2>(evA);
                                }
                                curInfo = nextInfo;
                            } else if (!dblL1A && (mtIdx + 1U < nMTiles)) {
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                curInfo = loadFlatStrip(mtPhys(mtIdx + 1U), 0U);
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            }
                        }
                        drainL0(l0Toggle);
                        if (!useUnitFlag) {
                            WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
                            if (dblL0C && cToggle >= 2U) {
                                WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
                            }
                        }
                        PipeBarrier<PIPE_ALL>();
                    }
                } else {
                    uint32_t rStartCore = 0U, rCntCore = 0U;
                    SplitEven(hi, mDim, mIdx, rStartCore, rCntCore);
                    if (rCntCore == 0U) {
                        continue;
                    }

                    for (uint32_t bdLocal = 0U; bdLocal < bCnt; ++bdLocal) {
                        const uint32_t bd = bStart + ((bdLocal + blk) % bCnt);
                        const uint32_t bi = bd / depth;
                        const uint32_t diIdx = bd - bi * depth;
                        const uint64_t xBase = (static_cast<uint64_t>(bi) * coutTotal + static_cast<uint64_t>(gi) * coutG) * dHwIn +
                                               static_cast<uint64_t>(diIdx) * hwIn;
                        const uint64_t yBaseDn = (static_cast<uint64_t>(bi) * cinTotal + static_cast<uint64_t>(gi) * cinG + cStart) * dHwOut +
                                                 static_cast<uint64_t>(diIdx) * hwOut;
                        const uint64_t yBaseNd = static_cast<uint64_t>(bd) * hwOut * cinTotal +
                                                 static_cast<uint64_t>(gi) * cinG + cStart;
                        const uint32_t nMTiles = (rCntCore + rowsMT - 1U) / rowsMT;
                        const uint32_t swzStep = ((nMTiles % 3U) != 0U) ? 3U : 1U;
                        auto mtPhys = [&](uint32_t idx) __aicore__ -> uint32_t {
                            return (nMTiles > 1U) ? ((idx + blk * swzStep) % nMTiles) : 0U;
                        };

                        struct StripInfo { uint32_t l1H, padU, padD, r0, curRows, mStartPt; };
                        auto loadStrip = [&](uint32_t mt, uint32_t aSlot) __aicore__ -> StripInfo {
                            const uint32_t r0 = rStartCore + mt * rowsMT;
                            const uint32_t curRows = ((rStartCore + rCntCore - r0) < rowsMT) ? (rStartCore + rCntCore - r0) : rowsMT;
                            const int32_t hoMin = static_cast<int32_t>(r0) - qhMax;
                            const int32_t hoMax = static_cast<int32_t>(r0 + curRows - 1U) - qhMax + static_cast<int32_t>(effFH - 1U);
                            const uint32_t gmR0 = (hoMin > 0) ? ((static_cast<uint32_t>(hoMin) < ho) ? static_cast<uint32_t>(hoMin) : (ho - 1U)) : 0U;
                            const uint32_t gmR1 = (hoMax + 1 < static_cast<int32_t>(ho)) ? ((hoMax + 1 > 0) ? static_cast<uint32_t>(hoMax + 1) : 1U) : ho;
                            const uint32_t l1H = (gmR1 > gmR0) ? (gmR1 - gmR0) : 1U;
                            const uint32_t padU = (hoMin < static_cast<int32_t>(gmR0)) ? static_cast<uint32_t>(static_cast<int32_t>(gmR0) - hoMin) : 0U;
                            const uint32_t rowSkip = (hoMin > static_cast<int32_t>(gmR0)) ? static_cast<uint32_t>(hoMin - static_cast<int32_t>(gmR0)) : 0U;
                            const uint32_t mStartPt = rowSkip * wi;
                            const uint32_t padD = ComputeLoad3dPadD(l1H, padU, effFH, wi, mStartPt, AlignUp16(curRows * wi));
                            const uint32_t aOff = aSlot ? l1A1Off : 0U;
                            preZeroTrailingC1a(aOff, l1H * l1WCols, gCoutReal);
                            if (wShift == 0U && l1WCols == wo) {
                                CopyDn2Nz<ActT>(aOff, gX + xBase + static_cast<uint64_t>(gmR0) * wo,
                                                static_cast<uint16_t>(l1H * wo), gCoutReal,
                                                static_cast<uint64_t>(dHwIn), static_cast<uint16_t>(l1H * wo));
                            } else {
                                for (uint32_t rr = 0U; rr < l1H; ++rr) {
                                    CopyDn2Nz<ActT>(aOff + rr * l1WCols * 32U,
                                                    gX + xBase + static_cast<uint64_t>(gmR0 + rr) * wo + wShift,
                                                    static_cast<uint16_t>(l1WCols), gCoutReal,
                                                    static_cast<uint64_t>(dHwIn), static_cast<uint16_t>(l1H * l1WCols));
                                }
                            }
                            return StripInfo{l1H, padU, padD, r0, curRows, mStartPt};
                        };

                        uint32_t cToggle = 0U;
                        uint32_t l0Toggle = 0U;
                        StripInfo curInfo = loadStrip(mtPhys(0U), 0U);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        StripInfo nextInfo = curInfo;

                        for (uint32_t mtIdx = 0U; mtIdx < nMTiles; ++mtIdx) {
                            const uint32_t aSlot = dblL1A ? (mtIdx & 1U) : 0U;
                            const auto evA = aSlot ? EVENT_ID3 : EVENT_ID2;
                            const uint32_t aOff = aSlot ? l1A1Off : 0U;
                            const uint32_t mReal = curInfo.curRows * wi;
                            const uint32_t mPad16 = AlignUp16(mReal);

                            WaitFlag<HardEvent::MTE2_MTE1>(evA);

                            if (dblL1A && (mtIdx + 1U < nMTiles)) {
                                const uint32_t nextSlot = (mtIdx + 1U) & 1U;
                                const auto evNext = nextSlot ? EVENT_ID3 : EVENT_ID2;
                                if (mtIdx >= 1U) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(evNext);
                                }
                                nextInfo = loadStrip(mtPhys(mtIdx + 1U), nextSlot);
                                SetFlag<HardEvent::MTE2_MTE1>(evNext);
                            }

                            const uint32_t ntBeg = weightInL1 ? 0U : ntOuter;
                            const uint32_t ntEnd = weightInL1 ? nTiles : (ntOuter + 1U);
                            for (uint32_t nt = ntBeg; nt < ntEnd; ++nt) {
                                const uint32_t cLocal = nt * nBlk;
                                const uint32_t curNReal = ((curCinCore - cLocal) < nBlk) ? (curCinCore - cLocal) : nBlk;
                                const uint32_t curNPad16 = AlignUp16(curNReal);
                                const uint32_t bStart16 = weightInL1 ? (cLocal / 16U) : 0U;
                                const uint32_t bRowStride16 = weightInL1 ? (curCinAlign16 / 16U) : (curNPad16 / 16U);
                                const uint32_t cSlot = dblL0C ? (cToggle & 1U) : 0U;
                                const auto evC = cSlot ? EVENT_ID3 : EVENT_ID2;
                                const uint32_t cOff32 = cSlot * l0CStride32;

                                if (!useUnitFlag && (dblL0C ? (cToggle >= 2U) : (cToggle >= 1U))) {
                                    WaitFlag<HardEvent::FIX_M>(evC);
                                }
                                runConv3DK(aOff, l1WBase, curInfo.l1H, l1WCols, fH, fW, dilH, dilW,
                                           curInfo.padU, curInfo.padD, padLConv, padRConv,
                                           curInfo.mStartPt, mPad16, curNPad16, bStart16, bRowStride16, cLocal, cOff32,
                                           useUnitFlag, hasBias, l0Toggle);
                                if (!useUnitFlag) {
                                    SetFlag<HardEvent::M_FIX>(evC);
                                    WaitFlag<HardEvent::M_FIX>(evC);
                                }
                                CT_IF (isVecQuant) {
                                    const uint32_t wantFpc = cLocal * 8U;
                                    if (wantFpc != curFpcOff) {
                                        PipeBarrier<PIPE_FIX>();
                                        SetFpcScale(wantFpc);
                                        curFpcOff = wantFpc;
                                    }
                                }
                                if constexpr (kOutIsNdhwc) {
                                    FixpipeL0cToGm(
                                        gY + yBaseNd + static_cast<uint64_t>(curInfo.r0) * wi * cinTotal + cLocal,
                                        cOff32, static_cast<uint16_t>(curNReal), static_cast<uint16_t>(mReal),
                                        cinTotal, static_cast<uint16_t>(mPad16),
                                        useUnitFlag, fixQuantMode, preReluMode, /*nz2ndEn=*/true, /*nz2dnEn=*/false);
                                } else {
                                    FixpipeL0cToGm(
                                        gY + yBaseDn + static_cast<uint64_t>(cLocal) * dHwOut + static_cast<uint64_t>(curInfo.r0) * wi,
                                        cOff32, static_cast<uint16_t>(curNReal), static_cast<uint16_t>(mReal),
                                        dHwOut, static_cast<uint16_t>(mPad16),
                                        useUnitFlag, fixQuantMode, preReluMode, /*nz2ndEn=*/false, /*nz2dnEn=*/true);
                                }
                                if (!useUnitFlag) {
                                    SetFlag<HardEvent::FIX_M>(evC);
                                }
                                ++cToggle;
                            }

                            if (dblL1A && (mtIdx + 1U < nMTiles)) {
                                if (mtIdx + 2U < nMTiles) {
                                    SetFlag<HardEvent::MTE1_MTE2>(evA);
                                }
                                curInfo = nextInfo;
                            } else if (!dblL1A && (mtIdx + 1U < nMTiles)) {
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                curInfo = loadStrip(mtPhys(mtIdx + 1U), 0U);
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                            }
                        }
                        drainL0(l0Toggle);
                        if (!useUnitFlag) {
                            WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
                            if (dblL0C && cToggle >= 2U) {
                                WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
                            }
                        }
                        PipeBarrier<PIPE_ALL>();
                    }
                }
            }
        }
        return;
    } else {

    // ========================================================================
    // ENGINES C (2) & D (3): Unified Polyphase / Sub-Pixel Execution Loop
    // ========================================================================
    CT_CONST uint32_t nPhases = sH * sW;
    CT_CONST bool kPackContig = (wi == sW * xbTotal);

#if CONVT52_STATIC_MODE
    constexpr ConvT52PhaseDesc phArr[16] = {
        GetPhaseDescStatic<TilingT, 0U>(),  GetPhaseDescStatic<TilingT, 1U>(),
        GetPhaseDescStatic<TilingT, 2U>(),  GetPhaseDescStatic<TilingT, 3U>(),
        GetPhaseDescStatic<TilingT, 4U>(),  GetPhaseDescStatic<TilingT, 5U>(),
        GetPhaseDescStatic<TilingT, 6U>(),  GetPhaseDescStatic<TilingT, 7U>(),
        GetPhaseDescStatic<TilingT, 8U>(),  GetPhaseDescStatic<TilingT, 9U>(),
        GetPhaseDescStatic<TilingT, 10U>(), GetPhaseDescStatic<TilingT, 11U>(),
        GetPhaseDescStatic<TilingT, 12U>(), GetPhaseDescStatic<TilingT, 13U>(),
        GetPhaseDescStatic<TilingT, 14U>(), GetPhaseDescStatic<TilingT, 15U>(),
    };
#else
    ConvT52PhaseDesc phArr[16];
    if (!isLargeStride) {
        for (uint32_t p = 0U; p < nPhases; ++p) {
            phArr[p] = LoadPhaseDescFromTiling(td, p);
        }
    }
#endif

    auto getPhaseDescAt = [&](uint32_t rh, uint32_t rw) __aicore__ -> ConvT52PhaseDesc {
        CT_IF (!isLargeStride) {
            return phArr[rh * sW + rw];
        } else {
            return ComputePhaseDescRuntime(rh, rw, hk, wk, sH, sW, dH, dW, padT, padL, hi, wi);
        }
    };

    // Single-phase weight loader (used when perPhaseW == true, e.g. large stride or huge L1W)
    auto loadSinglePhaseWeight = [&](uint32_t gCur, uint32_t cLocOff, uint32_t curNReal,
                                     uint32_t curNPad16, uint32_t gCoutReal, const ConvT52PhaseDesc& pd) __aicore__ {
        const uint32_t curN1 = curNPad16 / 16U;
        const uint32_t absN1Start = (cStart + cLocOff) / 16U;
        const uint32_t nTaps = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
        if constexpr (!kFilterIsFz) {
            if (curNReal < curNPad16) {
                zeroL1Bytes(l1WBase, (coutAlign / kC0B) * nTaps * curN1 * 512U);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                preZeroTrailingC1b(l1WBase, nTaps, curNPad16, gCoutReal);
            }
            const uint64_t gWBase = static_cast<uint64_t>(gCur) * coutG * hkWk * cinG + (cStart + cLocOff);
            uint32_t tapIdx = 0U;
            for (uint32_t th = 0U; th < pd.sub_kh; ++th) {
                const uint32_t kh = pd.kh_max - th * pd.step_kh;
                for (uint32_t tw = 0U; tw < pd.sub_kw; ++tw) {
                    const uint32_t kw = pd.kw_max - tw * pd.step_kw;
                    CopyDn2Nz<WgtT>(l1WBase + tapIdx * curNPad16 * 32U,
                                    gW + gWBase + static_cast<uint64_t>(kh * wk + kw) * cinG,
                                    static_cast<uint16_t>(curNReal), gCoutReal,
                                    static_cast<uint64_t>(hkWk) * cinG, static_cast<uint16_t>(nTaps * curNPad16));
                    ++tapIdx;
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            repackL1W_A16W8_Ndhwc(l1WBase, nTaps, curN1);
        } else {
            constexpr uint32_t kUbSrcOff = 256U;
            constexpr uint32_t kUbDstOff = 116U * 1024U;
            const uint32_t c1_32_tot = coutAlign / 32U;
            const uint32_t validN1 = (curNReal + 15U) / 16U;
            const uint32_t bytesPerC1 = hkWk * curN1 * 512U;
            uint32_t c1Chunk = (112U * 1024U) / bytesPerC1;
            if (c1Chunk == 0U) {
                c1Chunk = 1U;
            }
            if (c1Chunk > c1_32_tot) {
                c1Chunk = c1_32_tot;
            }
            const uint64_t gWGrpOff = static_cast<uint64_t>(gCur) * c1_32_tot * hkWk * n1G * 512U;
            const uint32_t kStrideBytes = curN1 * 512U;
            const uint32_t vecsPerK = curN1 * 2U;

            for (uint32_t c1Start = 0U; c1Start < c1_32_tot; c1Start += c1Chunk) {
                const uint32_t curC1 = ((c1_32_tot - c1Start) < c1Chunk) ? (c1_32_tot - c1Start) : c1Chunk;
                const uint32_t srcK1Cnt = curC1 * hkWk;
                const uint64_t srcOff = gWGrpOff + (static_cast<uint64_t>(c1Start) * hkWk * n1G + absN1Start) * 512U;
                if (validN1 < curN1) {
                    callZero256B(kUbSrcOff, (srcK1Cnt * curN1 * 512U) / 256U);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
                CopyGmToUbPad<WgtT>(kUbSrcOff, gW + srcOff, static_cast<uint16_t>(srcK1Cnt),
                                    validN1 * 512U, static_cast<uint64_t>(n1G) * 512U, curN1 * 512U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                const uint32_t nC1a = curC1 * 2U;
                uint32_t hasPending = 0U;
                uint32_t pendSrcK = 0U;
                uint32_t pendHalf = 0U;
                uint32_t dstPair = 0U;
                for (uint32_t c1a = 0U; c1a < nC1a; ++c1a) {
                    const uint32_t c1aBase = c1a * hkWk;
                    for (uint32_t th = 0U; th < pd.sub_kh; ++th) {
                        const uint32_t kh = pd.kh_max - th * pd.step_kh;
                        const uint32_t revRow = (hk - 1U - kh) * wk;
                        for (uint32_t tw = 0U; tw < pd.sub_kw; ++tw) {
                            const uint32_t kw = pd.kw_max - tw * pd.step_kw;
                            const uint32_t srcIdx = c1aBase + revRow + (wk - 1U - kw);
                            const uint32_t curSrcK = srcIdx >> 1;
                            const uint32_t curHalf = srcIdx & 1U;
                            if (!hasPending) {
                                pendSrcK = curSrcK;
                                pendHalf = curHalf;
                                hasPending = 1U;
                            } else {
                                CallRepackA16W8Pair(
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbDstOff + dstPair * kStrideBytes),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + pendSrcK * kStrideBytes),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + curSrcK * kStrideBytes),
                                    vecsPerK, (pendHalf << 1) | curHalf);
                                ++dstPair;
                                hasPending = 0U;
                            }
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                const uint32_t chunkOutBytes = curC1 * nTaps * curN1 * 512U;
                const uint32_t dstL1Off = l1WBase + c1Start * nTaps * curN1 * 512U;
                CopyUbToL1(dstL1Off, kUbDstOff, chunkOutBytes);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                if (c1Start + curC1 < c1_32_tot) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
            }
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        }
    };

    // Multi-phase resident/streamed weight loader (fastpath for all sH*sW <= 16!)
    auto loadMultiPhaseWeights = [&](uint32_t gCur, uint32_t cLocOff, uint32_t curNReal,
                                     uint32_t curNPad16, uint32_t gCoutReal) __aicore__ {
        const uint32_t curN1 = curNPad16 / 16U;
        const uint32_t absN1Start = (cStart + cLocOff) / 16U;

        CT_IF (phasePackAllN) {
            const uint32_t packedN = nPhases * curNReal;
            const uint32_t packedN16 = AlignUpUbFix(packedN);
            CT_IF (engineId == CONV52_ENGINE_C_SUBPIXEL) {
                if constexpr (!kFilterIsFz) {
                    if (packedN < packedN16) {
                        zeroL1Bytes(l1WBase, (coutAlign / kC0B) * (packedN16 / 16U) * 512U);
                        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    } else {
                        preZeroTrailingC1b(l1WBase, 1U, packedN16, gCoutReal);
                    }
                    const uint64_t gWOff = static_cast<uint64_t>(gCur) * coutG * hkWk * cinG;
                    CopyDn2Nz<WgtT>(l1WBase, gW + gWOff, static_cast<uint16_t>(packedN), gCoutReal,
                                    static_cast<uint64_t>(hkWk) * cinG, static_cast<uint16_t>(packedN16));
                } else {
                    constexpr uint32_t kUbSrcOff = 256U;
                    const uint32_t c1_32_tot = coutAlign / 32U;
                    const uint32_t pkN1 = packedN16 / 16U;
                    const uint32_t fzK1B = c1_32_tot * hkWk;
                    const uint64_t gWBase = static_cast<uint64_t>(gCur) * fzK1B * n1G * 512U;
                    const uint32_t ubDstOff = 112U * 1024U;
                    CopyGmToUbPad<WgtT>(kUbSrcOff, gW + gWBase, static_cast<uint16_t>(fzK1B),
                                        n1G * 512U, static_cast<uint64_t>(n1G) * 512U, n1G * 512U);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    const uint32_t outBytes = c1_32_tot * pkN1 * 512U;
                    CT_IF (cinG == 16U && nDim == 1U && packedN == packedN16) {
                        for (uint32_t c1_32 = 0U; c1_32 < c1_32_tot; ++c1_32) {
                            for (uint32_t p = 0U; p < nPhases; ++p) {
                                const uint32_t kh = phArr[p].kh_max;
                                const uint32_t kw = phArr[p].kw_max;
                                const uint32_t revHw = (hk - 1U - kh) * wk + (wk - 1U - kw);
                                const uint32_t sIdx0 = (c1_32 * 2U) * hkWk + revHw;
                                const uint32_t sIdx1 = (c1_32 * 2U + 1U) * hkWk + revHw;
                                CallRepackA16W8Pair(
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + ubDstOff + (c1_32 * pkN1 + p) * 512U),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + (sIdx0 >> 1) * n1G * 512U),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + (sIdx1 >> 1) * n1G * 512U),
                                    2U, ((sIdx0 & 1U) << 1) | (sIdx1 & 1U));
                            }
                        }
                    } else {
                        callZero256B(ubDstOff, (outBytes + 255U) / 256U);
#if CONVT52_STATIC_MODE
                        constexpr uint32_t kDstC1StepC = (AlignUpUbFix(TilingT::sh * TilingT::sw * TilingT::cin_g) / 16U) * 128U;
                        constexpr uint32_t kSrcC1StepC = TilingT::hk * TilingT::wk * ((TilingT::cin_g + 15U) / 16U) * 128U;
                        for (uint32_t p = 0U; p < nPhases; ++p) {
                            const uint32_t kh = phArr[p].kh_max;
                            const uint32_t kw = phArr[p].kw_max;
                            const uint32_t revHw = (hk - 1U - kh) * wk + (wk - 1U - kw);
                            const uint32_t srcK0 = revHw >> 1;
                            const uint32_t srcHalf0 = revHw & 1U;
                            const uint32_t srcIdx1 = hkWk + revHw;
                            const uint32_t srcK1 = srcIdx1 >> 1;
                            const uint32_t srcHalf1 = srcIdx1 & 1U;
                            const uint32_t dstRowAbs = p * curNReal;
                            const uint32_t dstN1 = dstRowAbs / 16U;
                            const uint32_t dstRowIn = dstRowAbs % 16U;
                            const uint32_t firstPart = ((16U - dstRowIn) < curNReal) ? (16U - dstRowIn) : curNReal;
                            const uint32_t secondPart = curNReal - firstPart;
                            auto* pSrc0 = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + kUbSrcOff + srcK0 * n1G * 512U + srcHalf0 * 16U);
                            auto* pSrc1 = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + kUbSrcOff + srcK1 * n1G * 512U + srcHalf1 * 16U);
                            auto* pDst0 = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + dstN1 * 512U + dstRowIn * 32U);
                            auto* pDst1 = pDst0 + 4U;
                            VF_CALL<VfScatterA16W8PairC1<kDstC1StepC, kSrcC1StepC>>(
                                pDst0, pSrc0, pDst1, pSrc1, c1_32_tot, firstPart);
                            if (secondPart > 0U) {
                                auto* pDst0b = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (dstN1 + 1U) * 512U);
                                VF_CALL<VfScatterA16W8PairC1<kDstC1StepC, kSrcC1StepC>>(
                                    pDst0b, pSrc0 + firstPart * 8U, pDst0b + 4U, pSrc1 + firstPart * 8U, c1_32_tot, secondPart);
                            }
                        }
#else
                        for (uint32_t c1_32 = 0U; c1_32 < c1_32_tot; ++c1_32) {
                            for (uint32_t halfDst = 0U; halfDst < 2U; ++halfDst) {
                                const uint32_t c1a = c1_32 * 2U + halfDst;
                                for (uint32_t p = 0U; p < nPhases; ++p) {
                                    const uint32_t kh = phArr[p].kh_max;
                                    const uint32_t kw = phArr[p].kw_max;
                                    const uint32_t revHw = (hk - 1U - kh) * wk + (wk - 1U - kw);
                                    const uint32_t srcIdx = c1a * hkWk + revHw;
                                    const uint32_t srcK = srcIdx >> 1;
                                    const uint32_t srcHalf = srcIdx & 1U;
                                    const uint32_t dstRowAbs = p * curNReal;
                                    const uint32_t dstN1 = dstRowAbs / 16U;
                                    const uint32_t dstRowIn = dstRowAbs % 16U;
                                    VF_CALL<VfScatterA16W8Rows>(
                                        reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (c1_32 * pkN1 + dstN1) * 512U),
                                        halfDst, dstRowIn,
                                        reinterpret_cast<__ubuf__ uint32_t*>(ub0 + kUbSrcOff + srcK * n1G * 512U),
                                        srcHalf, curNReal);
                                }
                            }
                        }
#endif
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    CopyUbToL1(l1WBase, ubDstOff, outBytes);
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    return;
                }
            } else {
                const uint32_t bboxHw = bboxKh * bboxKw;
                const uint32_t pkN1 = packedN16 / 16U;
                const uint32_t outBytes = (coutAlign / kC0B) * bboxHw * pkN1 * 512U;
                if constexpr (!kFilterIsFz) {
                    zeroL1Bytes(l1WBase, outBytes);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    const uint64_t gWBase = static_cast<uint64_t>(gCur) * coutG * hkWk * cinG;
                    for (uint32_t p = 0U; p < nPhases; ++p) {
                        const ConvT52PhaseDesc& pd = phArr[p];
                        if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                            continue;
                        }
                        const uint32_t dr0 = static_cast<uint32_t>(bboxQh - static_cast<int32_t>(pd.qh_max));
                        const uint32_t dc0 = static_cast<uint32_t>(bboxQw - static_cast<int32_t>(pd.qw_max));
                        for (uint32_t th = 0U; th < pd.sub_kh; ++th) {
                            const uint32_t kh = pd.kh_max - th * pd.step_kh;
                            const uint32_t br = dr0 + th * pd.sub_dilh;
                            for (uint32_t tw = 0U; tw < pd.sub_kw; ++tw) {
                                const uint32_t kw = pd.kw_max - tw * pd.step_kw;
                                const uint32_t bc = dc0 + tw * pd.sub_dilw;
                                const uint32_t bSlot = br * bboxKw + bc;
                                const uint32_t dstOff = l1WBase + (bSlot * packedN16 + p * curNReal) * 32U;
                                CopyDn2Nz<WgtT>(dstOff, gW + gWBase + static_cast<uint64_t>(kh * wk + kw) * cinG,
                                                static_cast<uint16_t>(curNReal), gCoutReal,
                                                static_cast<uint64_t>(hkWk) * cinG, static_cast<uint16_t>(bboxHw * packedN16));
                            }
                        }
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                    repackL1W_A16W8_Ndhwc(l1WBase, bboxHw, pkN1);
                    return;
                } else {
                    const uint32_t c1_32_tot = coutAlign / 32U;
                    const uint32_t fzK1B = c1_32_tot * hkWk;
                    const uint64_t gWBase = static_cast<uint64_t>(gCur) * fzK1B * n1G * 512U;
                    const uint32_t ubDstOff = 112U * 1024U + 256U;
                    CopyGmToUbPad<WgtT>(0U, gW + gWBase, static_cast<uint16_t>(fzK1B),
                                        n1G * 512U, static_cast<uint64_t>(n1G) * 512U, n1G * 512U);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    callZero256B(ubDstOff, (outBytes + 255U) / 256U);
#if CONVT52_STATIC_MODE
                    constexpr uint32_t kDstC1StepD =
                        (TilingT::bbox_kh * TilingT::bbox_kw) *
                        (AlignUpUbFix(TilingT::sh * TilingT::sw * TilingT::cin_g) / 16U) * 128U;
                    constexpr uint32_t kSrcC1StepD =
                        TilingT::hk * TilingT::wk * ((TilingT::cin_g + 15U) / 16U) * 128U;
                    for (uint32_t p = 0U; p < nPhases; ++p) {
                        const ConvT52PhaseDesc& pd = phArr[p];
                        if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                            continue;
                        }
                        const uint32_t dr0 = static_cast<uint32_t>(bboxQh - static_cast<int32_t>(pd.qh_max));
                        const uint32_t dc0 = static_cast<uint32_t>(bboxQw - static_cast<int32_t>(pd.qw_max));
                        const uint32_t dstRowAbs = p * curNReal;
                        const uint32_t dstN1 = dstRowAbs / 16U;
                        const uint32_t dstRowIn = dstRowAbs % 16U;
                        const uint32_t firstPart = ((16U - dstRowIn) < curNReal) ? (16U - dstRowIn) : curNReal;
                        const uint32_t secondPart = curNReal - firstPart;
                        for (uint32_t th = 0U; th < pd.sub_kh; ++th) {
                            const uint32_t kh = pd.kh_max - th * pd.step_kh;
                            const uint32_t br = dr0 + th * pd.sub_dilh;
                            for (uint32_t tw = 0U; tw < pd.sub_kw; ++tw) {
                                const uint32_t kw = pd.kw_max - tw * pd.step_kw;
                                const uint32_t bc = dc0 + tw * pd.sub_dilw;
                                const uint32_t bSlot = br * bboxKw + bc;
                                const uint32_t dstK0 = bSlot >> 1;
                                const uint32_t dstHalf0 = bSlot & 1U;
                                const uint32_t dstIdx1 = bboxHw + bSlot;
                                const uint32_t dstK1 = dstIdx1 >> 1;
                                const uint32_t dstHalf1 = dstIdx1 & 1U;
                                const uint32_t revHw = (hk - 1U - kh) * wk + (wk - 1U - kw);
                                const uint32_t srcK0 = revHw >> 1;
                                const uint32_t srcHalf0 = revHw & 1U;
                                const uint32_t srcIdx1 = hkWk + revHw;
                                const uint32_t srcK1 = srcIdx1 >> 1;
                                const uint32_t srcHalf1 = srcIdx1 & 1U;
                                auto* pSrc0 = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + srcK0 * n1G * 512U + srcHalf0 * 16U);
                                auto* pSrc1 = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + srcK1 * n1G * 512U + srcHalf1 * 16U);
                                auto* pDst0 = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (dstK0 * pkN1 + dstN1) * 512U + dstRowIn * 32U + dstHalf0 * 16U);
                                auto* pDst1 = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (dstK1 * pkN1 + dstN1) * 512U + dstRowIn * 32U + dstHalf1 * 16U);
                                VF_CALL<VfScatterA16W8PairC1<kDstC1StepD, kSrcC1StepD>>(
                                    pDst0, pSrc0, pDst1, pSrc1, c1_32_tot, firstPart);
                                if (secondPart > 0U) {
                                    auto* pDst0b = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (dstK0 * pkN1 + dstN1 + 1U) * 512U + dstHalf0 * 16U);
                                    auto* pDst1b = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (dstK1 * pkN1 + dstN1 + 1U) * 512U + dstHalf1 * 16U);
                                    VF_CALL<VfScatterA16W8PairC1<kDstC1StepD, kSrcC1StepD>>(
                                        pDst0b, pSrc0 + firstPart * 8U, pDst1b, pSrc1 + firstPart * 8U, c1_32_tot, secondPart);
                                }
                            }
                        }
                    }
#else
                    const uint32_t nC1a = c1_32_tot * 2U;
                    for (uint32_t c1a = 0U; c1a < nC1a; ++c1a) {
                        for (uint32_t p = 0U; p < nPhases; ++p) {
                            const ConvT52PhaseDesc& pd = phArr[p];
                            if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                                continue;
                            }
                            const uint32_t dr0 = static_cast<uint32_t>(bboxQh - static_cast<int32_t>(pd.qh_max));
                            const uint32_t dc0 = static_cast<uint32_t>(bboxQw - static_cast<int32_t>(pd.qw_max));
                            const uint32_t dstRowAbs = p * curNReal;
                            const uint32_t dstN1 = dstRowAbs / 16U;
                            const uint32_t dstRowIn = dstRowAbs % 16U;
                            const uint32_t firstPart = ((16U - dstRowIn) < curNReal) ? (16U - dstRowIn) : curNReal;
                            const uint32_t secondPart = curNReal - firstPart;
                            for (uint32_t th = 0U; th < pd.sub_kh; ++th) {
                                const uint32_t kh = pd.kh_max - th * pd.step_kh;
                                const uint32_t br = dr0 + th * pd.sub_dilh;
                                for (uint32_t tw = 0U; tw < pd.sub_kw; ++tw) {
                                    const uint32_t kw = pd.kw_max - tw * pd.step_kw;
                                    const uint32_t bc = dc0 + tw * pd.sub_dilw;
                                    const uint32_t bSlot = br * bboxKw + bc;
                                    const uint32_t dstIdx = c1a * bboxHw + bSlot;
                                    const uint32_t dstK = dstIdx >> 1;
                                    const uint32_t dstHalf = dstIdx & 1U;
                                    const uint32_t revHw = (hk - 1U - kh) * wk + (wk - 1U - kw);
                                    const uint32_t srcIdx = c1a * hkWk + revHw;
                                    const uint32_t srcK = srcIdx >> 1;
                                    const uint32_t srcHalf = srcIdx & 1U;
                                    __ubuf__ uint32_t* pSrcFrac = reinterpret_cast<__ubuf__ uint32_t*>(ub0 + srcK * n1G * 512U);
                                    VF_CALL<VfScatterA16W8Rows>(
                                        reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (dstK * pkN1 + dstN1) * 512U),
                                        dstHalf, dstRowIn, pSrcFrac, srcHalf, firstPart);
                                    if (secondPart > 0U) {
                                        VF_CALL<VfScatterA16W8Rows>(
                                            reinterpret_cast<__ubuf__ uint32_t*>(ub0 + ubDstOff + (dstK * pkN1 + dstN1 + 1U) * 512U),
                                            dstHalf, 0U, pSrcFrac + firstPart * 8U, srcHalf, secondPart);
                                    }
                                }
                            }
                        }
                    }
#endif
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    CopyUbToL1(l1WBase, ubDstOff, outBytes);
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    return;
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            return;
        }

        // Standard multi-phase weight loading into L1 (NHWC or VSEL A16W8 FZ!)
        if constexpr (!kFilterIsFz) {
            const uint64_t gWBase = static_cast<uint64_t>(gCur) * coutG * hkWk * cinG + (cStart + cLocOff);
            for (uint32_t p = 0U; p < nPhases; ++p) {
                const ConvT52PhaseDesc& pd = phArr[p];
                if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                    continue;
                }
                const uint32_t nTaps = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
                const uint32_t pL1Off = l1WBase + pd.w_off_bytes;
                if (curNReal < curNPad16) {
                    zeroL1Bytes(pL1Off, (coutAlign / kC0B) * nTaps * curN1 * 512U);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                } else {
                    preZeroTrailingC1b(pL1Off, nTaps, curNPad16, gCoutReal);
                }
                uint32_t tapIdx = 0U;
                for (uint32_t th = 0U; th < pd.sub_kh; ++th) {
                    const uint32_t kh = pd.kh_max - th * pd.step_kh;
                    for (uint32_t tw = 0U; tw < pd.sub_kw; ++tw) {
                        const uint32_t kw = pd.kw_max - tw * pd.step_kw;
                        CopyDn2Nz<WgtT>(pL1Off + tapIdx * curNPad16 * 32U,
                                        gW + gWBase + static_cast<uint64_t>(kh * wk + kw) * cinG,
                                        static_cast<uint16_t>(curNReal), gCoutReal,
                                        static_cast<uint64_t>(hkWk) * cinG, static_cast<uint16_t>(nTaps * curNPad16));
                        ++tapIdx;
                    }
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            if constexpr (kIsA16W8) {
                for (uint32_t p = 0U; p < nPhases; ++p) {
                    const ConvT52PhaseDesc& pd = phArr[p];
                    if (pd.sub_kh > 0U && pd.sub_kw > 0U) {
                        repackL1W_A16W8_Ndhwc(l1WBase + pd.w_off_bytes,
                                              static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw, curN1);
                    }
                }
            }
        } else {
            constexpr uint32_t kUbSrcOff = 256U;
            constexpr uint32_t kUbDstOff = 116U * 1024U;
            const uint32_t c1_32_tot = coutAlign / 32U;
            const uint32_t validN1 = (curNReal + 15U) / 16U;
            const uint32_t bytesPerC1 = hkWk * curN1 * 512U;
            uint32_t c1Chunk = (112U * 1024U) / bytesPerC1;
            if (c1Chunk == 0U) {
                c1Chunk = 1U;
            }
            if (c1Chunk > c1_32_tot) {
                c1Chunk = c1_32_tot;
            }
            const uint64_t gWGrpOff = static_cast<uint64_t>(gCur) * c1_32_tot * hkWk * n1G * 512U;
            const uint32_t kStrideBytes = curN1 * 512U;
            const uint32_t vecsPerK = curN1 * 2U;

            for (uint32_t c1Start = 0U; c1Start < c1_32_tot; c1Start += c1Chunk) {
                const uint32_t curC1 = ((c1_32_tot - c1Start) < c1Chunk) ? (c1_32_tot - c1Start) : c1Chunk;
                const uint32_t srcK1Cnt = curC1 * hkWk;
                const uint64_t srcOff = gWGrpOff + (static_cast<uint64_t>(c1Start) * hkWk * n1G + absN1Start) * 512U;
                if (validN1 < curN1) {
                    callZero256B(kUbSrcOff, (srcK1Cnt * curN1 * 512U) / 256U);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
                CopyGmToUbPad<WgtT>(kUbSrcOff, gW + srcOff, static_cast<uint16_t>(srcK1Cnt),
                                    validN1 * 512U, static_cast<uint64_t>(n1G) * 512U, curN1 * 512U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

#if CONVT52_STATIC_MODE
                constexpr uint32_t kStaticPhCount = isLargeStride ? 0U : (TilingT::sh * TilingT::sw);
                RepackA16W8AllPhasesStatic<TilingT, 0U, kStaticPhCount>(
                    ub0, kUbSrcOff, kUbDstOff, l1WBase, c1Start, curC1, curN1);
#else
                for (uint32_t p = 0U; p < nPhases; ++p) {
                    const ConvT52PhaseDesc& pd = phArr[p];
                    if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                        continue;
                    }
                    const uint32_t nTaps = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
                    const uint32_t nC1a = curC1 * 2U;
                    uint32_t hasPending = 0U;
                    uint32_t pendSrcK = 0U;
                    uint32_t pendHalf = 0U;
                    uint32_t dstPair = 0U;
                    for (uint32_t c1a = 0U; c1a < nC1a; ++c1a) {
                        const uint32_t c1aBase = c1a * hkWk;
                        for (uint32_t th = 0U; th < pd.sub_kh; ++th) {
                            const uint32_t kh = pd.kh_max - th * pd.step_kh;
                            const uint32_t revRow = (hk - 1U - kh) * wk;
                            for (uint32_t tw = 0U; tw < pd.sub_kw; ++tw) {
                                const uint32_t kw = pd.kw_max - tw * pd.step_kw;
                                const uint32_t srcIdx = c1aBase + revRow + (wk - 1U - kw);
                                const uint32_t curSrcK = srcIdx >> 1;
                                const uint32_t curHalf = srcIdx & 1U;
                                if (!hasPending) {
                                    pendSrcK = curSrcK;
                                    pendHalf = curHalf;
                                    hasPending = 1U;
                                } else {
                                    CallRepackA16W8Pair(
                                        reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbDstOff + dstPair * kStrideBytes),
                                        reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + pendSrcK * kStrideBytes),
                                        reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbSrcOff + curSrcK * kStrideBytes),
                                        vecsPerK, (pendHalf << 1) | curHalf);
                                    ++dstPair;
                                    hasPending = 0U;
                                }
                            }
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    const uint32_t chunkOutBytes = curC1 * nTaps * curN1 * 512U;
                    const uint32_t dstL1Off = l1WBase + pd.w_off_bytes + c1Start * nTaps * curN1 * 512U;
                    CopyUbToL1(dstL1Off, kUbDstOff, chunkOutBytes);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
#endif
                if (c1Start + curC1 < c1_32_tot) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
            }
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID4);
        }
    };

    // Helper: horizontal interleave (sW in {1,2,3,4}) for 1 vertical phase row-block (NCDHW)
    auto runHorizIntlv = [&](__ubuf__ IntlvT* dstTmp, __ubuf__ uint8_t* ubInBase,
                             uint32_t inChBytes, uint32_t nCh, uint32_t ubM, uint32_t validM, uint32_t dstChElems) __aicore__ {
        CT_IF (sW == 1U) {
            (void)dstTmp; (void)ubInBase; (void)inChBytes; (void)nCh; (void)ubM; (void)validM; (void)dstChElems;
            return;
        } else CT_IF (sW == 2U) {
            VF_CALL<VfIntlv2<IntlvT, kOutIsHalf>>(
                dstTmp,
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase),
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase + inChBytes),
                nCh, ubM / kVecElems);
        } else CT_IF (sW == 3U) {
            const uint32_t validChunks128 = (validM + 127U) / 128U;
            VF_CALL<VfIntlv3<IntlvT, kOutIsHalf>>(
                dstTmp,
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase),
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase + inChBytes),
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase + 2U * inChBytes),
                nCh, validChunks128, ubM, dstChElems);
        } else CT_IF (sW == 4U) {
            VF_CALL<VfIntlv4<IntlvT, kOutIsHalf>>(
                dstTmp,
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase),
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase + inChBytes),
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase + 2U * inChBytes),
                reinterpret_cast<__ubuf__ IntlvT*>(ubInBase + 3U * inChBytes),
                nCh, ubM / kVecElems);
        }
    };

    // Helper: vertical H-row pack (NCDHW, sH in {1,2,3,4})
    auto runPackH = [&](__ubuf__ IntlvT* pPackDst, __ubuf__ uint8_t* pSrcBase, uint32_t srcSlotBytes,
                        uint32_t nCh, uint32_t curRows, uint32_t srcChElems, uint32_t chPackElems,
                        uint32_t dropLast) __aicore__ {
        CT_CONST uint32_t rowBytes = wi * sizeof(OutT);
        CT_CONST uint32_t srcRowBytes = sW * xbTotal * sizeof(OutT);
        CT_CONST bool alignSrcOk = ((srcRowBytes & 31U) == 0U);
        const uint32_t srcRowU32 = srcRowBytes / 4U;
        const uint32_t srcChU32 = (srcChElems * sizeof(OutT)) / 4U;
        const uint32_t dstChU32 = (chPackElems * sizeof(OutT)) / 4U;
#if CONVT52_STATIC_MODE
        constexpr bool kLong = (rowBytes > 256U);
        constexpr bool kSingleFull = (rowBytes > 256U && rowBytes <= 512U);
        constexpr bool kHasTail = ((wi % kVecElems) != 0U);
        constexpr bool kMayDropLast = ((hi % sH) != 0U);
        if constexpr (!usePackH || kOutIsNdhwc || isLargeStride) {
            (void)pPackDst; (void)pSrcBase; (void)srcSlotBytes; (void)nCh;
            (void)curRows; (void)srcChElems; (void)chPackElems; (void)dropLast;
            (void)srcRowU32; (void)srcChU32; (void)dstChU32; (void)kLong; (void)kSingleFull; (void)kHasTail; (void)kMayDropLast;
            return;
        } else if constexpr (sH == 1U) {
            if constexpr (!kLong) {
                if ((curRows & 1U) == 0U) {
                    VF_CALL<VfPackH1<IntlvT, false, false, false>>(
                        pPackDst, reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase),
                        nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                } else {
                    VF_CALL<VfPackH1<IntlvT, false, false, true>>(
                        pPackDst, reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase),
                        nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                }
            } else {
                VF_CALL<VfPackH1<IntlvT, true, kHasTail, false>>(
                    pPackDst, reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase),
                    nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            }
        } else if constexpr (sH == 2U) {
            if constexpr (alignSrcOk && ((rowBytes & 31U) == 0U)) {
                auto* d32 = reinterpret_cast<__ubuf__ uint32_t*>(pPackDst);
                auto* s0 = reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase);
                auto* s1 = reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase + srcSlotBytes);
                if constexpr (kMayDropLast) {
                    if (dropLast) {
                        VF_CALL<VfPackH2Align<rowBytes / 4U, true>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    } else {
                        VF_CALL<VfPackH2Align<rowBytes / 4U, false>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    }
                } else {
                    VF_CALL<VfPackH2Align<rowBytes / 4U, false>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                }
            } else {
                auto* s0 = reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase);
                auto* s1 = reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + srcSlotBytes);
                if constexpr (kMayDropLast) {
                    if (dropLast) {
                        if constexpr (kLong && !kSingleFull) {
                            if (curRows > 1U) {
                                VF_CALL<VfPackH2<IntlvT, kPackContig, true, kHasTail, false, false>>(
                                    pPackDst, s0, s1, nCh, curRows - 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                            }
                            VF_CALL<VfPackH1<IntlvT, true, kHasTail, false>>(
                                pPackDst + 2U * (curRows - 1U) * wi, s0 + (curRows - 1U) * (sW * xbTotal),
                                nCh, 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                        } else {
                            VF_CALL<VfPackH2<IntlvT, kPackContig, kLong, kHasTail, true, kSingleFull>>(
                                pPackDst, s0, s1, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                        }
                    } else {
                        VF_CALL<VfPackH2<IntlvT, kPackContig, kLong, kHasTail, false, kSingleFull>>(
                            pPackDst, s0, s1, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                    }
                } else {
                    VF_CALL<VfPackH2<IntlvT, kPackContig, kLong, kHasTail, false, kSingleFull>>(
                        pPackDst, s0, s1, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                }
            }
        } else if constexpr (sH == 3U) {
            if constexpr (alignSrcOk && (rowBytes == 32U || rowBytes == 64U || rowBytes == 128U || rowBytes == 256U)) {
                VF_CALL<VfPackH3Align<rowBytes / 4U>>(
                    reinterpret_cast<__ubuf__ uint32_t*>(pPackDst),
                    reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase),
                    reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase + srcSlotBytes),
                    reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase + 2U * srcSlotBytes),
                    nCh, curRows, srcRowU32, srcChU32, dstChU32);
            } else {
                VF_CALL<VfPackH3<IntlvT, kPackContig, kLong, kHasTail>>(
                    pPackDst, reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase),
                    reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + srcSlotBytes),
                    reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + 2U * srcSlotBytes),
                    nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            }
        } else {
            if constexpr (alignSrcOk && (rowBytes == 32U || rowBytes == 64U || rowBytes == 128U || rowBytes == 256U)) {
                VF_CALL<VfPackH4Align<rowBytes / 4U>>(
                    reinterpret_cast<__ubuf__ uint32_t*>(pPackDst),
                    reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase),
                    reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase + srcSlotBytes),
                    reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase + 2U * srcSlotBytes),
                    reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase + 3U * srcSlotBytes),
                    nCh, curRows, srcRowU32, srcChU32, dstChU32);
            } else {
                VF_CALL<VfPackH4<IntlvT, kPackContig, kLong, kHasTail>>(
                    pPackDst, reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase),
                    reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + srcSlotBytes),
                    reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + 2U * srcSlotBytes),
                    reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + 3U * srcSlotBytes),
                    nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            }
        }
#else
        if (!usePackH || kOutIsNdhwc || isLargeStride) {
            return;
        }
        const bool isLong = (rowBytes > 256U);
        const bool hasTail = ((wi % kVecElems) != 0U);
        auto* s0T = reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase);
        auto* s1T = reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + srcSlotBytes);
        auto* s2T = reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + 2U * srcSlotBytes);
        auto* s3T = reinterpret_cast<__ubuf__ IntlvT*>(pSrcBase + 3U * srcSlotBytes);
        if (sH == 1U) {
            if (!isLong) {
                if ((curRows & 1U) == 0U) {
                    VF_CALL<VfPackH1<IntlvT, false, false, false>>(pPackDst, s0T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                } else {
                    VF_CALL<VfPackH1<IntlvT, false, false, true>>(pPackDst, s0T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                }
            } else if (hasTail) {
                VF_CALL<VfPackH1<IntlvT, true, true>>(pPackDst, s0T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            } else {
                VF_CALL<VfPackH1<IntlvT, true, false>>(pPackDst, s0T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            }
        } else if (sH == 2U) {
            if (alignSrcOk && (rowBytes == 32U || rowBytes == 64U || rowBytes == 128U || rowBytes == 256U)) {
                auto* d32 = reinterpret_cast<__ubuf__ uint32_t*>(pPackDst);
                auto* s0 = reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase);
                auto* s1 = reinterpret_cast<__ubuf__ uint32_t*>(pSrcBase + srcSlotBytes);
                if (dropLast) {
                    if (rowBytes == 32U) VF_CALL<VfPackH2Align<8U, true>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    else if (rowBytes == 64U) VF_CALL<VfPackH2Align<16U, true>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    else if (rowBytes == 128U) VF_CALL<VfPackH2Align<32U, true>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    else VF_CALL<VfPackH2Align<64U, true>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                } else {
                    if (rowBytes == 32U) VF_CALL<VfPackH2Align<8U, false>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    else if (rowBytes == 64U) VF_CALL<VfPackH2Align<16U, false>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    else if (rowBytes == 128U) VF_CALL<VfPackH2Align<32U, false>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                    else VF_CALL<VfPackH2Align<64U, false>>(d32, s0, s1, nCh, curRows, srcRowU32, srcChU32, dstChU32);
                }
            } else if (dropLast) {
                if (!isLong) {
                    if (kPackContig) VF_CALL<VfPackH2<IntlvT, true, false, false, true>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                    else VF_CALL<VfPackH2<IntlvT, false, false, false, true>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                } else if (hasTail) {
                    if (curRows > 1U) {
                        if (kPackContig) VF_CALL<VfPackH2<IntlvT, true, true, true, false>>(pPackDst, s0T, s1T, nCh, curRows - 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                        else VF_CALL<VfPackH2<IntlvT, false, true, true, false>>(pPackDst, s0T, s1T, nCh, curRows - 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                    }
                    VF_CALL<VfPackH1<IntlvT, true, true, false>>(
                        pPackDst + 2U * (curRows - 1U) * wi, s0T + (curRows - 1U) * (sW * xbTotal),
                        nCh, 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                } else {
                    if (curRows > 1U) {
                        if (kPackContig) VF_CALL<VfPackH2<IntlvT, true, true, false, false>>(pPackDst, s0T, s1T, nCh, curRows - 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                        else VF_CALL<VfPackH2<IntlvT, false, true, false, false>>(pPackDst, s0T, s1T, nCh, curRows - 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                    }
                    VF_CALL<VfPackH1<IntlvT, true, false, false>>(
                        pPackDst + 2U * (curRows - 1U) * wi, s0T + (curRows - 1U) * (sW * xbTotal),
                        nCh, 1U, wi, sW * xbTotal, srcChElems, chPackElems);
                }
            } else {
                if (!isLong) {
                    if (kPackContig) VF_CALL<VfPackH2<IntlvT, true, false, false, false>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                    else VF_CALL<VfPackH2<IntlvT, false, false, false, false>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                } else if (hasTail) {
                    if (kPackContig) VF_CALL<VfPackH2<IntlvT, true, true, true, false>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                    else VF_CALL<VfPackH2<IntlvT, false, true, true, false>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                } else {
                    if (kPackContig) VF_CALL<VfPackH2<IntlvT, true, true, false, false>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                    else VF_CALL<VfPackH2<IntlvT, false, true, false, false>>(pPackDst, s0T, s1T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                }
            }
        } else if (sH == 3U) {
            if (!isLong) {
                if (kPackContig) VF_CALL<VfPackH3<IntlvT, true, false, false>>(pPackDst, s0T, s1T, s2T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                else VF_CALL<VfPackH3<IntlvT, false, false, false>>(pPackDst, s0T, s1T, s2T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            } else if (hasTail) {
                if (kPackContig) VF_CALL<VfPackH3<IntlvT, true, true, true>>(pPackDst, s0T, s1T, s2T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                else VF_CALL<VfPackH3<IntlvT, false, true, true>>(pPackDst, s0T, s1T, s2T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            } else {
                if (kPackContig) VF_CALL<VfPackH3<IntlvT, true, true, false>>(pPackDst, s0T, s1T, s2T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                else VF_CALL<VfPackH3<IntlvT, false, true, false>>(pPackDst, s0T, s1T, s2T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            }
        } else {
            if (!isLong) {
                if (kPackContig) VF_CALL<VfPackH4<IntlvT, true, false, false>>(pPackDst, s0T, s1T, s2T, s3T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                else VF_CALL<VfPackH4<IntlvT, false, false, false>>(pPackDst, s0T, s1T, s2T, s3T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            } else if (hasTail) {
                if (kPackContig) VF_CALL<VfPackH4<IntlvT, true, true, true>>(pPackDst, s0T, s1T, s2T, s3T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                else VF_CALL<VfPackH4<IntlvT, false, true, true>>(pPackDst, s0T, s1T, s2T, s3T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            } else {
                if (kPackContig) VF_CALL<VfPackH4<IntlvT, true, true, false>>(pPackDst, s0T, s1T, s2T, s3T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
                else VF_CALL<VfPackH4<IntlvT, false, true, false>>(pPackDst, s0T, s1T, s2T, s3T, nCh, curRows, wi, sW * xbTotal, srcChElems, chPackElems);
            }
        }
#endif
    };

    CT_CONST uint32_t hwIn = ho * wo;
    CT_CONST uint32_t hwOut = hi * wi;
    CT_CONST uint32_t dHwIn = depth * hwIn;
    CT_CONST uint32_t dHwOut = depth * hwOut;
    CT_CONST bool effHasBias = hasBias || kNeedOffsetComp;
    const uint32_t nBlk = (nBlkCfg < cinCoreAlign16) ? nBlkCfg : cinCoreAlign16;
    const uint32_t totalWorkRows = stackBatches ? (bCnt * ybTotal) : ybTotal;

    uint32_t ybStartCore = 0U, ybCntCore = 0U;
    if (stackBatches) {
        ybStartCore = 0U;
        ybCntCore = totalWorkRows;
    } else {
        SplitEven(ybTotal, mDim, mIdx, ybStartCore, ybCntCore);
    }
    if (ybCntCore == 0U) {
        return;
    }

    uint32_t maxNegQwDev = 0U;
    CT_IF (hasNegQw && !isLargeStride) {
        for (uint32_t p = 0U; p < nPhases; ++p) {
            if (phArr[p].sub_kh > 0U && phArr[p].sub_kw > 0U && phArr[p].qw_max < 0) {
                const uint32_t ws = static_cast<uint32_t>(-phArr[p].qw_max);
                if (ws > maxNegQwDev) {
                    maxNegQwDev = ws;
                }
            }
        }
    }

    // Asymmetric A8W8 (offset_x != 0) initialization & per-phase stride-hole bias compensation helpers.
    // On phase p, stride-inserted holes equal offset_x in full-kernel Conv3D, so phase p misses:
    //   delta_p[c] = offset_x * (S_all[c] - S_p[c]), and empty phases miss offset_x * S_all[c].
    if constexpr (std::is_same<ActT, int8_t>::value && std::is_same<WgtT, int8_t>::value) {
        CT_IF (kNeedOffsetComp) {
            const uint32_t oxByte = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(offsetX)));
            const int32_t oxPack = static_cast<int32_t>(oxByte * 0x01010101U);
            VF_CALL<VfFillI32>(reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbTmpSmOff), oxPack, 2U);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CopyUbToL1(kL1OxScratch, kUbTmpSmOff, 512U);
            PipeBarrier<PIPE_ALL>();
        }
    }

    auto computeOxSumFromL1W = [&](uint32_t l1WOff, uint32_t nTaps, uint32_t bStart16,
                                   uint32_t bRowStride16, uint32_t nTotalPad, uint32_t ubDstOff) __aicore__ {
        if constexpr (std::is_same<ActT, int8_t>::value && std::is_same<WgtT, int8_t>::value) {
            const uint32_t kTotal = coutAlign * nTaps;
            if (nTotalPad == 0U || kTotal == 0U) {
                return;
            }
            const uint32_t kTotalFracs = kTotal / 32U;
            const uint32_t kStepL0A = (kTotalFracs < 64U) ? kTotalFracs : 64U;
            LocalTensor<ActT> l1OxT(TPosition::A1, kL1OxScratch, 1048576U);
            LocalTensor<WgtT> l1WT(TPosition::B1, l1WOff, 1048576U);
            LocalTensor<ActT> l0AT(TPosition::A2, 0U, 65536U);
            // Broadcast 1 fractal of offsetX once into L0A (srcStride=0); reused read-only across all N & K chunks.
            LoadData(l0AT, l1OxT, LoadData2DParamsV2(0, 0, 1, static_cast<uint16_t>(kStepL0A), 0, 1, false, 0));
            uint32_t kStepIdx = 0U;
            uint32_t ncIdx = 0U;
            for (uint32_t nc = 0U; nc < nTotalPad; nc += 256U, ++ncIdx) {
                const uint32_t curNC = ((nTotalPad - nc) < 256U) ? (nTotalPad - nc) : 256U;
                const uint32_t curN1 = curNC / 16U;
                const uint32_t kChunk = (64U / curN1) * 32U;
                const uint32_t l0cSlot = ncIdx & 1U;
                const uint32_t l0cOff32 = l0cSlot * 4096U;
                const event_t evC = (l0cSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                for (uint32_t kOff = 0U; kOff < kTotal; kOff += kChunk) {
                    const uint32_t curK = ((kTotal - kOff) < kChunk) ? (kTotal - kOff) : kChunk;
                    const uint32_t l0bBuf = kStepIdx & 1U;
                    const event_t evB = (l0bBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                    if (kStepIdx >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evB);
                    }
                    LocalTensor<WgtT> l0BT(TPosition::B2, l0bBuf * 32768U, 65536U);
                    LoadData(l0BT, l1WT, LoadData2DParamsV2(
                        static_cast<uint16_t>(bStart16 + nc / 16U), static_cast<uint16_t>(kOff / 32U),
                        static_cast<uint16_t>(curN1), static_cast<uint16_t>(curK / 32U),
                        static_cast<uint16_t>(bRowStride16), static_cast<uint16_t>(curN1), false, 0));
                    SetFlag<HardEvent::MTE1_M>(evB);
                    WaitFlag<HardEvent::MTE1_M>(evB);
                    if (kOff == 0U && ncIdx >= 2U) {
                        WaitFlag<HardEvent::FIX_M>(evC);
                    }
                    RunMmad(l0cOff32, 0U, l0bBuf * 32768U, 0U, 16U, static_cast<uint16_t>(curK),
                            static_cast<uint16_t>(curNC), 0U, false, (kOff == 0U), 0U);
                    SetFlag<HardEvent::M_MTE1>(evB);
                    ++kStepIdx;
                }
                SetFlag<HardEvent::M_FIX>(evC);
                WaitFlag<HardEvent::M_FIX>(evC);
                FixpipeL0cToUbI32(
                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + ubDstOff + nc * 4U), l0cOff32,
                    static_cast<uint16_t>(curNC), 1U, static_cast<uint16_t>(curNC), 16U);
                SetFlag<HardEvent::FIX_M>(evC);
            }
            if (kStepIdx >= 1U) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }
            if (kStepIdx >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }
            if (ncIdx >= 1U) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            }
            if (ncIdx >= 2U) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            }
            SetFlag<HardEvent::FIX_V>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_V>(EVENT_ID0);
        } else {
            (void)l1WOff; (void)nTaps; (void)bStart16; (void)bRowStride16; (void)nTotalPad; (void)ubDstOff;
        }
    };

    auto loadPhaseOffsetBiasToBt0 = [&](uint32_t pWOff, uint32_t nTaps, uint32_t bStart16,
                                        uint32_t bRowStride16, uint32_t cLocal, uint32_t curNPad) __aicore__ {
        if constexpr (std::is_same<ActT, int8_t>::value && std::is_same<WgtT, int8_t>::value) {
            const uint32_t nVecs = (curNPad * 4U + 255U) / 256U;
            CopyL1ToUb(kUbTmp2Off, kL1BiasOff + cLocal * 4U, curNPad * 4U);
            SetFlag<HardEvent::MTE1_V>(EVENT_ID0);
            computeOxSumFromL1W(pWOff, nTaps, bStart16, bRowStride16, curNPad, kUbTmp2Off + 1024U);
            WaitFlag<HardEvent::MTE1_V>(EVENT_ID0);
            VF_CALL<VfSubI32>(
                reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbTmp2Off),
                reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbTmp2Off),
                reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbTmp2Off + 1024U),
                nVecs);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CopyUbToL1(kL1BiasTmp, kUbTmp2Off, curNPad * 4U);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            CopyL1ToBT<int32_t>(0U, kL1BiasTmp, curNPad, 0U);
            PipeBarrier<PIPE_ALL>();
        } else {
            (void)pWOff; (void)nTaps; (void)bStart16; (void)bRowStride16; (void)cLocal; (void)curNPad;
        }
    };

    for (uint32_t gi = gStart; gi < gStart + gCnt; ++gi) {
        const uint32_t curCinCore = getGroupCinCore(gi);
        const uint32_t gCoutReal = getGroupCoutReal(gi);
        if (curCinCore == 0U || gCoutReal == 0U) {
            continue;
        }
        const uint32_t curCinAlign16 = kOutIsNdhwc ? AlignUp16(curCinCore) : AlignUpUbFix(curCinCore);
        const uint32_t nTiles = phasePackAllN ? 1U : ((curCinAlign16 + nBlk - 1U) / nBlk);
        const bool btPerPhaseBias =
            kNeedOffsetComp && !phasePackAllN && !isLargeStride && !perPhaseW && weightInL1 &&
            (hi >= sH) && (wi >= sW) && (nPhases * curCinAlign16 <= 1024U);

        loadGroupBiasScale(gi, curCinCore);
        uint32_t curFpcOff = 0U;

        CT_IF (!kNeedOffsetComp) {
            CT_IF (hasEmptyPhase && !phasePackAllN) {
                computeEmptyPhaseConst(curCinCore, hasBias);
            }
            CT_IF (weightInL1 && !perPhaseW) {
                loadMultiPhaseWeights(gi, 0U, curCinCore, curCinAlign16, gCoutReal);
            }
        } else {
            if constexpr (std::is_same<ActT, int8_t>::value && std::is_same<WgtT, int8_t>::value) {
                CT_IF (phasePackAllN) {
                    const uint32_t packedN = nPhases * curCinCore;
                    const uint32_t packedNPad = AlignUpUbFix(packedN);
                    const uint32_t wTaps = (engineId == CONV52_ENGINE_D_POLYPHASE) ? (bboxKh * bboxKw) : 1U;
                    loadMultiPhaseWeights(gi, 0U, curCinCore, curCinAlign16, gCoutReal);
                    callZero256B(512U, 1U);
                    PipeBarrier<PIPE_ALL>();
                    CT_IF (hasBias) {
                        const uint64_t gChOff = static_cast<uint64_t>(gi) * cinG + cStart;
                        CopyGmToUbPad<int32_t>(512U, reinterpret_cast<__gm__ int32_t*>(gBias) + gChOff, 1,
                                               curCinCore * 4U, curCinCore * 4U, AlignUp32(curCinCore * 4U));
                    }
                    PipeBarrier<PIPE_ALL>();
                    computeOxSumFromL1W(l1WBase, wTaps, 0U, packedNPad / 16U, packedNPad, 0U);
                    callZero256B(1024U, 2U);
                    VF_CALL<VfPhasePackOffsetBiasI32>(
                        reinterpret_cast<__ubuf__ int32_t*>(ub0 + 1024U),
                        reinterpret_cast<__ubuf__ int32_t*>(ub0 + 512U),
                        reinterpret_cast<__ubuf__ int32_t*>(ub0),
                        curCinCore, nPhases);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    CopyUbToL1(kL1BiasOff, 1024U, packedNPad * 4U);
                    SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                    CopyL1ToBT<int32_t>(0U, kL1BiasOff, packedNPad, 0U);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    const uint32_t biasVecs = (curCinAlign16 * 4U + 255U) / 256U;
                    const uint32_t strideB = biasVecs * 256U;
                    if (btPerPhaseBias) {
                        loadMultiPhaseWeights(gi, 0U, curCinCore, curCinAlign16, gCoutReal);
                        // Keep all offset-comp buffers at >= 32 KiB so computeEmptyPhaseConst (writes [0..32 KiB)) never overlaps!
                        constexpr uint32_t kUbOrigBiasOff = 32768U;    // 32 KiB (4 KiB)
                        constexpr uint32_t kUbBiasPlusAllOff = 36864U; // 36 KiB (4 KiB)
                        constexpr uint32_t kUbOxPhBaseOff = 40960U;    // 40 KiB (up to 16 * 4 KiB = 64 KiB)
                        constexpr uint32_t kUbBiasPhTmpOff = 106496U;  // 104 KiB (4 KiB)
                        callZero256B(kUbOrigBiasOff, biasVecs);
                        callZero256B(kUbBiasPlusAllOff, biasVecs);
                        PipeBarrier<PIPE_ALL>();
                        CT_IF (hasBias) {
                            CopyL1ToUb(kUbOrigBiasOff, kL1BiasOff, curCinAlign16 * 4U);
                            PipeBarrier<PIPE_ALL>();
                        }
                        for (uint32_t p = 0U; p < nPhases; ++p) {
                            const ConvT52PhaseDesc& pd = phArr[p];
                            if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                                continue;
                            }
                            const uint32_t nTaps = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
                            computeOxSumFromL1W(l1WBase + pd.w_off_bytes, nTaps, 0U, curCinAlign16 / 16U,
                                                curCinAlign16, kUbOxPhBaseOff + p * strideB);
                            VF_CALL<VfAddI32>(
                                reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbBiasPlusAllOff),
                                reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbBiasPlusAllOff),
                                reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbOxPhBaseOff + p * strideB),
                                biasVecs);
                        }
                        // kUbBiasPlusAllOff = origBias + offsetX * S_all
                        VF_CALL<VfAddI32>(
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbBiasPlusAllOff),
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbOrigBiasOff),
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbBiasPlusAllOff),
                            biasVecs);
                        PipeBarrier<PIPE_ALL>();
                        CT_IF (hasEmptyPhase) {
                            CopyUbToL1(kL1BiasOff, kUbBiasPlusAllOff, curCinAlign16 * 4U);
                            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
                            CopyL1ToBT<int32_t>(0U, kL1BiasOff, curCinAlign16, 0U);
                            PipeBarrier<PIPE_ALL>();
                            computeEmptyPhaseConst(curCinCore, true);
                        }
                        // Compute bias_p = biasPlusAll - oxW_p for each phase and pack contiguously into kL1BiasOff -> BT
                        for (uint32_t p = 0U; p < nPhases; ++p) {
                            const ConvT52PhaseDesc& pd = phArr[p];
                            if (pd.sub_kh > 0U && pd.sub_kw > 0U) {
                                VF_CALL<VfSubI32>(
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbBiasPhTmpOff),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbBiasPlusAllOff),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + kUbOxPhBaseOff + p * strideB),
                                    biasVecs);
                                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                CopyUbToL1(kL1BiasOff + p * curCinAlign16 * 4U, kUbBiasPhTmpOff, curCinAlign16 * 4U);
                            } else {
                                CopyUbToL1(kL1BiasOff + p * curCinAlign16 * 4U, kUbBiasPlusAllOff, curCinAlign16 * 4U);
                            }
                            PipeBarrier<PIPE_ALL>();
                        }
                        CopyL1ToBT<int32_t>(0U, kL1BiasOff, nPhases * curCinAlign16, 0U);
                        PipeBarrier<PIPE_ALL>();
                    } else {
                        // General fallback: compute biasPlusAll = origBias + offsetX * S_all over all hk*wk taps
                        // using free L1[0..512 KiB) BEFORE loading weights; keep biasPlusAll in kL1BiasOff.
                        callZero256B(0U, biasVecs);
                        callZero256B(4096U, biasVecs);
                        PipeBarrier<PIPE_ALL>();
                        CT_IF (hasBias) {
                            CopyL1ToUb(0U, kL1BiasOff, curCinAlign16 * 4U);
                            PipeBarrier<PIPE_ALL>();
                        }
                        const uint64_t gWGrpBase = static_cast<uint64_t>(gi) * coutG * hkWk * cinG + cStart;
                        for (uint32_t nc = 0U; nc < curCinCore; nc += 64U) {
                            const uint32_t curN = ((curCinCore - nc) < 64U) ? (curCinCore - nc) : 64U;
                            const uint32_t curNPad = kOutIsNdhwc ? AlignUp16(curN) : AlignUpUbFix(curN);
                            uint32_t tapsBatch = (512U * 1024U) / (coutAlign * curNPad);
                            if (tapsBatch == 0U) {
                                tapsBatch = 1U;
                            }
                            if (tapsBatch > hkWk) {
                                tapsBatch = hkWk;
                            }
                            for (uint32_t t0 = 0U; t0 < hkWk; t0 += tapsBatch) {
                                const uint32_t curTaps = ((hkWk - t0) < tapsBatch) ? (hkWk - t0) : tapsBatch;
                                const uint32_t l1Bytes = (coutAlign / 32U) * curTaps * (curNPad / 16U) * 512U;
                                if (curN < curNPad) {
                                    zeroL1Bytes(0U, l1Bytes);
                                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                                } else {
                                    preZeroTrailingC1b(0U, curTaps, curNPad, gCoutReal);
                                }
                                for (uint32_t ti = 0U; ti < curTaps; ++ti) {
                                    CopyDn2Nz<WgtT>(ti * curNPad * 32U,
                                                    gW + gWGrpBase + nc + static_cast<uint64_t>(t0 + ti) * cinG,
                                                    static_cast<uint16_t>(curN), gCoutReal,
                                                    static_cast<uint64_t>(hkWk) * cinG,
                                                    static_cast<uint16_t>(curTaps * curNPad));
                                }
                                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                                computeOxSumFromL1W(0U, curTaps, 0U, curNPad / 16U, curNPad, 8192U);
                                VF_CALL<VfAddI32>(
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + 4096U + nc * 4U),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + 4096U + nc * 4U),
                                    reinterpret_cast<__ubuf__ int32_t*>(ub0 + 8192U),
                                    1U);
                                PipeBarrier<PIPE_ALL>();
                            }
                        }
                        VF_CALL<VfAddI32>(
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + 4096U),
                            reinterpret_cast<__ubuf__ int32_t*>(ub0),
                            reinterpret_cast<__ubuf__ int32_t*>(ub0 + 4096U),
                            biasVecs);
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        CopyUbToL1(kL1BiasOff, 4096U, curCinAlign16 * 4U);
                        PipeBarrier<PIPE_ALL>();
                        CT_IF (hasEmptyPhase) {
                            CopyL1ToBT<int32_t>(0U, kL1BiasOff, curCinAlign16, 0U);
                            PipeBarrier<PIPE_ALL>();
                            computeEmptyPhaseConst(curCinCore, true);
                        }
                        CT_IF (weightInL1 && !perPhaseW) {
                            loadMultiPhaseWeights(gi, 0U, curCinCore, curCinAlign16, gCoutReal);
                        }
                    }
                }
            }
        }

        const uint32_t outerBatches = stackBatches ? 1U : bCnt;
        uint32_t filledTmpKey = 0U, filledTmpMask = 0U;
        uint32_t filledNoPackKey = 0U, filledNoPackMask = 0U;
        uint32_t filledInKey = 0U, filledInMask = 0U;

        for (uint32_t bdLocal = 0U; bdLocal < outerBatches; ++bdLocal) {
            const uint32_t bd = stackBatches ? bStart : (bStart + ((bdLocal + blk) % bCnt));
            const uint32_t bi = bd / depth;
            const uint32_t diIdx = bd - bi * depth;
            const uint64_t xGrpBase = (static_cast<uint64_t>(bi) * coutTotal + static_cast<uint64_t>(gi) * coutG) * dHwIn +
                                      static_cast<uint64_t>(diIdx) * hwIn;
            const uint64_t yGrpBaseDn = (static_cast<uint64_t>(bi) * cinTotal + static_cast<uint64_t>(gi) * cinG + cStart) * dHwOut +
                                        static_cast<uint64_t>(diIdx) * hwOut;
            const uint64_t yGrpBaseNd = static_cast<uint64_t>(bd) * hwOut * cinTotal +
                                        static_cast<uint64_t>(gi) * cinG + cStart;
            const uint32_t nMTiles = (ybCntCore + rowsMT - 1U) / rowsMT;
            const uint32_t swzStep = ((nMTiles % 3U) != 0U) ? 3U : 1U;
            auto mtPhys = [&](uint32_t idx) __aicore__ -> uint32_t {
                return (nMTiles > 1U) ? ((idx + blk * swzStep) % nMTiles) : 0U;
            };

            struct AStrip { uint32_t l1H; int32_t gmR0; uint32_t mReal; uint32_t mPad16; uint32_t mPadFix; uint32_t curRows; uint32_t yb0; };
            auto loadAStrip = [&](uint32_t mt, uint32_t aSlot) __aicore__ -> AStrip {
                const uint32_t yb0 = ybStartCore + mt * rowsMT;
                const uint32_t curRows = ((ybStartCore + ybCntCore - yb0) < rowsMT) ? (ybStartCore + ybCntCore - yb0) : rowsMT;
                const uint32_t aOff = aSlot ? l1A1Off : 0U;

                if (engineId == CONV52_ENGINE_C_SUBPIXEL) {
                    const uint32_t mReal = curRows * xbTotal;
                    const uint32_t mPadFix = kOutIsNdhwc ? AlignUp16(mReal) : AlignUpUbFix(mReal);
                    const uint32_t mPad16 = mPadFix;
                    preZeroTrailingC1a(aOff, mPad16, gCoutReal);
                    if (stackBatches) {
                        const uint32_t pixPerB = ho * wo;
                        for (uint32_t bk = 0U; bk < bCnt; ++bk) {
                            const uint64_t xBOff = (static_cast<uint64_t>(bStart + bk) * coutTotal + static_cast<uint64_t>(gi) * coutG) * pixPerB;
                            CopyDn2Nz<ActT>(aOff + bk * pixPerB * 32U, gX + xBOff,
                                            static_cast<uint16_t>(pixPerB), gCoutReal,
                                            static_cast<uint64_t>(pixPerB), static_cast<uint16_t>(mPad16));
                        }
                    } else {
                        CopyDn2Nz<ActT>(aOff, gX + xGrpBase + static_cast<uint64_t>(yb0) * wo,
                                        static_cast<uint16_t>(mReal), gCoutReal,
                                        static_cast<uint64_t>(dHwIn), static_cast<uint16_t>(mPad16));
                    }
                    return AStrip{curRows, static_cast<int32_t>(yb0), mReal, mPad16, mPadFix, curRows, yb0};
                } else {
                    const int32_t rMin = static_cast<int32_t>(yb0) - static_cast<int32_t>(maxHaloT);
                    const int32_t rMax = static_cast<int32_t>(yb0 + curRows - 1U) + static_cast<int32_t>(maxHaloB);
                    const uint32_t gmR0 = (rMin > 0) ? ((static_cast<uint32_t>(rMin) < ho) ? static_cast<uint32_t>(rMin) : (ho - 1U)) : 0U;
                    const uint32_t gmR1 = (rMax + 1 < static_cast<int32_t>(ho)) ? ((rMax + 1 > 0) ? static_cast<uint32_t>(rMax + 1) : 1U) : ho;
                    const uint32_t l1H = (gmR1 > gmR0) ? (gmR1 - gmR0) : 1U;
                    const uint32_t mReal = curRows * xbTotal;
                    const uint32_t mPadFix = kOutIsNdhwc ? AlignUp16(mReal) : AlignUpUbFix(mReal);
                    const uint32_t mPad16 = mPadFix;
                    preZeroTrailingC1a(aOff, l1H * wo, gCoutReal);
                    CopyDn2Nz<ActT>(aOff, gX + xGrpBase + static_cast<uint64_t>(gmR0) * wo,
                                    static_cast<uint16_t>(l1H * wo), gCoutReal,
                                    static_cast<uint64_t>(dHwIn), static_cast<uint16_t>(l1H * wo));
                    return AStrip{l1H, static_cast<int32_t>(gmR0), mReal, mPad16, mPadFix, curRows, yb0};
                }
            };

            const uint32_t maxMPad16 = kOutIsNdhwc ? AlignUp16(rowsMT * xbTotal) : AlignUpUbFix(rowsMT * xbTotal);
            const uint32_t maxUbM = AlignUpVec(maxMPad16);
            uint32_t maxDstChElems = (sW == 1U) ? maxUbM
                                                : (isLargeStride ? (((maxUbM + 127U) / 128U) * 128U * sW)
                                                                 : ((sW == 3U) ? ((maxUbM / 128U) * 384U) : (sW * maxUbM)));
            CT_IF (hasNegQw && !isLargeStride && !kOutIsNdhwc) {
                const uint32_t maxTrimUbM = AlignUpVec(AlignUpUbFix(rowsMT * (xbTotal + maxNegQwDev)));
                if (maxTrimUbM > maxDstChElems) {
                    maxDstChElems = maxTrimUbM;
                }
            }
            const uint32_t genInChBytes = OddBank256(nBlk * maxUbM * sizeof(OutT));
            const uint32_t genUbInBytes = AlignUp256((isLargeStride ? 1U : sW) * genInChBytes);
            const uint32_t genOffIn = 0U;
            const uint32_t genOffTmpBase = (sW == 1U && !usePackH) ? 0U : OddBank256(genUbInBytes);
            const uint32_t genTmpSlotBytes = OddBank256(nBlk * maxDstChElems * sizeof(OutT));
            const uint32_t genOffPack0 = EvenBank256(genOffTmpBase + (usePackH ? (sH * genTmpSlotBytes) : (2U * genTmpSlotBytes)));
            const uint32_t genChPackMaxB = AlignUp32(rowsMT * sH * wi * sizeof(OutT));
            const uint32_t genPackSlotBytes = EvenBank256(nBlk * genChPackMaxB);
            const bool genDualPack = usePackH && (nTiles * nMTiles >= 2U) && (genOffPack0 + 2U * genPackSlotBytes <= 230U * 1024U);
            const uint32_t genOffPack1 = genDualPack ? (genOffPack0 + genPackSlotBytes) : genOffPack0;
            const bool genDblTmpNoPack = (!usePackH) && (!isLargeStride) && (sW > 1U) && (genOffTmpBase + 2U * genTmpSlotBytes <= 230U * 1024U);
            const uint32_t maxL0CMPad16 = (hasNegQw && !isLargeStride && !kOutIsNdhwc)
                                              ? AlignUpUbFix(rowsMT * (xbTotal + maxNegQwDev))
                                              : maxMPad16;
            const bool genDblL0C = (!(kNeedOffsetComp && !btPerPhaseBias)) && (2U * nBlk * maxL0CMPad16 * 4U <= 262144U);
            const uint32_t genL0CStride32 = genDblL0C ? 32768U : 0U;
            const uint32_t pkPackedN16 = phasePackAllN ? AlignUpUbFix(nPhases * curCinCore) : 0U;
            const bool pkDblL0C = phasePackAllN && (2U * pkPackedN16 * maxMPad16 * 4U <= 262144U);

            uint32_t l0Toggle = 0U;
            uint32_t cToggle = 0U;
            uint32_t mte3Toggle = 0U;
            uint32_t vInToggle = 0U;

            auto drainGenPipe = [&]() __aicore__ {
                drainL0(l0Toggle);
                if (!useUnitFlag) {
                    if (cToggle >= 1U) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
                    }
                    if (genDblL0C && cToggle >= 2U) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
                    }
                }
                if (vInToggle >= 1U) {
                    WaitFlag<HardEvent::V_FIX>(EVENT_ID0);
                }
                if (usePackH) {
                    if (mte3Toggle >= 1U) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                    if (genDualPack && mte3Toggle >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    }
                } else {
                    if (mte3Toggle >= 1U) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    }
                    if (genDblTmpNoPack && mte3Toggle >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    }
                }
                cToggle = 0U;
                mte3Toggle = 0U;
                vInToggle = 0U;
            };

            AStrip curA = loadAStrip(mtPhys(0U), 0U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            AStrip nextA = curA;

            for (uint32_t mtIdx = 0U; mtIdx < nMTiles; ++mtIdx) {
                const uint32_t aSlot = dblL1A ? (mtIdx & 1U) : 0U;
                const auto evA = aSlot ? EVENT_ID3 : EVENT_ID2;
                const uint32_t aOff = aSlot ? l1A1Off : 0U;

                WaitFlag<HardEvent::MTE2_MTE1>(evA);

                if (dblL1A && (mtIdx + 1U < nMTiles)) {
                    const uint32_t nSlot = (mtIdx + 1U) & 1U;
                    const auto evN = nSlot ? EVENT_ID3 : EVENT_ID2;
                    if (mtIdx >= 1U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(evN);
                    }
                    nextA = loadAStrip(mtPhys(mtIdx + 1U), nSlot);
                    SetFlag<HardEvent::MTE2_MTE1>(evN);
                }

                // Enable silicon-verified FIX_L0C_TO_UB (NZ2DN) unitFlag (MMAD 2->3 + FIX_UB 3).
                // Every NZ2DN UB path matches MMAD fractal extent exactly (mPad16 == mPadFix, curNPad16/packedN16).
                const bool curUseUF = useUnitFlag;
                const uint32_t ubM = AlignUpVec(curA.mPadFix);
                const uint32_t dstChElems = (sW == 1U) ? ubM
                                                       : (isLargeStride ? (((ubM + 127U) / 128U) * 128U * sW)
                                                                        : ((sW == 3U) ? ((ubM / 128U) * 384U) : (sW * ubM)));

                if constexpr (kOutIsNdhwc) {
                    // ========================================================
                    // FORMAT_Y == FORMAT_NDHWC: Direct Per-Phase NZ2ND L0C -> GM!
                    // Zero UB for active phases, zero 32B N-alignment restriction!
                    // ========================================================
                    for (uint32_t nt = 0U; nt < nTiles; ++nt) {
                        const uint32_t cLocal = nt * nBlk;
                        const uint32_t curNReal = ((curCinCore - cLocal) < nBlk) ? (curCinCore - cLocal) : nBlk;
                        const uint32_t curNPad16 = AlignUp16(curNReal);
                        const uint32_t bStart16 = (weightInL1 && !perPhaseW) ? (cLocal / 16U) : 0U;
                        const uint32_t bRowStride16 = (weightInL1 && !perPhaseW) ? (curCinAlign16 / 16U) : (curNPad16 / 16U);

                        CT_IF (!weightInL1 && !perPhaseW) {
                            drainL0(l0Toggle);
                            PipeBarrier<PIPE_ALL>();
                            loadMultiPhaseWeights(gi, cLocal, curNReal, curNPad16, gCoutReal);
                        }
                        CT_IF (isVecQuant) {
                            const uint32_t wantFpc = cLocal * 8U;
                            if (wantFpc != curFpcOff) {
                                PipeBarrier<PIPE_FIX>();
                                SetFpcScale(wantFpc);
                                curFpcOff = wantFpc;
                            }
                        }

                        for (uint32_t rh = 0U; rh < sH; ++rh) {
                            const uint32_t yRow0 = curA.yb0 * sH + rh;
                            if (yRow0 >= hi) {
                                continue;
                            }
                            const uint32_t maxR = (hi - 1U - yRow0) / sH + 1U;
                            const uint32_t rValid = (curA.curRows < maxR) ? curA.curRows : maxR;

                            for (uint32_t rw = 0U; rw < sW; ++rw) {
                                if (rw >= wi) {
                                    continue;
                                }
                                const uint32_t validXb = (wi - 1U - rw) / sW + 1U;
                                const ConvT52PhaseDesc pd = getPhaseDescAt(rh, rw);

                                if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                                    const uint32_t ubRowStrideB = AlignUp32(curNReal * static_cast<uint32_t>(sizeof(OutT)));
                                    VF_CALL<VfFillRowNdhwc>(
                                        reinterpret_cast<__ubuf__ uint32_t*>(ub0),
                                        reinterpret_cast<__ubuf__ uint32_t*>(ub0 + kUbConstOff + cLocal * sizeof(OutT)),
                                        validXb, ubRowStrideB / 4U);
                                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                                    CopyUbToGmLoop<OutT>(
                                        gY + yGrpBaseNd + (static_cast<uint64_t>(yRow0) * wi + rw) * cinTotal + cLocal,
                                        0U,
                                        static_cast<uint16_t>(validXb),
                                        static_cast<uint32_t>(curNReal * sizeof(OutT)),
                                        static_cast<uint64_t>(sW) * cinTotal * sizeof(OutT),
                                        ubRowStrideB,
                                        rValid,
                                        0ULL,
                                        static_cast<uint64_t>(sH) * wi * cinTotal * sizeof(OutT));
                                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                                } else {
                                    CT_IF (perPhaseW) {
                                        drainL0(l0Toggle);
                                        PipeBarrier<PIPE_ALL>();
                                        loadSinglePhaseWeight(gi, cLocal, curNReal, curNPad16, gCoutReal, pd);
                                    }
                                    const uint32_t pIdx = rh * sW + rw;
                                    const uint32_t pWOff = perPhaseW ? l1WBase : (l1WBase + pd.w_off_bytes);
                                    const uint32_t nTapsPh = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
                                    uint32_t cLocalBias = cLocal;
                                    CT_IF (kNeedOffsetComp) {
                                        if (btPerPhaseBias) {
                                            cLocalBias = pIdx * curCinAlign16 + cLocal;
                                        } else {
                                            drainL0(l0Toggle);
                                            PipeBarrier<PIPE_ALL>();
                                            loadPhaseOffsetBiasToBt0(pWOff, nTapsPh, bStart16, bRowStride16, cLocal, curNPad16);
                                            cLocalBias = 0U;
                                        }
                                    }
                                    uint32_t srcRowStridePix = xbTotal;
                                    uint32_t xSkipPix = 0U;
                                    uint32_t curMPad16 = curA.mPad16;

                                    if (engineId == CONV52_ENGINE_C_SUBPIXEL) {
                                        runGemmK(aOff, pWOff, curA.mPad16, curNPad16, bStart16, bRowStride16,
                                                 cLocalBias, 0U, coutAlign, /*enUF=*/false, effHasBias, l0Toggle);
                                    } else {
                                        const uint32_t effFH = (pd.sub_kh - 1U) * pd.sub_dilh + 1U;
                                        const uint32_t effFW = (pd.sub_kw - 1U) * pd.sub_dilw + 1U;
                                        const int32_t hoMin = static_cast<int32_t>(curA.yb0) - static_cast<int32_t>(pd.qh_max);
                                        const uint32_t padU = (hoMin < curA.gmR0) ? static_cast<uint32_t>(curA.gmR0 - hoMin) : 0U;
                                        const uint32_t rowSkip = (hoMin > curA.gmR0) ? static_cast<uint32_t>(hoMin - curA.gmR0) : 0U;

                                        if (pd.qw_max < 0) {
                                            const uint32_t wSkip = static_cast<uint32_t>(-pd.qw_max);
                                            const uint32_t outW = xbTotal + wSkip;
                                            const uint32_t needW = outW + effFW - 1U;
                                            const uint32_t padR = (needW > wo) ? (needW - wo) : 0U;
                                            curMPad16 = AlignUp16(curA.curRows * outW);
                                            const uint32_t padD = ComputeLoad3dPadD(curA.l1H, padU, effFH, outW, rowSkip * outW, curMPad16);
                                            srcRowStridePix = outW;
                                            xSkipPix = wSkip;
                                            runConv3DK(aOff, pWOff, curA.l1H, wo,
                                                       pd.sub_kh, pd.sub_kw, pd.sub_dilh, pd.sub_dilw,
                                                       padU, padD, 0U, padR,
                                                       rowSkip * outW, curMPad16, curNPad16,
                                                       bStart16, bRowStride16, cLocalBias, 0U, /*enUF=*/false, effHasBias, l0Toggle);
                                        } else {
                                            const uint32_t padLPh = static_cast<uint32_t>(pd.qw_max);
                                            const uint32_t needW = xbTotal + effFW - 1U;
                                            const uint32_t padR = (needW > wo + padLPh) ? (needW - wo - padLPh) : 0U;
                                            const uint32_t padD = ComputeLoad3dPadD(curA.l1H, padU, effFH, xbTotal, rowSkip * xbTotal, curMPad16);
                                            runConv3DK(aOff, pWOff, curA.l1H, wo,
                                                       pd.sub_kh, pd.sub_kw, pd.sub_dilh, pd.sub_dilw,
                                                       padU, padD, padLPh, padR,
                                                       rowSkip * xbTotal, curMPad16, curNPad16,
                                                       bStart16, bRowStride16, cLocalBias, 0U, /*enUF=*/false, effHasBias, l0Toggle);
                                        }
                                    }
                                    SetFlag<HardEvent::M_FIX>(EVENT_ID2);
                                    WaitFlag<HardEvent::M_FIX>(EVENT_ID2);
                                    for (uint32_t r = 0U; r < rValid; ++r) {
                                        const uint32_t rowL0cOff32 = (r * srcRowStridePix + xSkipPix) * 16U;
                                        FixpipeL0cToGm(
                                            gY + yGrpBaseNd + (static_cast<uint64_t>(yRow0 + r * sH) * wi + rw) * cinTotal + cLocal,
                                            rowL0cOff32,
                                            static_cast<uint16_t>(curNReal),
                                            static_cast<uint16_t>(validXb),
                                            static_cast<uint32_t>(sW * cinTotal),
                                            static_cast<uint16_t>(curMPad16),
                                            /*enUnitFlag=*/false, fixQuantMode, preReluMode,
                                            /*nz2ndEn=*/true, /*nz2dnEn=*/false);
                                    }
                                    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
                                    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
                                }
                            }
                        }
                    }
                    drainL0(l0Toggle);
                } else CT_IF (phasePackAllN) {
                    // ========================================================
                    // FASTPATH: Small-Cin Phase-Packed N-Fusion (NCDHW, 6-pipe overlap + DblL0C!)
                    // ========================================================
                    const uint32_t packedN16 = pkPackedN16;
                    const uint32_t inChBytes = curCinCore * ubM * sizeof(OutT);
                    const uint32_t offTmp = OddBank256(packedN16 * maxUbM * sizeof(OutT));
                    const uint32_t tmpSlotBytes = OddBank256(curCinCore * maxDstChElems * sizeof(OutT));
                    const uint32_t pkCSlot = pkDblL0C ? (mtIdx & 1U) : 0U;
                    const auto pkEvC = pkCSlot ? EVENT_ID3 : EVENT_ID2;
                    const uint32_t pkCOff32 = pkCSlot ? 32768U : 0U;

                    if (!curUseUF && (pkDblL0C ? (mtIdx >= 2U) : (mtIdx >= 1U))) {
                        WaitFlag<HardEvent::FIX_M>(pkEvC);
                    }
                    if (engineId == CONV52_ENGINE_C_SUBPIXEL) {
                        runGemmK(aOff, l1WBase, curA.mPad16, packedN16, 0U, packedN16 / 16U, 0U, pkCOff32, coutAlign,
                                 curUseUF, effHasBias, l0Toggle);
                    } else {
                        const int32_t hoMin = static_cast<int32_t>(curA.yb0) - bboxQh;
                        const uint32_t padU = (hoMin < curA.gmR0) ? static_cast<uint32_t>(curA.gmR0 - hoMin) : 0U;
                        const uint32_t rowSkip = (hoMin > curA.gmR0) ? static_cast<uint32_t>(hoMin - curA.gmR0) : 0U;
                        const uint32_t padD = ComputeLoad3dPadD(curA.l1H, padU, bboxKh, xbTotal, rowSkip * xbTotal, curA.mPad16);
                        const uint32_t padLBox = (bboxQw > 0) ? static_cast<uint32_t>(bboxQw) : 0U;
                        const uint32_t needW = xbTotal + bboxKw - 1U;
                        const uint32_t padRBox = (needW > wo + padLBox) ? (needW - wo - padLBox) : 0U;
                        runConv3DK(aOff, l1WBase, curA.l1H, wo, bboxKh, bboxKw, 1U, 1U,
                                   padU, padD, padLBox, padRBox,
                                   rowSkip * xbTotal, curA.mPad16, packedN16, 0U, packedN16 / 16U, 0U, pkCOff32,
                                   curUseUF, effHasBias, l0Toggle);
                    }
                    if (!curUseUF) {
                        SetFlag<HardEvent::M_FIX>(pkEvC);
                        WaitFlag<HardEvent::M_FIX>(pkEvC);
                    }
                    if (mtIdx >= 1U) {
                        WaitFlag<HardEvent::V_FIX>(EVENT_ID0);
                    }
                    FixpipeL0cToUb(
                        reinterpret_cast<__ubuf__ OutT*>(ub0), pkCOff32,
                        static_cast<uint16_t>(packedN16), static_cast<uint16_t>(curA.mPadFix),
                        static_cast<uint16_t>(ubM), static_cast<uint16_t>(curA.mPad16),
                        curUseUF, /*nz2ndEn=*/false, /*nz2dnEn=*/true, fixQuantMode, preReluMode);
                    if (!curUseUF) {
                        SetFlag<HardEvent::FIX_M>(pkEvC);
                    }
                    SetFlag<HardEvent::FIX_V>(EVENT_ID0);
                    WaitFlag<HardEvent::FIX_V>(EVENT_ID0);

                    if (mtIdx >= 1U) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    }
                    for (uint32_t rh = 0U; rh < sH; ++rh) {
                        __ubuf__ uint8_t* pInRh = ub0 + rh * sW * inChBytes;
                        __ubuf__ IntlvT* pTmpRh = (sW == 1U)
                                                      ? reinterpret_cast<__ubuf__ IntlvT*>(pInRh)
                                                      : reinterpret_cast<__ubuf__ IntlvT*>(ub0 + offTmp + rh * tmpSlotBytes);
                        runHorizIntlv(pTmpRh, pInRh, inChBytes, curCinCore, ubM, curA.mReal, dstChElems);
                    }
                    if (!(sW == 1U && usePackH)) {
                        SetFlag<HardEvent::V_FIX>(EVENT_ID0);
                    }

                    CT_IF (!usePackH) {
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        const uint64_t chGmStrideB = static_cast<uint64_t>(dHwOut) * sizeof(OutT);
                        const uint64_t rowBurstB = static_cast<uint64_t>(wi) * sizeof(OutT);
                        const uint64_t rowSrcStrideB = static_cast<uint64_t>(sW * xbTotal) * sizeof(OutT);
                        const uint64_t rowDstStrideB = static_cast<uint64_t>(sH * wi) * sizeof(OutT);
                        const uint64_t tmpChStrideB = static_cast<uint64_t>(dstChElems) * sizeof(OutT);
                        for (uint32_t rh = 0U; rh < sH; ++rh) {
                            const uint32_t yRow0 = curA.yb0 * sH + rh;
                            if (yRow0 >= hi) {
                                continue;
                            }
                            const uint32_t maxR = (hi - 1U - yRow0) / sH + 1U;
                            const uint32_t rValid = (curA.curRows < maxR) ? curA.curRows : maxR;
                            const uint32_t srcUbOff = (sW == 1U) ? (rh * inChBytes) : (offTmp + rh * tmpSlotBytes);
                            CopyUbToGmLoop<OutT>(
                                gY + yGrpBaseDn + static_cast<uint64_t>(yRow0) * wi,
                                srcUbOff, static_cast<uint16_t>(curCinCore), static_cast<uint32_t>(rowBurstB),
                                chGmStrideB, static_cast<uint32_t>(tmpChStrideB),
                                rValid, rowSrcStrideB, rowDstStrideB);
                        }
                        if (sW == 1U) {
                            PipeBarrier<PIPE_ALL>();
                        }
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    } else {
                        const uint32_t offPack = (sW == 1U) ? offTmp : EvenBank256(offTmp + sH * tmpSlotBytes);
                        const uint32_t yRow0 = curA.yb0 * sH;
                        const uint32_t yRowsValid = ((hi - yRow0) < (curA.curRows * sH)) ? (hi - yRow0) : (curA.curRows * sH);
                        const uint32_t chValidB = yRowsValid * wi * sizeof(OutT);
                        const uint32_t chPackStrideB = AlignUp32(((sH >= 3U) ? (curA.curRows * sH) : yRowsValid) * wi * sizeof(OutT));
                        const uint32_t chPackElems = chPackStrideB / sizeof(OutT);
                        const uint32_t dropLast = (curA.curRows * sH > yRowsValid) ? 1U : 0U;
                        __ubuf__ uint8_t* pPackSrc = (sW == 1U) ? ub0 : (ub0 + offTmp);
                        const uint32_t pPackSrcSlot = (sW == 1U) ? inChBytes : tmpSlotBytes;
                        runPackH(reinterpret_cast<__ubuf__ IntlvT*>(ub0 + offPack),
                                 pPackSrc, pPackSrcSlot, curCinCore, curA.curRows, dstChElems, chPackElems, dropLast);
                        if (sW == 1U) {
                            SetFlag<HardEvent::V_FIX>(EVENT_ID0);
                        }
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        const uint64_t chGmStrideB = static_cast<uint64_t>(dHwOut) * sizeof(OutT);
                        CopyUbToGmLoop<OutT>(
                            gY + yGrpBaseDn + static_cast<uint64_t>(yRow0) * wi,
                            offPack, static_cast<uint16_t>(curCinCore), chValidB,
                            chGmStrideB, chPackStrideB, 1U, 0ULL, 0ULL);
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    }
                } else {
                    // ========================================================
                    // GENERAL MULTI-PHASE LOOP (NCDHW, Persistent 6-Pipe Overlap!)
                    // ========================================================
                    for (uint32_t nt = 0U; nt < nTiles; ++nt) {
                        const uint32_t cLocal = nt * nBlk;
                        const uint32_t curNReal = ((curCinCore - cLocal) < nBlk) ? (curCinCore - cLocal) : nBlk;
                        const uint32_t curNPad16 = AlignUpUbFix(curNReal);
                        const uint32_t bStart16 = (weightInL1 && !perPhaseW) ? (cLocal / 16U) : 0U;
                        const uint32_t bRowStride16 = (weightInL1 && !perPhaseW) ? (curCinAlign16 / 16U) : (curNPad16 / 16U);

                        CT_IF (!weightInL1 && !perPhaseW) {
                            if (nt > 0U || mtIdx > 0U) {
                                drainGenPipe();
                                PipeBarrier<PIPE_ALL>();
                            }
                            loadMultiPhaseWeights(gi, cLocal, curNReal, curNPad16, gCoutReal);
                            CT_IF (hasEmptyPhase) {
                                filledTmpMask = 0U;
                                filledNoPackMask = 0U;
                                filledInMask = 0U;
                            }
                        }

                        CT_IF (isVecQuant) {
                            const uint32_t wantFpc = cLocal * 8U;
                            if (wantFpc != curFpcOff) {
                                PipeBarrier<PIPE_FIX>();
                                SetFpcScale(wantFpc);
                                curFpcOff = wantFpc;
                            }
                        }

                        #pragma nounroll
                        for (uint32_t rh = 0U; rh < sH; ++rh) {
                            const uint32_t yRow0 = curA.yb0 * sH + rh;
                            if (!stackBatches && yRow0 >= hi) {
                                continue;
                            }

                            // Fastpath: all-empty rh row -> hoist invariant VfFillPerChannel across (bi, mt)
                            CT_IF (hasEmptyPhase && !isLargeStride) {
                                bool allEmptyRh = true;
                                #pragma nounroll
                                for (uint32_t rw = 0U; rw < sW; ++rw) {
                                    const ConvT52PhaseDesc& pd = phArr[rh * sW + rw];
                                    if (pd.sub_kh != 0U && pd.sub_kw != 0U) {
                                        allEmptyRh = false;
                                        break;
                                    }
                                }
                                if (allEmptyRh && (usePackH || sW > 1U) && ((dstChElems % kVecElems) == 0U)) {
                                    const uint32_t tmpKey = ((nt + 1U) << 20) | (curNReal << 12) | dstChElems;
                                    CT_IF (usePackH) {
                                        if (filledTmpKey != tmpKey) {
                                            filledTmpKey = tmpKey;
                                            filledTmpMask = 0U;
                                        }
                                        if ((filledTmpMask & (1U << rh)) == 0U) {
                                            callFillCh(genOffTmpBase + rh * genTmpSlotBytes, cLocal, curNReal, dstChElems / kVecElems);
                                            filledTmpMask |= (1U << rh);
                                        }
                                    } else {
                                        const uint32_t tSlot = genDblTmpNoPack ? (mte3Toggle & 1U) : 0U;
                                        const auto evM3 = tSlot ? EVENT_ID1 : EVENT_ID0;
                                        const uint32_t curTmpOff = genOffTmpBase + tSlot * genTmpSlotBytes;
                                        if (genDblTmpNoPack ? (mte3Toggle >= 2U) : (mte3Toggle >= 1U)) {
                                            WaitFlag<HardEvent::MTE3_V>(evM3);
                                        }
                                        if (filledNoPackKey != tmpKey) {
                                            filledNoPackKey = tmpKey;
                                            filledNoPackMask = 0U;
                                        }
                                        if ((filledNoPackMask & (1U << tSlot)) == 0U) {
                                            callFillCh(curTmpOff, cLocal, curNReal, dstChElems / kVecElems);
                                            filledNoPackMask |= (1U << tSlot);
                                        }
                                        SetFlag<HardEvent::V_MTE3>(evM3);
                                        WaitFlag<HardEvent::V_MTE3>(evM3);
                                        const uint64_t chGmStrideB = static_cast<uint64_t>(dHwOut) * sizeof(OutT);
                                        const uint64_t rowBurstB = static_cast<uint64_t>(wi) * sizeof(OutT);
                                        const uint64_t rowSrcStrideB = static_cast<uint64_t>(sW * xbTotal) * sizeof(OutT);
                                        const uint64_t rowDstStrideB = static_cast<uint64_t>(sH * wi) * sizeof(OutT);
                                        const uint64_t tmpChStrideB = static_cast<uint64_t>(dstChElems) * sizeof(OutT);
                                        const uint32_t maxR = (hi - 1U - yRow0) / sH + 1U;
                                        const uint32_t rValid = (curA.curRows < maxR) ? curA.curRows : maxR;
                                        CopyUbToGmLoop<OutT>(
                                            gY + yGrpBaseDn + static_cast<uint64_t>(cLocal) * dHwOut + static_cast<uint64_t>(yRow0) * wi,
                                            curTmpOff, static_cast<uint16_t>(curNReal), static_cast<uint32_t>(rowBurstB),
                                            chGmStrideB, static_cast<uint32_t>(tmpChStrideB),
                                            rValid, rowSrcStrideB, rowDstStrideB);
                                        SetFlag<HardEvent::MTE3_V>(evM3);
                                        ++mte3Toggle;
                                    }
                                    continue;
                                }
                            }

                            CT_IF (isLargeStride) {
                                // General stride fallback (sH > 4 or sW > 4): stream 1 phase at a time into genOffIn -> scatter into curTmpOff
                                const uint32_t curTmpOff = (sW == 1U) ? genOffIn : genOffTmpBase;
                                const uint32_t validChunks128 = (curA.mReal + 127U) / 128U;
                                for (uint32_t rw = 0U; rw < sW; ++rw) {
                                    const ConvT52PhaseDesc pd = getPhaseDescAt(rh, rw);
                                    if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                                        callFillCh(genOffIn, cLocal, curNReal, ubM / kVecElems);
                                    } else {
                                        drainL0(l0Toggle);
                                        PipeBarrier<PIPE_ALL>();
                                        loadSinglePhaseWeight(gi, cLocal, curNReal, curNPad16, gCoutReal, pd);
                                        const uint32_t nTapsLs = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
                                        uint32_t cLocalBiasLs = cLocal;
                                        CT_IF (kNeedOffsetComp) {
                                            loadPhaseOffsetBiasToBt0(l1WBase, nTapsLs, 0U, curNPad16 / 16U, cLocal, curNPad16);
                                            cLocalBiasLs = 0U;
                                        }
                                        const uint32_t effFH = (pd.sub_kh - 1U) * pd.sub_dilh + 1U;
                                        const uint32_t effFW = (pd.sub_kw - 1U) * pd.sub_dilw + 1U;
                                        const int32_t hoMin = static_cast<int32_t>(curA.yb0) - static_cast<int32_t>(pd.qh_max);
                                        const uint32_t padU = (hoMin < curA.gmR0) ? static_cast<uint32_t>(curA.gmR0 - hoMin) : 0U;
                                        const uint32_t rowSkip = (hoMin > curA.gmR0) ? static_cast<uint32_t>(hoMin - curA.gmR0) : 0U;
                                        if (engineId == CONV52_ENGINE_C_SUBPIXEL) {
                                            runGemmK(aOff, l1WBase, curA.mPad16, curNPad16,
                                                     0U, curNPad16 / 16U, cLocalBiasLs, 0U, coutAlign,
                                                     curUseUF, effHasBias, l0Toggle);
                                        } else if (pd.qw_max < 0) {
                                            const uint32_t wSkip = static_cast<uint32_t>(-pd.qw_max);
                                            const uint32_t outW = xbTotal + wSkip;
                                            const uint32_t needW = outW + effFW - 1U;
                                            const uint32_t padR = (needW > wo) ? (needW - wo) : 0U;
                                            const uint32_t padD = ComputeLoad3dPadD(
                                                curA.l1H, padU, effFH, outW, rowSkip * outW + wSkip, curA.mPad16);
                                            // Host tiling clamps rows_per_mtile == 1 when isLargeStride && hasNegQw.
                                            runConv3DK(aOff, l1WBase, curA.l1H, wo,
                                                       pd.sub_kh, pd.sub_kw, pd.sub_dilh, pd.sub_dilw,
                                                       padU, padD, 0U, padR,
                                                       rowSkip * outW + wSkip, curA.mPad16, curNPad16,
                                                       0U, curNPad16 / 16U, cLocalBiasLs, 0U, curUseUF, effHasBias, l0Toggle);
                                        } else {
                                            const uint32_t padLPh = static_cast<uint32_t>(pd.qw_max);
                                            const uint32_t needW = xbTotal + effFW - 1U;
                                            const uint32_t padR = (needW > wo + padLPh) ? (needW - wo - padLPh) : 0U;
                                            const uint32_t padD = ComputeLoad3dPadD(
                                                curA.l1H, padU, effFH, xbTotal, rowSkip * xbTotal, curA.mPad16);
                                            runConv3DK(aOff, l1WBase, curA.l1H, wo,
                                                       pd.sub_kh, pd.sub_kw, pd.sub_dilh, pd.sub_dilw,
                                                       padU, padD, padLPh, padR,
                                                       rowSkip * xbTotal, curA.mPad16, curNPad16,
                                                       0U, curNPad16 / 16U, cLocalBiasLs, 0U, curUseUF, effHasBias, l0Toggle);
                                        }
                                        if (!curUseUF) {
                                            SetFlag<HardEvent::M_FIX>(EVENT_ID2);
                                            WaitFlag<HardEvent::M_FIX>(EVENT_ID2);
                                        }
                                        FixpipeL0cToUb(
                                            reinterpret_cast<__ubuf__ OutT*>(ub0 + genOffIn), 0U,
                                            static_cast<uint16_t>(curNPad16), static_cast<uint16_t>(curA.mPadFix),
                                            static_cast<uint16_t>(ubM), static_cast<uint16_t>(curA.mPad16),
                                            curUseUF, /*nz2ndEn=*/false, /*nz2dnEn=*/true, fixQuantMode, preReluMode);
                                        PipeBarrier<PIPE_ALL>();
                                    }
                                    if (sW > 1U) {
                                        VF_CALL<VfScatterPhase<IntlvT, kOutIsHalf>>(
                                            reinterpret_cast<__ubuf__ IntlvT*>(ub0 + curTmpOff),
                                            reinterpret_cast<__ubuf__ IntlvT*>(ub0 + genOffIn),
                                            curNReal, validChunks128, ubM, dstChElems, sW, rw);
                                    }
                                }
                                PipeBarrier<PIPE_ALL>();
                                const uint64_t chGmStrideB = static_cast<uint64_t>(dHwOut) * sizeof(OutT);
                                const uint64_t rowBurstB = static_cast<uint64_t>(wi) * sizeof(OutT);
                                const uint64_t rowSrcStrideB = static_cast<uint64_t>(sW * xbTotal) * sizeof(OutT);
                                const uint64_t rowDstStrideB = static_cast<uint64_t>(sH * wi) * sizeof(OutT);
                                const uint64_t tmpChStrideB = static_cast<uint64_t>(dstChElems) * sizeof(OutT);
                                const uint32_t maxR = (hi - 1U - yRow0) / sH + 1U;
                                const uint32_t rValid = (curA.curRows < maxR) ? curA.curRows : maxR;
                                CopyUbToGmLoop<OutT>(
                                    gY + yGrpBaseDn + static_cast<uint64_t>(cLocal) * dHwOut + static_cast<uint64_t>(yRow0) * wi,
                                    curTmpOff, static_cast<uint16_t>(curNReal), static_cast<uint32_t>(rowBurstB),
                                    chGmStrideB, static_cast<uint32_t>(tmpChStrideB),
                                    rValid, rowSrcStrideB, rowDstStrideB);
                                PipeBarrier<PIPE_ALL>();
                                continue;
                            }

                            if (vInToggle > 0U) {
                                WaitFlag<HardEvent::V_FIX>(EVENT_ID0);
                            }

                            #pragma nounroll
                            for (uint32_t rw = 0U; rw < sW; ++rw) {
                                const uint32_t pIdx = rh * sW + rw;
                                const ConvT52PhaseDesc& pd = phArr[pIdx];
                                const uint32_t ubPhaseDstOff = genOffIn + rw * genInChBytes;
                                __ubuf__ OutT* ubPhaseDst = reinterpret_cast<__ubuf__ OutT*>(ub0 + ubPhaseDstOff);

                                CT_IF (hasEmptyPhase) {
                                    if (pd.sub_kh == 0U || pd.sub_kw == 0U) {
                                        const uint32_t inKey = ((nt + 1U) << 20) | (curNReal << 12) | ubM;
                                        if (filledInKey != inKey) {
                                            filledInKey = inKey;
                                            filledInMask = 0U;
                                        }
                                        if ((filledInMask & (1U << rw)) == 0U) {
                                            callFillCh(ubPhaseDstOff, cLocal, curNReal, ubM / kVecElems);
                                            filledInMask |= (1U << rw);
                                        }
                                        continue;
                                    }
                                    filledInMask &= ~(1U << rw);
                                }

                                CT_IF (perPhaseW) {
                                    drainL0(l0Toggle);
                                    PipeBarrier<PIPE_ALL>();
                                    loadSinglePhaseWeight(gi, cLocal, curNReal, curNPad16, gCoutReal, pd);
                                }

                                const uint32_t cSlot = genDblL0C ? (cToggle & 1U) : 0U;
                                const auto evC = cSlot ? EVENT_ID3 : EVENT_ID2;
                                const uint32_t cOff32 = cSlot * genL0CStride32;
                                if (!curUseUF && (genDblL0C ? (cToggle >= 2U) : (cToggle >= 1U))) {
                                    WaitFlag<HardEvent::FIX_M>(evC);
                                }
                                const uint32_t pWOff = perPhaseW ? l1WBase : (l1WBase + pd.w_off_bytes);
                                const uint32_t nTapsPh = static_cast<uint32_t>(pd.sub_kh) * pd.sub_kw;
                                uint32_t cLocalBias = cLocal;
                                CT_IF (kNeedOffsetComp) {
                                    if (btPerPhaseBias) {
                                        cLocalBias = pIdx * curCinAlign16 + cLocal;
                                    } else {
                                        drainL0(l0Toggle);
                                        PipeBarrier<PIPE_ALL>();
                                        loadPhaseOffsetBiasToBt0(pWOff, nTapsPh, bStart16, bRowStride16, cLocal, curNPad16);
                                        cLocalBias = 0U;
                                    }
                                }

                                if (engineId == CONV52_ENGINE_C_SUBPIXEL || (pd.flags_p & 2U)) {
                                    if (engineId == CONV52_ENGINE_C_SUBPIXEL) {
                                        runGemmK(aOff, pWOff, curA.mPad16, curNPad16, bStart16, bRowStride16,
                                                 cLocalBias, cOff32, coutAlign, curUseUF, effHasBias, l0Toggle);
                                    } else {
                                        const int32_t hoMin = static_cast<int32_t>(curA.yb0) - static_cast<int32_t>(pd.qh_max);
                                        const uint32_t padU = (hoMin < curA.gmR0) ? static_cast<uint32_t>(curA.gmR0 - hoMin) : 0U;
                                        const uint32_t rowSkip = (hoMin > curA.gmR0) ? static_cast<uint32_t>(hoMin - curA.gmR0) : 0U;
                                        const uint32_t padD = ComputeLoad3dPadD(
                                            curA.l1H, padU, 1U, xbTotal, rowSkip * xbTotal, curA.mPad16);
                                        const uint32_t padLPh = (pd.qw_max > 0) ? static_cast<uint32_t>(pd.qw_max) : 0U;
                                        const uint32_t padRPh = (xbTotal > wo + padLPh) ? (xbTotal - wo - padLPh) : 0U;
                                        runConv3DK(aOff, pWOff, curA.l1H, wo, 1U, 1U, 1U, 1U,
                                                   padU, padD, padLPh, padRPh,
                                                   rowSkip * xbTotal, curA.mPad16, curNPad16,
                                                   bStart16, bRowStride16, cLocalBias, cOff32, curUseUF, effHasBias, l0Toggle);
                                    }
                                } else {
                                    const uint32_t effFH = (pd.sub_kh - 1U) * pd.sub_dilh + 1U;
                                    const uint32_t effFW = (pd.sub_kw - 1U) * pd.sub_dilw + 1U;
                                    const int32_t hoMin = static_cast<int32_t>(curA.yb0) - static_cast<int32_t>(pd.qh_max);
                                    const uint32_t padU = (hoMin < curA.gmR0) ? static_cast<uint32_t>(curA.gmR0 - hoMin) : 0U;
                                    const uint32_t rowSkip = (hoMin > curA.gmR0) ? static_cast<uint32_t>(hoMin - curA.gmR0) : 0U;
                                    CT_IF (hasNegQw) {
                                        if (pd.qw_max < 0) {
                                            const uint32_t wSkip = static_cast<uint32_t>(-pd.qw_max);
                                            const uint32_t outW = xbTotal + wSkip;
                                            const uint32_t needW = outW + effFW - 1U;
                                            const uint32_t padR = (needW > wo) ? (needW - wo) : 0U;
                                            if (curA.curRows == 1U) {
                                                const uint32_t padD = ComputeLoad3dPadD(
                                                    curA.l1H, padU, effFH, outW, rowSkip * outW + wSkip, curA.mPad16);
                                                runConv3DK(aOff, pWOff, curA.l1H, wo,
                                                           pd.sub_kh, pd.sub_kw, pd.sub_dilh, pd.sub_dilw,
                                                           padU, padD, 0U, padR,
                                                           rowSkip * outW + wSkip, curA.mPad16, curNPad16,
                                                           bStart16, bRowStride16, cLocalBias, cOff32, curUseUF, effHasBias, l0Toggle);
                                                if (!curUseUF) {
                                                    SetFlag<HardEvent::M_FIX>(evC);
                                                    WaitFlag<HardEvent::M_FIX>(evC);
                                                }
                                                FixpipeL0cToUb(
                                                    ubPhaseDst, cOff32,
                                                    static_cast<uint16_t>(curNPad16), static_cast<uint16_t>(curA.mPadFix),
                                                    static_cast<uint16_t>(ubM), static_cast<uint16_t>(curA.mPad16),
                                                    curUseUF, /*nz2ndEn=*/false, /*nz2dnEn=*/true, fixQuantMode, preReluMode);
                                            } else {
                                                const uint32_t mRealP = curA.curRows * outW;
                                                const uint32_t mPadFixP = AlignUpUbFix(mRealP);
                                                const uint32_t mPad16P = mPadFixP;
                                                const uint32_t ubMP = AlignUpVec(mPadFixP);
                                                const bool curUseUFP = curUseUF;
                                                const uint32_t padD = ComputeLoad3dPadD(
                                                    curA.l1H, padU, effFH, outW, rowSkip * outW, mPad16P);
                                                runConv3DK(aOff, pWOff, curA.l1H, wo,
                                                           pd.sub_kh, pd.sub_kw, pd.sub_dilh, pd.sub_dilw,
                                                           padU, padD, 0U, padR,
                                                           rowSkip * outW, mPad16P, curNPad16,
                                                           bStart16, bRowStride16, cLocalBias, cOff32, curUseUFP, effHasBias, l0Toggle);
                                                if (!curUseUFP) {
                                                    SetFlag<HardEvent::M_FIX>(evC);
                                                    WaitFlag<HardEvent::M_FIX>(evC);
                                                }
                                                const uint32_t trimTmpOff = genOffTmpBase + rh * genTmpSlotBytes;
                                                FixpipeL0cToUb(
                                                    reinterpret_cast<__ubuf__ OutT*>(ub0 + trimTmpOff), cOff32,
                                                    static_cast<uint16_t>(curNPad16), static_cast<uint16_t>(mPadFixP),
                                                    static_cast<uint16_t>(ubMP), static_cast<uint16_t>(mPad16P),
                                                    curUseUFP, /*nz2ndEn=*/false, /*nz2dnEn=*/true, fixQuantMode, preReluMode);
                                                SetFlag<HardEvent::FIX_V>(EVENT_ID1);
                                                WaitFlag<HardEvent::FIX_V>(EVENT_ID1);
                                                __ubuf__ IntlvT* pTrimSrc = reinterpret_cast<__ubuf__ IntlvT*>(ub0 + trimTmpOff) + wSkip;
                                                __ubuf__ IntlvT* pTrimDst = reinterpret_cast<__ubuf__ IntlvT*>(ubPhaseDst);
                                                if (xbTotal <= kVecElems) {
                                                    if ((curA.curRows & 1U) == 0U) {
                                                        VF_CALL<VfPackH1<IntlvT, false, false, false>>(
                                                            pTrimDst, pTrimSrc, curNReal, curA.curRows, xbTotal, outW, ubMP, ubM);
                                                    } else {
                                                        VF_CALL<VfPackH1<IntlvT, false, false, true>>(
                                                            pTrimDst, pTrimSrc, curNReal, curA.curRows, xbTotal, outW, ubMP, ubM);
                                                    }
                                                } else if ((xbTotal % kVecElems) == 0U) {
                                                    VF_CALL<VfPackH1<IntlvT, true, false, false>>(
                                                        pTrimDst, pTrimSrc, curNReal, curA.curRows, xbTotal, outW, ubMP, ubM);
                                                } else {
                                                    VF_CALL<VfPackH1<IntlvT, true, true, false>>(
                                                        pTrimDst, pTrimSrc, curNReal, curA.curRows, xbTotal, outW, ubMP, ubM);
                                                }
                                                SetFlag<HardEvent::V_FIX>(EVENT_ID1);
                                                WaitFlag<HardEvent::V_FIX>(EVENT_ID1);
                                            }
                                            if (!curUseUF) {
                                                SetFlag<HardEvent::FIX_M>(evC);
                                            }
                                            ++cToggle;
                                            continue;
                                        }
                                    }
                                    const uint32_t padLPh = (pd.qw_max > 0) ? static_cast<uint32_t>(pd.qw_max) : 0U;
                                    const uint32_t needW = xbTotal + effFW - 1U;
                                    const uint32_t padRPh = (needW > wo + padLPh) ? (needW - wo - padLPh) : 0U;
                                    const uint32_t padD = ComputeLoad3dPadD(
                                        curA.l1H, padU, effFH, xbTotal, rowSkip * xbTotal, curA.mPad16);
                                    runConv3DK(aOff, pWOff, curA.l1H, wo,
                                               pd.sub_kh, pd.sub_kw, pd.sub_dilh, pd.sub_dilw,
                                               padU, padD, padLPh, padRPh,
                                               rowSkip * xbTotal, curA.mPad16, curNPad16,
                                               bStart16, bRowStride16, cLocalBias, cOff32, curUseUF, effHasBias, l0Toggle);
                                }

                                if (!curUseUF) {
                                    SetFlag<HardEvent::M_FIX>(evC);
                                    WaitFlag<HardEvent::M_FIX>(evC);
                                }
                                FixpipeL0cToUb(
                                    ubPhaseDst, cOff32,
                                    static_cast<uint16_t>(curNPad16), static_cast<uint16_t>(curA.mPadFix),
                                    static_cast<uint16_t>(ubM), static_cast<uint16_t>(curA.mPad16),
                                    curUseUF, /*nz2ndEn=*/false, /*nz2dnEn=*/true, fixQuantMode, preReluMode);
                                if (!curUseUF) {
                                    SetFlag<HardEvent::FIX_M>(evC);
                                }
                                ++cToggle;
                            }

                            SetFlag<HardEvent::FIX_V>(EVENT_ID0);
                            WaitFlag<HardEvent::FIX_V>(EVENT_ID0);

                            CT_IF (!usePackH) {
                                const uint32_t tSlot = genDblTmpNoPack ? (mte3Toggle & 1U) : 0U;
                                const auto evM3 = tSlot ? EVENT_ID1 : EVENT_ID0;
                                const uint32_t curTmpOff = (sW == 1U) ? genOffIn : (genOffTmpBase + tSlot * genTmpSlotBytes);
                                if (genDblTmpNoPack ? (mte3Toggle >= 2U) : (mte3Toggle >= 1U)) {
                                    WaitFlag<HardEvent::MTE3_V>(evM3);
                                }
                                CT_IF (sW > 1U) {
                                    CT_IF (hasEmptyPhase) {
                                        filledNoPackMask &= ~(1U << tSlot);
                                    }
                                    runHorizIntlv(reinterpret_cast<__ubuf__ IntlvT*>(ub0 + curTmpOff),
                                                  ub0 + genOffIn, genInChBytes, curNReal, ubM, curA.mReal, dstChElems);
                                    SetFlag<HardEvent::V_FIX>(EVENT_ID0);
                                    ++vInToggle;
                                    SetFlag<HardEvent::V_MTE3>(evM3);
                                    WaitFlag<HardEvent::V_MTE3>(evM3);
                                } else {
                                    SetFlag<HardEvent::V_MTE3>(evM3);
                                    WaitFlag<HardEvent::V_MTE3>(evM3);
                                }

                                const uint64_t chGmStrideB = static_cast<uint64_t>(dHwOut) * sizeof(OutT);
                                const uint64_t rowBurstB = static_cast<uint64_t>(wi) * sizeof(OutT);
                                const uint64_t rowSrcStrideB = static_cast<uint64_t>(sW * xbTotal) * sizeof(OutT);
                                const uint64_t rowDstStrideB = static_cast<uint64_t>(sH * wi) * sizeof(OutT);
                                const uint64_t tmpChStrideB = static_cast<uint64_t>(dstChElems) * sizeof(OutT);
                                const uint32_t maxR = (hi - 1U - yRow0) / sH + 1U;
                                const uint32_t rValid = (curA.curRows < maxR) ? curA.curRows : maxR;
                                CopyUbToGmLoop<OutT>(
                                    gY + yGrpBaseDn + static_cast<uint64_t>(cLocal) * dHwOut + static_cast<uint64_t>(yRow0) * wi,
                                    curTmpOff, static_cast<uint16_t>(curNReal), static_cast<uint32_t>(rowBurstB),
                                    chGmStrideB, static_cast<uint32_t>(tmpChStrideB),
                                    rValid, rowSrcStrideB, rowDstStrideB);
                                CT_IF (sW == 1U) {
                                    PipeBarrier<PIPE_ALL>();
                                }
                                SetFlag<HardEvent::MTE3_V>(evM3);
                                ++mte3Toggle;
                            } else {
                                __ubuf__ IntlvT* pTmpDst = reinterpret_cast<__ubuf__ IntlvT*>(ub0 + genOffTmpBase + rh * genTmpSlotBytes);
                                CT_IF (sW == 1U) {
                                    VF_CALL<VfCopy256B>(
                                        reinterpret_cast<__ubuf__ half*>(pTmpDst),
                                        reinterpret_cast<__ubuf__ half*>(ub0 + genOffIn),
                                        (curNReal * ubM * sizeof(OutT) + 255U) / 256U);
                                } else {
                                    runHorizIntlv(pTmpDst, ub0 + genOffIn, genInChBytes, curNReal, ubM, curA.mReal, dstChElems);
                                }
                                SetFlag<HardEvent::V_FIX>(EVENT_ID0);
                                ++vInToggle;
                            }
                        } // end rh

                        CT_IF (usePackH) {
                            const uint32_t pkSlot = genDualPack ? (mte3Toggle & 1U) : 0U;
                            const auto evPack = pkSlot ? EVENT_ID1 : EVENT_ID0;
                            const uint32_t curPackOff = pkSlot ? genOffPack1 : genOffPack0;
                            if (genDualPack ? (mte3Toggle >= 2U) : (mte3Toggle >= 1U)) {
                                WaitFlag<HardEvent::MTE3_V>(evPack);
                            }

                            const uint32_t yRow0 = stackBatches ? 0U : (curA.yb0 * sH);
                            const uint32_t yRowsValid = stackBatches
                                ? (curA.curRows * sH)
                                : (((hi - yRow0) < (curA.curRows * sH)) ? (hi - yRow0) : (curA.curRows * sH));
                            const uint32_t chValidB = yRowsValid * wi * sizeof(OutT);
                            const uint32_t curPackStrideB = AlignUp32(((sH >= 3U) ? (curA.curRows * sH) : yRowsValid) * wi * sizeof(OutT));
                            const uint32_t chPackElems = curPackStrideB / sizeof(OutT);
                            const uint32_t dropLast = (!stackBatches && (curA.curRows * sH > yRowsValid)) ? 1U : 0U;

                            runPackH(reinterpret_cast<__ubuf__ IntlvT*>(ub0 + curPackOff),
                                     ub0 + genOffTmpBase, genTmpSlotBytes,
                                     curNReal, curA.curRows, dstChElems, chPackElems, dropLast);
                            CT_IF (hasNegQw) {
                                SetFlag<HardEvent::V_FIX>(EVENT_ID1);
                                WaitFlag<HardEvent::V_FIX>(EVENT_ID1);
                            }
                            SetFlag<HardEvent::V_MTE3>(evPack);
                            WaitFlag<HardEvent::V_MTE3>(evPack);

                            const uint64_t chGmStrideB = static_cast<uint64_t>(dHwOut) * sizeof(OutT);
                            if (stackBatches) {
                                const uint64_t bBurstBytes = static_cast<uint64_t>(hi) * wi * sizeof(OutT);
                                const uint64_t bGmStrideB = static_cast<uint64_t>(cinTotal) * hwOut * sizeof(OutT);
                                const uint64_t gYOff = (static_cast<uint64_t>(bStart) * cinTotal + static_cast<uint64_t>(gi) * cinG + cStart + cLocal) * hwOut;
                                CopyUbToGmLoop<OutT>(
                                    gY + gYOff, curPackOff,
                                    static_cast<uint16_t>(curNReal), static_cast<uint32_t>(bBurstBytes),
                                    chGmStrideB, curPackStrideB, bCnt, bBurstBytes, bGmStrideB);
                            } else {
                                const uint64_t gYOff = yGrpBaseDn + static_cast<uint64_t>(cLocal) * dHwOut + static_cast<uint64_t>(yRow0) * wi;
                                CopyUbToGmLoop<OutT>(
                                    gY + gYOff, curPackOff,
                                    static_cast<uint16_t>(curNReal), chValidB,
                                    chGmStrideB, curPackStrideB, 1U, 0ULL, 0ULL);
                            }
                            SetFlag<HardEvent::MTE3_V>(evPack);
                            ++mte3Toggle;
                        }
                    } // end nt
                }

                if (dblL1A && (mtIdx + 1U < nMTiles)) {
                    if (mtIdx + 2U < nMTiles) {
                        SetFlag<HardEvent::MTE1_MTE2>(evA);
                    }
                    curA = nextA;
                } else if (!dblL1A && (mtIdx + 1U < nMTiles)) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    curA = loadAStrip(mtPhys(mtIdx + 1U), 0U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
            } // end mtIdx

            if constexpr (!kOutIsNdhwc) {
                CT_IF (phasePackAllN) {
                    drainL0(l0Toggle);
                    if (!useUnitFlag) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
                        if (pkDblL0C && nMTiles >= 2U) {
                            WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
                        }
                    }
                    WaitFlag<HardEvent::V_FIX>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                } else {
                    drainGenPipe();
                }
            }
            PipeBarrier<PIPE_ALL>();
        } // end bdLocal
    } // end gi
    } // end Engines C & D
}

#undef CT_CONST
#undef CT_IF
#undef CT_FIELD
#undef CT_RUNNER_NAME
