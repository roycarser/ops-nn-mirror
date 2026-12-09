/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * FmPartloadProcessor: fmap chunked over Cin through the shared two-buffer L1
 * ping-pong, weight one-shot fullload into L1. Reuses CinSplitProcessor's
 * unified group/batch/chunk loop with weightWithFirstChunk=false (composition,
 * no duplicated loop code).
 *
 * Mode-agnostic: the M-mode / HW-mode spatial iteration is delegated to the
 * Scheme module, so this processor composes with either scheme.
 */
#ifndef FM_PARTLOAD_PROCESSOR_H
#define FM_PARTLOAD_PROCESSOR_H

#include "../cin_split/cin_split_processor.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, bool OneBatch = false>
struct FmPartloadProcessor {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    using State = CinState<BlockCtx, TilingData>;

    Scheme scheme_;
    CinSplitProcessor<BlockCtx, TilingData, Scheme, OneBatch> base_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> setupFmapGmBatch_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;

    // FM-partload uses the host-decided kAL1 to derive cinL1 (one fmap L1 buffer
    // sized by aL1SpaceSize), unlike the cin-split heuristic.
    // Non-null hoL0Out enables single-batch strideH compaction refinements (never
    // triggered by FmPartloadInnerBatchProcessor, which passes nullptr).
    __aicore__ inline void InitStateFm(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                       uint32_t* hoL0Out = nullptr) const
    {
        constexpr uint32_t GK0 = BlockCtx::GK0;
        constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;
        uint32_t coutAligned = static_cast<uint32_t>(AlignB(tiling.cout, GN0));
        uint32_t k1Total = blockCtx.k1Total;
        state.n1Total = coutAligned / GN0;
        state.n1PerCore = blockCtx.n1PerCore;
        state.l1Pingpong = 0;
        state.l0pp = 0;
        // The per-buffer size comes from the tiling (aL1SpaceSize), so the A1
        // buffer count must mirror the tiling's pBufferFlag bit3 (AL1_DB): a
        // single buffer with serialized cin-block preloads when the bit is off,
        // with weight/bias/scale placed right after it.
        state.al1Db = (tiling.pBufferFlag & AL1_DB_FLAG) != 0;

        state.cinL1 = static_cast<uint32_t>(AlignB(tiling.kAL1 / tiling.kernelHxkernelW, GK0));

        // Mode-specific L1 width (M-mode: full width; HW-mode: block W window).
        FmapRange r = scheme_.ResolveBlockWindow(blockCtx, tiling);
        state.orgWin = r.orgWin;

        state.al1BufBytes = tiling.aL1SpaceSize;
        uint32_t al1ElemPerBuf = tiling.aL1SpaceSize / sizeof(FmapT);

        uint32_t al1BufCnt = state.al1Db ? DOUBLE_BUFFER_NUM : 1;
        uint32_t bl1ElemCount = k1Total * state.n1PerCore * GN0 * GK0;
        ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout;
        state.l1 = l1Layout(tiling, al1BufCnt, al1ElemPerBuf, bl1ElemCount);
        // L1 overflow: shrink the per-chunk cin width in LCM(GK0, GK0Fmap) groups
        // (both the Mmad and A1/L0A fractal alignments must hold); skip shrinking
        // when nothing fits — it would only explode the cin-block count.
        constexpr uint32_t CIN_SPLIT_GCD = (GK0 < GK0Fmap) ? GK0 : GK0Fmap;
        constexpr uint32_t CIN_SPLIT_ALIGN = GK0 * GK0Fmap / CIN_SPLIT_GCD;
        if (state.l1.endBytes > TOTAL_L1_SIZE) {
            uint32_t rowElems = al1ElemPerBuf / state.cinL1; // host pair implies maxHi*orgWin
            uint32_t bl1Bytes = state.l1.bl1ElemCount * sizeof(WeightT);
            uint32_t tailBytes = state.l1.endBytes - state.l1.bl1OffBytes - bl1Bytes;
            uint32_t cinAlignBytes = rowElems * CIN_SPLIT_ALIGN * sizeof(FmapT);
            uint32_t cinBudget = 0;
            if (cinAlignBytes > 0 && bl1Bytes + tailBytes + ADDR_ALIGN_SIZE < TOTAL_L1_SIZE) {
                uint32_t al1Avail = (TOTAL_L1_SIZE - bl1Bytes - tailBytes - ADDR_ALIGN_SIZE) / al1BufCnt;
                if (al1Avail >= cinAlignBytes) {
                    cinBudget = al1Avail / cinAlignBytes * CIN_SPLIT_ALIGN;
                }
            }
            if (cinBudget != 0 && cinBudget < state.cinL1) {
                state.cinL1 = cinBudget;
                al1ElemPerBuf = rowElems * state.cinL1;
                state.al1BufBytes = al1ElemPerBuf * sizeof(FmapT);
                state.l1 = l1Layout(tiling, al1BufCnt, al1ElemPerBuf, bl1ElemCount);
            }
        }
        if (hoL0Out != nullptr && CanCompactStrideH<BlockCtx>(tiling)) {
            constexpr uint32_t MMAD_MAX_M = 4095u;
            uint32_t effHoL0 = blockCtx.hoL0;
            uint32_t fullCin = static_cast<uint32_t>(AlignB(tiling.singleCoreCi, CIN_SPLIT_ALIGN));
            uint32_t wout = static_cast<uint32_t>(tiling.wout);
            if constexpr (!Scheme::isHw) {
                uint32_t nL0Aligned = static_cast<uint32_t>(AlignB(tiling.nL0, GN0));
                uint32_t kL0 = static_cast<uint32_t>(tiling.kL0);
                if (wout > 0 && nL0Aligned > 0 && kL0 > 0 && (blockCtx.mIdxStart % wout) == 0 &&
                    (effHoL0 % wout) != 0) {
                    uint32_t maxMByL0C = BlockCtx::L0C_ELEMS / nL0Aligned;
                    uint32_t maxMByL0A = BlockCtx::AL0_BUF_ELEMS / kL0;
                    uint32_t maxML0 = (maxMByL0C < maxMByL0A) ? maxMByL0C : maxMByL0A;
                    if (maxML0 > MMAD_MAX_M) {
                        maxML0 = MMAD_MAX_M;
                    }
                    uint32_t alignedRows = maxML0 / wout;
                    while (alignedRows > 0 && ((alignedRows * wout) % GM0) != 0) {
                        --alignedRows;
                    }
                    uint32_t alignedM = alignedRows * wout;
                    uint32_t candCin = (fullCin > state.cinL1) ? fullCin : state.cinL1;
                    if (alignedRows > 0 && alignedM <= blockCtx.actualM &&
                        (alignedM >= effHoL0 ||
                         CeilDiv(blockCtx.actualM, alignedM) <= CeilDiv(blockCtx.actualM, effHoL0)) &&
                        static_cast<uint64_t>(alignedRows) * state.orgWin <= 0xFFFFULL &&
                        static_cast<uint64_t>(alignedRows) * state.orgWin * candCin * sizeof(FmapT) <=
                            state.al1BufBytes) {
                        effHoL0 = alignedM;
                        *hoL0Out = alignedM;
                    }
                }
            }
            uint32_t maxCompactHi =
                (!Scheme::isHw && wout > 0 && (blockCtx.mIdxStart % wout) == 0 && (effHoL0 % wout) == 0) ?
                    (effHoL0 / wout) :
                    (scheme_.MaxChunkHoSpan(blockCtx, tiling) + 1);
            if (maxCompactHi > static_cast<uint32_t>(tiling.hout)) {
                maxCompactHi = static_cast<uint32_t>(tiling.hout);
            }
            if (fullCin > state.cinL1 &&
                static_cast<uint64_t>(maxCompactHi) * state.orgWin * fullCin * sizeof(FmapT) <= state.al1BufBytes) {
                state.cinL1 = fullCin;
            }
        }
        state.cinL1Blocks = static_cast<uint32_t>(CeilDiv(AlignB(tiling.singleCoreCi, GK0Fmap), state.cinL1));
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtxIn, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtxIn.active || blockCtxIn.actualCo == 0 || blockCtxIn.singleCoreBatch == 0)
            return;
        BlockCtx blockCtx = blockCtxIn;
        State state;
        InitStateFm(blockCtx, tiling, state, &blockCtx.hoL0);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);

        Process(blockCtx, tiling, state, x, filter, bias, y, ep);

        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }

private:
    // Unified group-axis / inner-batch / spatial-chunk loop reusing the
    // cin-split chunk machinery with the one-shot weight load per group. The
    // scheme's group plan degenerates to a single step in HW-mode.
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, State& state, GM_ADDR x,
                                   GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        bool needLoadBias = true;
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            blockCtx.actualCo = groupPlan.actualCo;
            GlobalTensor<BiasT> biasGm;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            GlobalTensor<uint64_t> scale0Gm, scale1Gm;
            GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;
            setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                     groupPlan.groupChanOff, scheme_.OutBaseOff(blockCtx, tiling), state.fmapGm, state.filterGm, biasGm,
                     outputGm, output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            // Per-group N stride for the shared LoadWeightL1Block addressing.
            state.n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;

            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
            loadBiasScale_(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, state.l1);
            LocalTensor<WeightT> bl1Full(TPosition::B1, state.l1.bl1OffBytes, state.l1.bl1ElemCount);
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            loadWeight_(blockCtx, tiling, state.filterGm, bl1Full);

            SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            // Gate every later Fixpipe on the bias/scale/relu L1 copy. Legacy
            // behaviour armed this whenever the (single) bias load ran, regardless
            // of hasBias — vector quant/relu must be covered too.
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));

            uint32_t kL0 = static_cast<uint32_t>(tiling.kL0);
            uint32_t kL0Iters = static_cast<uint32_t>(CeilDiv(blockCtx.kTotalFmap, kL0));
            if constexpr (OneBatch) {
                // BatchOne key: fmapGm is already based at batchStart (SetupGmTool) and
                // curBatchIdx was set by the scheduler; skip the loop and the re-base.
                base_.ProcessOneBatch(blockCtx, tiling, state, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0,
                                      kL0Iters, y, y1, x, groupPlan.groupCoutOff, groupPlan.groupChanOff, 0, false,
                                      needLoadBias);
            } else {
                for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                    blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                    setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, state.fmapGm);
                    base_.ProcessOneBatch(blockCtx, tiling, state, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                          kL0, kL0Iters, y, y1, x, groupPlan.groupCoutOff, groupPlan.groupChanOff,
                                          batchIdx, false, needLoadBias);
                }
            }
            if (tiling.hasBias && tiling.nL0 < tiling.nBL1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
            needLoadBias = true;
        }
    }
};

} // namespace small_conv

#endif // FM_PARTLOAD_PROCESSOR_H
