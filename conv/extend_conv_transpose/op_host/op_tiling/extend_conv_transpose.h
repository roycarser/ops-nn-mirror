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
 * \file extend_conv_transpose.h
 * \brief Host tiling constants and planner declarations for Chip 52 ExtendConvTranspose.
 */
#ifndef EXTEND_CONV_TRANSPOSE_TILING_ADVANCE_H
#define EXTEND_CONV_TRANSPOSE_TILING_ADVANCE_H

#include <cstdint>
#include "exe_graph/runtime/tiling_context.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/common/conv_backprop_input_context_utils.h"
#include "extend_conv_transpose_tiling_data.h"

namespace Ops {
namespace NN {
namespace Conv {

enum ConvT52Engine : uint32_t {
    ENGINE_A_GEMM_1X1_S1 = 0U,
    ENGINE_B_CONV_S1 = 1U,
    ENGINE_C_SUBPIXEL = 2U,
    ENGINE_D_POLYPHASE = 3U,
};

enum ConvT52Flags : uint32_t {
    FLAG_USE_PACK_H = 1U << 0,
    FLAG_USE_UNIT_FLAG = 1U << 1,
    FLAG_STACK_BATCHES = 1U << 2,
    FLAG_WEIGHT_IN_L1 = 1U << 3,
    FLAG_PHASE_PACK_ALL_N = 1U << 4,
    FLAG_A16W8_FZ = 1U << 5,
    FLAG_DIRECT_BULK_W = 1U << 6,
    FLAG_PAD_COUT_C1A = 1U << 7,
    FLAG_DOUBLE_BUF_L1A = 1U << 8,
    FLAG_USE_L1_BANK_HALF = 1U << 9,
    FLAG_ENGINE_B_FLAT_M = 1U << 10,
    FLAG_HAS_EMPTY_PHASE = 1U << 11,
    FLAG_HAS_NEG_QW = 1U << 12,
    FLAG_HAS_BIAS = 1U << 13,
    FLAG_EN_RELU = 1U << 14,
    FLAG_OUT_NDHWC = 1U << 15,
    FLAG_PER_PHASE_W = 1U << 16,
    FLAG_GROUP_TAIL = 1U << 17,
};

struct ConvT52HostInput {
    uint32_t coreCap = 8U;
    uint32_t batch = 1U;
    uint32_t depth = 1U;
    uint32_t oriGroups = 1U;
    uint32_t oriCout = 16U;
    uint32_t oriCin = 16U;
    uint32_t enlarge = 1U;
    uint32_t realG = 1U;
    uint32_t ho = 1U;
    uint32_t wo = 1U;
    uint32_t hi = 1U;
    uint32_t wi = 1U;
    uint32_t hk = 1U;
    uint32_t wk = 1U;
    uint32_t sh = 1U;
    uint32_t sw = 1U;
    uint32_t dh = 1U;
    uint32_t dw = 1U;
    uint32_t pt = 0U;
    uint32_t pb = 0U;
    uint32_t pl = 0U;
    uint32_t pr = 0U;
    uint32_t xBytes = 2U;
    uint32_t wBytes = 2U;
    uint32_t yBytes = 2U;
    bool isFilterFz = false;
    bool isOutNdhwc = false;
    bool hasBias = false;
    bool enRelu = false;
    uint32_t quantMode = 0U;
    uint32_t fixedShiftVal = 42U;
    int32_t offsetX = 0;
};

// Pure planner entry point (unit-testable and reusable across gert TilingContext & standalone tools).
bool PlanExtendConvTransposeChip52(const ConvT52HostInput& in, optiling::ExtendConvTransposeTilingData& td);

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // EXTEND_CONV_TRANSPOSE_TILING_ADVANCE_H
