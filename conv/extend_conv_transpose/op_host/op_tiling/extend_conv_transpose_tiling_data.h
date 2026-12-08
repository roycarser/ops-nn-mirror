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
 * \file extend_conv_transpose_tiling_data.h
 * \brief Flat 512-byte 100%-scalar tiling descriptor for Chip 52 ExtendConvTranspose
 *        (100% compatible with both -DFORCE_TILING_CONST_PROPAGATION and dynamic GET_TILING_DATA,
 *        avoiding host-only std::array::operator[] in device __aicore__ builds).
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_EXTEND_CONV_TRANSPOSE_TILING_DATA_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_EXTEND_CONV_TRANSPOSE_TILING_DATA_H

#include <register/tilingdata_base.h>

namespace optiling {

// Total size = 48*4B + 16*8B + 16*8B + 16*4B = 192 + 128 + 128 + 64 = 512 bytes (8-byte aligned, zero padding).
// Every field is a plain scalar so CANN -DFORCE_TILING_CONST_PROPAGATION emits pure static constexpr scalars
// (no host-only std::array<T,N>) and dynamic GET_TILING_DATA shares an identical byte layout.
BEGIN_TILING_DATA_DEF(ExtendConvTransposeTilingData)
TILING_DATA_FIELD_DEF(uint32_t, core_num);
TILING_DATA_FIELD_DEF(uint32_t, engine_id);
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, depth);
TILING_DATA_FIELD_DEF(uint32_t, groups);
TILING_DATA_FIELD_DEF(uint32_t, cout_g);
TILING_DATA_FIELD_DEF(uint32_t, cin_g);
TILING_DATA_FIELD_DEF(uint32_t, ori_cout);
TILING_DATA_FIELD_DEF(uint32_t, ori_cin);
TILING_DATA_FIELD_DEF(uint32_t, ho);
TILING_DATA_FIELD_DEF(uint32_t, wo);
TILING_DATA_FIELD_DEF(uint32_t, hi);
TILING_DATA_FIELD_DEF(uint32_t, wi);
TILING_DATA_FIELD_DEF(uint32_t, hk);
TILING_DATA_FIELD_DEF(uint32_t, wk);
TILING_DATA_FIELD_DEF(uint32_t, sh);
TILING_DATA_FIELD_DEF(uint32_t, sw);
TILING_DATA_FIELD_DEF(uint32_t, dh);
TILING_DATA_FIELD_DEF(uint32_t, dw);
TILING_DATA_FIELD_DEF(uint32_t, pt);
TILING_DATA_FIELD_DEF(uint32_t, pb);
TILING_DATA_FIELD_DEF(uint32_t, pl);
TILING_DATA_FIELD_DEF(uint32_t, pr);
TILING_DATA_FIELD_DEF(uint32_t, g_dim);
TILING_DATA_FIELD_DEF(uint32_t, b_dim);
TILING_DATA_FIELD_DEF(uint32_t, m_dim);
TILING_DATA_FIELD_DEF(uint32_t, n_dim);
TILING_DATA_FIELD_DEF(uint32_t, rows_per_mtile);
TILING_DATA_FIELD_DEF(uint32_t, n_blk);
TILING_DATA_FIELD_DEF(uint32_t, k_tile);
TILING_DATA_FIELD_DEF(uint32_t, flags);
TILING_DATA_FIELD_DEF(uint32_t, l1_a_slot_bytes);
TILING_DATA_FIELD_DEF(uint32_t, l1_a1_off_bytes);
TILING_DATA_FIELD_DEF(uint32_t, l1_w_base_bytes);
TILING_DATA_FIELD_DEF(uint32_t, l1_w_total_bytes);
TILING_DATA_FIELD_DEF(uint32_t, a16w8_enlarge);
TILING_DATA_FIELD_DEF(uint32_t, yb_total);
TILING_DATA_FIELD_DEF(uint32_t, xb_total);
TILING_DATA_FIELD_DEF(uint32_t, bbox_kh);
TILING_DATA_FIELD_DEF(uint32_t, bbox_kw);
TILING_DATA_FIELD_DEF(int32_t, bbox_qh_max);
TILING_DATA_FIELD_DEF(int32_t, bbox_qw_max);
TILING_DATA_FIELD_DEF(uint32_t, max_halo_top);
TILING_DATA_FIELD_DEF(uint32_t, max_halo_bot);
TILING_DATA_FIELD_DEF(uint32_t, quant_mode);
TILING_DATA_FIELD_DEF(uint32_t, fixed_shift_val);
TILING_DATA_FIELD_DEF(int32_t, offset_x);
TILING_DATA_FIELD_DEF(uint32_t, m_split_gran);

// Packed fastpath phase descriptors (sH * sW <= 16):
//   ph_lo_P: sub_kh[7:0] | sub_kw[15:8] | sub_dilh[23:16] | sub_dilw[31:24] |
//            kh_max[39:32] | step_kh[47:40] | kw_max[55:48] | step_kw[63:56]
//   ph_hi_P: qh_max[7:0] | qw_max[15:8] | flags_p[23:16] | rsv0[31:24] |
//            out_h_cnt[47:32] | out_w_cnt[63:48]
//   ph_woff_P: group-relative starting K1 fractal index for phase P in Polyphase-Native Fractal weight
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_0);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_1);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_2);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_3);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_4);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_5);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_6);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_7);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_8);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_9);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_10);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_11);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_12);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_13);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_14);
TILING_DATA_FIELD_DEF(uint64_t, ph_lo_15);

TILING_DATA_FIELD_DEF(uint64_t, ph_hi_0);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_1);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_2);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_3);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_4);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_5);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_6);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_7);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_8);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_9);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_10);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_11);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_12);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_13);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_14);
TILING_DATA_FIELD_DEF(uint64_t, ph_hi_15);

TILING_DATA_FIELD_DEF(uint32_t, ph_woff_0);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_1);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_2);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_3);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_4);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_5);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_6);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_7);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_8);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_9);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_10);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_11);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_12);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_13);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_14);
TILING_DATA_FIELD_DEF(uint32_t, ph_woff_15);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ExtendConvTranspose, ExtendConvTransposeTilingData);

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_EXTEND_CONV_TRANSPOSE_TILING_DATA_H
