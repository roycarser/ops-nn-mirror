/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_extend_conv_transpose_tilling_runtime.cpp
 * \brief
 */
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "graph/graph.h"
#define private public
#define protected public
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "test_cube_util.h"

#define SUCCESS 0

using namespace std;
using namespace ge;

namespace {
extern std::string GetTestSuiteName();
extern std::string GetTestCaseName();

struct DirectFzGroupExpect {
    bool enabled = false;
    uint8_t enlarge = 0;
    uint32_t group = 0;
    uint32_t ori_group = 0;
    uint32_t cin_g = 0;
    uint32_t cout_g = 0;
};

struct ExtendConvTransposeTilingTestParam {
    string case_name;
    string soc_version;
    string short_soc_version;
    string compile_info;

    ge::DataType x_dtype;
    ge::DataType filter_dtype;
    ge::DataType y_dtype;

    std::initializer_list<int64_t> input_size;
    std::initializer_list<int64_t> filter_ori_shape;
    std::initializer_list<int64_t> filter_shape;
    std::initializer_list<int64_t> out_backprop_ori_shape;
    std::initializer_list<int64_t> out_backprop_shape;
    std::initializer_list<int64_t> y_ori_shape;
    std::initializer_list<int64_t> y_shape;
    std::initializer_list<int64_t> bias_shape;
    std::initializer_list<int64_t> scale_shape;

    ge::Format input_size_format;
    ge::Format filter_ori_format;
    ge::Format filter_format;
    ge::Format out_backprop_ori_format;
    ge::Format out_backprop_format;
    ge::Format y_ori_format;
    ge::Format y_format;
    ge::Format bias_format;
    ge::Format scale_format;

    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups;
    std::string data_format;
    std::vector<int64_t> output_padding;
    int64_t fusion_mode;

    bool parse_result;
    bool tiling_result;

    // output
    uint32_t block_dim;
    uint64_t tiling_key;
    std::string tiling_data;
    std::string tiling_data_in_repo;
    bool check_exact_output = true;
    DirectFzGroupExpect direct_fz_expect;
    int64_t polyphase_weight_layout = 1;
};

class ExtendConvTransposeTilingRunTime : public testing::TestWithParam<ExtendConvTransposeTilingTestParam> {
protected:
    static void SetUpTestCase() { std::cout << "ExtendConvTransposeTilingRunTime SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ExtendConvTransposeTilingRunTime TearDown" << std::endl; }
};

template <typename T>
T ReadTilingField(const gert::TilingData* tiling_data, size_t offset)
{
    T value{};
    std::memcpy(&value, static_cast<const uint8_t*>(tiling_data->GetData()) + offset, sizeof(T));
    return value;
}

TEST_P(ExtendConvTransposeTilingRunTime, general_cases)
{
    ExtendConvTransposeTilingTestParam param = GetParam();
    std::cout << "run case " << param.case_name << std::endl;

    gert::StorageShape input_size = {param.input_size, param.input_size};
    gert::StorageShape filter_shape = {param.filter_ori_shape, param.filter_shape};
    gert::StorageShape out_backprop_shape = {param.out_backprop_ori_shape, param.out_backprop_shape};
    gert::StorageShape bias_shape = {param.bias_shape, param.bias_shape};
    gert::StorageShape scale_shape = {param.scale_shape, param.scale_shape};
    std::vector<gert::StorageShape> output_shapes(1, {param.y_ori_shape, param.y_shape});
    std::vector<void*> output_shapes_ref(1);

    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compile_info;
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(param.compile_info.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;

    GetPlatFormInfos(param.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    soc_infos["cube_vector_combine"] = "fuse"; // set fuse socversion

    map<string, string> soc_version_infos = {{"SoC_version", param.soc_version},
                                             {"Short_SoC_version", param.short_soc_version}};

    std::string op_type("ExtendConvTranspose");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    ASSERT_NE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo(), nullptr);

    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    if (param.parse_result) {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::TilingParseContext>()), ge::GRAPH_FAILED);
        return;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto tiling_data = gert::TilingData::CreateCap(2048);
    auto bias_dtype = ge::DT_FLOAT16;
    if (param.filter_dtype == ge::DT_INT8) {
        bias_dtype = ge::DT_INT32;
    }
    auto scale_dtype = ge::DT_UINT64;
    std::vector<void*> inputShape = {&input_size, &out_backprop_shape, &filter_shape};
    std::vector<uint32_t> irInstanceNum = {1U, 1U, 1U, 0U, 0U};
    if (param.bias_shape.size() != 0) {
        inputShape.push_back(&bias_shape);
        irInstanceNum[3] = 1U;
    }
    if (param.scale_shape.size() != 0) {
        inputShape.push_back(&scale_shape);
        irInstanceNum[4] = 1U;
    }
    const int64_t nodeNum = static_cast<int64_t>(inputShape.size());
    gert::TilingContextFaker faker;
    faker.SetOpType(op_type)
        .NodeIoNum(nodeNum, 1)
        .IrInstanceNum(irInstanceNum)
        .InputShapes(inputShape)
        .OutputShapes(output_shapes_ref)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.strides)},
                    {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.pads)},
                    {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.dilations)},
                    {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(param.groups)},
                    {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(param.data_format)},
                    {"output_padding",
                     Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(param.output_padding)},
                    {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"fusion_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(param.fusion_mode)},
                    {"y_quant_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"placehodlder", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                    {"fixed_shift_value",
                     Ops::NN::AnyValue::CreateFrom<int64_t>(param.filter_dtype == ge::DT_INT8 ? 13 : 42)},
                    {"_convt52_weight_layout",
                     Ops::NN::AnyValue::CreateFrom<int64_t>(param.polyphase_weight_layout)}})
        .NodeInputTd(0, DT_INT32, param.input_size_format, param.input_size_format)
        .NodeInputTd(1, param.x_dtype, param.out_backprop_ori_format, param.out_backprop_format)
        .NodeInputTd(2, param.filter_dtype, param.filter_ori_format, param.filter_format);
    size_t optTdIdx = 3;
    if (param.bias_shape.size() != 0) {
        faker.NodeInputTd(optTdIdx++, bias_dtype, param.bias_format, param.bias_format);
    }
    if (param.scale_shape.size() != 0) {
        faker.NodeInputTd(optTdIdx++, scale_dtype, param.scale_format, param.scale_format);
    }
    auto holder = faker.NodeOutputTd(0, param.y_dtype, param.y_ori_format, param.y_format)
                      .CompileInfo(&compile_info)
                      .Workspace(workspace)
                      .TilingData(tiling_data.get())
                      .Build();

    auto tiling_context = holder.GetContext<gert::TilingContext>();

    if (param.tiling_result) {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
        return;
    }
    auto tiling_key = tiling_context->GetOutputPointer<uint64_t>(0);
    auto block_dim = tiling_context->GetOutputPointer<uint32_t>(1);
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    ASSERT_EQ(*tiling_key, 0ULL);
    ASSERT_EQ(raw_tiling_data->GetDataSize(), 512U);
    ASSERT_GT(*block_dim, 0U);
    ASSERT_LE(*block_dim, 8U);

    constexpr size_t kCoreNumOff = 0U * sizeof(uint32_t);
    constexpr size_t kEngineIdOff = 1U * sizeof(uint32_t);
    constexpr size_t kGroupsOff = 4U * sizeof(uint32_t);
    constexpr size_t kCoutGOff = 5U * sizeof(uint32_t);
    constexpr size_t kCinGOff = 6U * sizeof(uint32_t);
    constexpr size_t kOriCinOff = 8U * sizeof(uint32_t);
    constexpr size_t kGDimOff = 23U * sizeof(uint32_t);
    constexpr size_t kBDimOff = 24U * sizeof(uint32_t);
    constexpr size_t kMDimOff = 25U * sizeof(uint32_t);
    constexpr size_t kNDimOff = 26U * sizeof(uint32_t);
    constexpr size_t kFlagsOff = 30U * sizeof(uint32_t);
    constexpr size_t kL1WBaseOff = 33U * sizeof(uint32_t);
    constexpr size_t kL1WTotalOff = 34U * sizeof(uint32_t);
    constexpr size_t kEnlargeOff = 35U * sizeof(uint32_t);

    const uint32_t coreNum = ReadTilingField<uint32_t>(raw_tiling_data, kCoreNumOff);
    const uint32_t engineId = ReadTilingField<uint32_t>(raw_tiling_data, kEngineIdOff);
    const uint32_t gDim = ReadTilingField<uint32_t>(raw_tiling_data, kGDimOff);
    const uint32_t bDim = ReadTilingField<uint32_t>(raw_tiling_data, kBDimOff);
    const uint32_t mDim = ReadTilingField<uint32_t>(raw_tiling_data, kMDimOff);
    const uint32_t nDim = ReadTilingField<uint32_t>(raw_tiling_data, kNDimOff);
    const uint32_t flags = ReadTilingField<uint32_t>(raw_tiling_data, kFlagsOff);
    const uint32_t l1WBase = ReadTilingField<uint32_t>(raw_tiling_data, kL1WBaseOff);
    const uint32_t l1WTotal = ReadTilingField<uint32_t>(raw_tiling_data, kL1WTotalOff);

    EXPECT_EQ(*block_dim, coreNum);
    EXPECT_EQ(coreNum, gDim * bDim * mDim * nDim);
    EXPECT_LE(engineId, 3U);
    EXPECT_NE(flags & (1U << 18), 0U);
    EXPECT_LE(static_cast<uint64_t>(l1WBase) + l1WTotal, 1008ULL * 1024ULL);

    if (param.direct_fz_expect.enabled) {
        const uint32_t enlarge = ReadTilingField<uint32_t>(raw_tiling_data, kEnlargeOff);
        const uint32_t cinG = ReadTilingField<uint32_t>(raw_tiling_data, kCinGOff);
        const uint32_t coutG = ReadTilingField<uint32_t>(raw_tiling_data, kCoutGOff);
        const uint32_t groups = ReadTilingField<uint32_t>(raw_tiling_data, kGroupsOff);
        const uint32_t oriCin = ReadTilingField<uint32_t>(raw_tiling_data, kOriCinOff);
        EXPECT_EQ(enlarge, static_cast<uint32_t>(param.direct_fz_expect.enlarge));
        EXPECT_EQ(cinG, param.direct_fz_expect.cin_g);
        EXPECT_EQ(coutG, param.direct_fz_expect.cout_g);
        EXPECT_EQ(groups, param.direct_fz_expect.group);
        EXPECT_GT(enlarge, 0U);
        EXPECT_EQ(oriCin / (cinG / enlarge), param.direct_fz_expect.ori_group);
    }
}

const string COMPILE_INFO_STR_FUSE = R"({"_pattern": "Extend_conv_transpose", "tiling_type": "binary",
                          "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                          "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                          "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                          "Intrinsic_fix_pipe_pre_conv_cast": true,
                          "Intrinsic_data_move_l12bt": true, "socVersion": "Ascend950",
                          "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 1048576,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 8,
                          "cube_core_cnt": 8, "vector_core_cnt": 8, "core_type_list": "CubeCore,VectorCore"}
                          })";

ExtendConvTransposeTilingTestParam cases_params_fuse[] = {

    {"net_ndhwc_int8_2_int8_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_INT8,
     {5},
     {512, 1, 2, 2, 256},
     {64, 16, 16, 32},
     {4, 512, 1, 20, 16},
     {4, 512, 1, 20, 16},
     {4, 256, 1, 40, 32},
     {4, 256, 1, 40, 32},
     {256},
     {256},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 32 5 5 1 0 0 1 0 0 2 4 256 512 256 512 16 16 1 20 16 1 40 32 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "512 256 1 256 128 256 1 1 1 1 256 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_int8_2_fp16_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 128},
     {32, 8, 16, 32},
     {1, 256, 1, 88, 80},
     {1, 256, 1, 88, 80},
     {1, 128, 1, 176, 160},
     {1, 128, 1, 176, 160},
     {128},
     {128},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 5 5 1 0 0 1 0 0 2 1 128 256 128 256 8 8 1 88 80 1 176 160 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "256 128 1 512 64 128 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_fp16_2_fp16_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {16, 4, 16, 16},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     258,
     "8 1 1 2 2 2 1 16 4 4 1 0 0 1 0 0 2 1 64 64 64 64 4 4 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 480 64 64 1 1 1 1 480 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_fp16_2_fp16_stride_2_pad_1",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 4, 4, 192},
     {256, 12, 16, 16},
     {1, 256, 1, 18, 7},
     {1, 256, 1, 18, 7},
     {1, 192, 1, 36, 14},
     {1, 192, 1, 36, 14},
     {192},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 1, 1, 1, 1},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 2 1 192 256 192 256 16 16 1 18 7 1 36 14 1 4 4 1 1 1 2 2 0 1 1 2 2 2 2 1 1 "
     "1 256 192 1 64 80 192 1 1 1 1 64 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_fp16_2_fp16_stride_2_no_scale",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 1},
     {64, 1, 16, 16},
     {1, 256, 1, 36, 64},
     {1, 256, 1, 36, 64},
     {1, 1, 1, 72, 128},
     {1, 1, 1, 72, 128},
     {1},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 16 4 4 1 0 0 1 0 0 2 1 1 256 1 256 16 16 1 36 64 1 72 128 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 "
     "16 1 576 16 16 1 1 1 1 576 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_int8_2_fp16_stride_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {512, 1, 4, 4, 64},
     {256, 4, 16, 32},
     {12, 512, 1, 4, 8},
     {12, 512, 1, 4, 8},
     {12, 64, 1, 16, 32},
     {12, 64, 1, 16, 32},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 4, 4},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 32 5 5 1 0 0 1 0 0 2 12 64 512 64 512 16 16 1 4 8 1 16 32 1 4 4 1 1 1 4 4 0 0 0 3 3 3 3 1 1 1 512 "
     "64 1 256 128 64 1 1 1 1 256 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_fp16_2_fp16_group_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 32},
     {16, 2, 16, 16},
     {1, 64, 1, 32, 60},
     {1, 64, 1, 32, 60},
     {1, 128, 1, 64, 120},
     {1, 128, 1, 64, 120},
     {128},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     4,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     2,
     "8 1 1 2 2 1 1 16 4 4 1 0 0 1 0 1 2 1 128 64 32 16 4 1 1 32 60 1 64 120 1 2 2 4 4 1 2 2 0 0 0 1 1 1 1 1 1 1 16 32 "
     "1 1024 32 32 2 2 1 1 3840 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_2_fp16_stride_2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {8, 4, 16, 32},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 1 64 64 64 64 2 2 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w8_2_fp16_stride_2_no_scale",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 1},
     {32, 1, 16, 32},
     {1, 256, 1, 36, 64},
     {1, 256, 1, 36, 64},
     {1, 1, 1, 72, 128},
     {1, 1, 1, 72, 128},
     {1},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 1 1 256 1 256 8 8 1 36 64 1 72 128 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 16 "
     "1 512 32 16 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w8_2_fp16_pertensor_quant_mode",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {8, 4, 16, 32},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {1},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 1 1 64 64 64 64 2 2 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w8_2_fp16_enable_relu",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {8, 4, 16, 32},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 176, 160},
     {1, 64, 1, 352, 320},
     {1, 64, 1, 352, 320},
     {64},
     {1},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     1,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 1 1 64 64 64 64 2 2 1 176 160 1 352 320 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 64 "
     "64 1 512 32 64 1 1 1 1 512 1 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w16_large_input",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 2, 2, 64},
     {32, 4, 16, 16},
     {1, 128, 1, 288, 112},
     {1, 128, 1, 288, 112},
     {1, 64, 1, 576, 224},
     {1, 64, 1, 576, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     258,
     "8 1 1 2 2 2 1 16 4 4 1 0 0 1 0 0 2 1 64 128 64 128 8 8 1 288 112 1 576 224 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "128 64 1 448 64 64 1 1 1 1 448 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_large_input",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 2, 2, 64},
     {16, 4, 16, 32},
     {1, 128, 1, 288, 112},
     {1, 128, 1, 288, 112},
     {1, 64, 1, 576, 224},
     {1, 64, 1, 576, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 1 64 128 64 128 4 4 1 288 112 1 576 224 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 "
     "128 64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w16_large_input_stride_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 4, 4, 64},
     {128, 4, 16, 16},
     {1, 128, 1, 112, 56},
     {1, 128, 1, 112, 56},
     {1, 64, 1, 448, 224},
     {1, 64, 1, 448, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 4, 4},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     514,
     "8 1 1 1 2 2 1 16 4 4 1 0 0 1 0 0 2 1 64 128 64 128 8 8 1 112 56 1 448 224 1 4 4 1 1 1 4 4 0 0 0 3 3 3 3 1 1 1 "
     "128 64 1 512 64 64 4 4 1 1 512 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_large_input_stride_4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 4, 4, 64},
     {64, 4, 16, 32},
     {1, 128, 1, 112, 56},
     {1, 128, 1, 112, 56},
     {1, 64, 1, 448, 224},
     {1, 64, 1, 448, 224},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 4, 4},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 32 4 5 1 0 0 1 0 0 2 1 64 128 64 128 4 4 1 112 56 1 448 224 1 4 4 1 1 1 4 4 0 0 0 3 3 3 3 1 1 1 "
     "128 64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    {"net_ndhwc_a16w16_multi_batch",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 64},
     {64, 4, 16, 16},
     {4, 256, 1, 40, 32},
     {4, 256, 1, 40, 32},
     {4, 64, 1, 80, 64},
     {4, 64, 1, 80, 64},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 2 1 16 4 4 1 0 0 1 0 0 2 4 64 256 64 256 16 16 1 40 32 1 80 64 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 "
     "64 1 832 16 64 1 1 1 1 832 0 0 0 0 0 0 0 0 42 "},

    {"net_ndhwc_a16w8_multi_batch",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {256, 1, 2, 2, 64},
     {32, 4, 16, 32},
     {4, 256, 1, 40, 32},
     {4, 256, 1, 40, 32},
     {4, 64, 1, 80, 64},
     {4, 64, 1, 80, 64},
     {64},
     {64},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     8,
     262146,
     "8 2 2 1 2 1 1 32 4 5 1 0 0 1 0 0 2 4 64 256 64 256 8 8 1 40 32 1 80 64 1 2 2 1 1 1 2 2 0 0 0 1 1 1 1 1 1 1 256 "
     "64 1 512 32 64 1 1 1 1 512 0 0 0 0 0 0 0 0 13 "},

    // Polyphase-Native Fractal A16W8 (enlarge=1, groups=ori_group)
    {"direct_fz_a16w8_origin_axis",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 1, 1, 16},
     {2, 1, 16, 32},
     {1, 64, 1, 5, 5},
     {1, 64, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     2,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 1, 2, 2, 16, 32}},

    {"direct_fz_a16w8_small_kernel",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {16, 1, 1, 1, 16},
     {1, 1, 16, 32},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {}},

    {"direct_fz_a16w8_small_kernel_groups2",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {32, 1, 1, 1, 16},
     {2, 1, 16, 32},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     2,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 1, 2, 2, 16, 16}},

    {"direct_fz_a16w8_small_kernel_enlarge2_groups4",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {128, 1, 1, 1, 8},
     {4, 1, 16, 32},
     {1, 128, 1, 5, 5},
     {1, 128, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {1, 32, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     4,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 1, 4, 4, 8, 32}},

    {"direct_fz_a16w8_small_kernel_tail_group",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {48, 1, 1, 1, 16},
     {6, 1, 16, 32},
     {1, 48, 1, 5, 5},
     {1, 48, 1, 5, 5},
     {1, 96, 1, 5, 5},
     {1, 96, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     6,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 1, 6, 6, 16, 8}},

    {"direct_fz_a16w8_small_kernel_capped_padding",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {24, 1, 1, 1, 8},
     {3, 1, 16, 32},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     3,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {true, 1, 3, 3, 8, 8}},

    {"direct_fz_a16w8_inner_product_cin_overflow",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {16384, 1, 1, 1, 16},
     {512, 1, 16, 32},
     {1, 16384, 1, 5, 5},
     {1, 16384, 1, 5, 5},
     {1, 8192, 1, 5, 5},
     {1, 8192, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     512,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x0ULL,
     "",
     "",
     false,
     {true, 1, 512, 512, 16, 32}},

    {"direct_fz_a16w8_group1_subformat",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {16, 1, 1, 1, 16},
     {1, 1, 16, 32},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     static_cast<ge::Format>(ge::GetFormatFromSub(ge::FORMAT_FRACTAL_Z, 1)),
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     true,
     0,
     0x40000ULL,
     "",
     "",
     false,
     {}},

    // Polyphase-Native Fractal storage 必须为 4D [G*K1_tot, N1_G, 16, C0_B]，8D 展开拒绝。
    {"direct_fz_rejects_expanded_8d_storage",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {24, 1, 1, 1, 8},
     {2, 1, 1, 1, 1, 1, 16, 32},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {1, 24, 1, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     3,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     ""},

    // Polyphase-Native Fractal 仅支持 kernel_d == 1。
    {"direct_fz_rejects_kernel_depth_greater_than_one",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_INT8,
     ge::DT_FLOAT16,
     {5},
     {16, 2, 1, 1, 16},
     {2, 1, 16, 32},
     {1, 16, 1, 5, 5},
     {1, 16, 1, 5, 5},
     {1, 16, 2, 5, 5},
     {1, 16, 2, 5, 5},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     ""},

    // Chip 52 BT/FB 单核 1024 通道硬件上限：8 核下 cinG=8208 (单核对齐 1040 > 1024) 必须拒绝。
    {"chip52_rejects_cin_core_exceeding_bt_1024",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {32, 1, 1, 1, 8208},
     {2, 513, 16, 16},
     {1, 32, 1, 4, 4},
     {1, 32, 1, 4, 4},
     {1, 8208, 1, 4, 4},
     {1, 8208, 1, 4, 4},
     {8208},
     {8208},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 1, 1},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     ""},

    // Fail-closed: missing _convt52_weight_layout=1 marker must be rejected.
    {"chip52_rejects_missing_polyphase_layout_attr",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {16, 4, 16, 16},
     {1, 64, 1, 8, 8},
     {1, 64, 1, 8, 8},
     {1, 64, 1, 16, 16},
     {1, 64, 1, 16, 16},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     "",
     "",
     false,
     {},
     0},

    // Fail-closed: legacy NDHWC filter format is rejected even when attr=1.
    {"chip52_rejects_legacy_ndhwc_filter_format",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {64, 1, 2, 2, 64},
     {1, 64, 1, 8, 8},
     {1, 64, 1, 8, 8},
     {1, 64, 1, 16, 16},
     {1, 64, 1, 16, 16},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NDHWC,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     ""},

    // Fail-closed: mismatched 4D Polyphase-Native Fractal storage shape must be rejected.
    {"chip52_rejects_wrong_polyphase_storage_shape",
     "SOC_L1_1024",
     "SOC_L1_1024",
     COMPILE_INFO_STR_FUSE,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     {5},
     {64, 1, 2, 2, 64},
     {15, 4, 16, 16},
     {1, 64, 1, 8, 8},
     {1, 64, 1, 8, 8},
     {1, 64, 1, 16, 16},
     {1, 64, 1, 16, 16},
     {},
     {},
     ge::FORMAT_ND,
     ge::FORMAT_NDHWC,
     ge::FORMAT_FRACTAL_Z,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_NCDHW,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     {1, 1, 1, 2, 2},
     {0, 0, 0, 0, 0, 0},
     {1, 1, 1, 1, 1},
     1,
     "NCDHW",
     {0, 0, 0, 0, 0},
     0,
     true,
     false,
     0,
     0,
     ""},
};

INSTANTIATE_TEST_CASE_P(Conv3DDX_cases_params_fuse, ExtendConvTransposeTilingRunTime,
                        testing::ValuesIn(cases_params_fuse));

} // namespace
