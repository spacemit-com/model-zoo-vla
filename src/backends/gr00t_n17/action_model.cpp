/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file action_model.cpp
 * @brief Independent diffusion graph with explicit half-precision boundaries.
 */
#include "action_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <ggml-spacemit/packed/half.h>
#include <ggml-spacemit/packed/vector_io.h>

namespace groot_k3 {
using namespace spacemit_packed;  // NOLINT(build/namespaces): local to this translation unit.
namespace {

constexpr const char* kProjectionNames[] = {"q", "k", "v", "o", "up", "down"};
constexpr size_t kTimeWidth = 1536, kTimeSplit = 2312;

template <size_t count>
void ProjectGroup(WorkerPool& pool, Tcm* tcm, const QuantizedRows& a,
    const std::array<const LinearWeight*, count>& weights, const std::array<Half*, count>& destinations) {
    std::array<const PackedI8*, count> matrices;
    std::array<QuantizedOutput, count> sinks{};
    for (size_t i = 0; i < count; ++i) {
        const auto& w = *weights[i];
        matrices[i] = &w.i8;
        auto& s = sinks[i];
        s.row_scales = a.scales.data();
        s.column_scales = w.scales.data();
        s.bias = w.bias.empty() ? nullptr : w.bias.data();
        s.half = destinations[i];
        s.round_before_bias = w.round_before_bias;
    }
    GemmI8Group(pool, tcm, a.packed, matrices.data(), sinks.data(), count);
}

FloatArray DecodePortable(const HalfArray& input) {
    FloatArray output(input.size());
    for (size_t i = 0; i < input.size(); ++i) output[i] = HalfToFloat(input[i]);
    return output;
}

const std::vector<Half>& GeluTable() {
    static const std::vector<Half> gelu = [] {
        std::vector<Half> values(65536);
        for (size_t i = 0; i < values.size(); ++i) values[i] = GeluHalf(i);
        return values;
    }();
    return gelu;
}

const std::vector<Half>& SiluTable() {
    static const std::vector<Half> table = [] {
        std::vector<Half> values(65536);
        for (size_t i = 0; i < values.size(); ++i) {
            float x = HalfToFloat(i);
            float sigmoid = HalfToFloat(FloatToHalf(1.0f / (1.0f + std::exp(-x))));
            values[i] = FloatToHalf(x * sigmoid);
        }
        return values;
    }();
    return table;
}

void ApplyActivation(WorkerPool& pool, Tcm* tcm, HalfArray* input, bool relu = false) {
    ApplyHalfLookup(pool, tcm, input, GeluTable().data(), relu);
}

HalfArray ModulatedNorm(WorkerPool& pool, ModelOps& ops, const HalfArray& x, const Half* scale, const Half* shift) {
    constexpr size_t width = 1536;
    (void)pool;
    return ops.NormHalf(x, width, nullptr, nullptr, 1e-5f, scale, shift);
}

}  // namespace

ActionModel::ActionModel(const std::string& assets, const std::string& auxiliary) {
    for (size_t i = 0; i < 4; ++i) {
        std::string prefix = assets + "/vl/block" + std::to_string(i) + "_";
        Block block;
        for (size_t j = 0; j < 6; ++j) block[j] = LinearWeight::Load(prefix + kProjectionNames[j] + ".matrix");
        vl_.push_back(std::move(block));
        BinaryReader reader(prefix + "norms.f16");
        std::array<FloatArray, 4> norms;
        for (auto& norm : norms) norm = DecodePortable(reader.Read<Half>(2048));
        reader.End();
        vl_norms_.push_back(std::move(norms));
    }
    for (size_t i = 0; i < 32; ++i) {
        char stem[32];
        std::snprintf(stem, sizeof(stem), "/dit_i8self/block%02zu_", i);
        Block block;
        for (size_t j = 0; j < 6; ++j)
            if (i % 2 || (j != 1 && j != 2)) {
                block[j] = LinearWeight::Load(assets + stem + kProjectionNames[j] + ".matrix");
                if (!block[j].i8.rows || block[j].quantization)
                    throw std::invalid_argument("Expected dit_i8self weight contract");
            }
        dit_.push_back(std::move(block));
    }
    for (size_t i = 0; i < 16; ++i) {
        char stem[32];
        std::snprintf(stem, sizeof(stem), "/dit_i8self/cross%02zu_", i);
        std::array<LinearWeight, 2> block;
        block[0] = LinearWeight::Load(assets + stem + "k.matrix");
        block[1] = LinearWeight::Load(assets + stem + "v.matrix");
        cross_.push_back(std::move(block));
    }
    tail_ = LinearWeight::Load(assets + "/dit_i8self/tail.matrix");
    for (size_t i = 0; i < 2; ++i) {
        std::string suffix = "/layer" + std::to_string(i + 1) + ".matrix";
        state_[i] = LinearWeight::Load(auxiliary + "/state_encoder" + suffix);
        decoder_[i] = LinearWeight::Load(auxiliary + "/action_decoder" + suffix);
    }
    for (size_t i = 0; i < 3; ++i)
        encoder_[i] = LinearWeight::Load(auxiliary + "/action_encoder/layer" + std::to_string(i + 1) + ".matrix");
}

void ActionModel::PrepareTimeSuffix(WorkerPool& pool, Tcm* tcm, const std::array<HalfArray, 4>& times) {
    time_ids_.fill(nullptr);
    const auto& weight = encoder_[1];
    // On this geometry GemmPartition sums two FP32 partials, split at depth 2312.
    // Only the second partial is entirely time-dependent.
    if (!tcm || tcm->Capacity() != 380 * 1024 || pool.Size() != 8 ||
        weight.f16.rows != kTimeWidth || weight.f16.depth != 2 * kTimeWidth || weight.f16.panel_rows != 32 ||
        weight.quantization || weight.i8.rows) return;
    const auto& banks = tcm->Blocks();
    for (size_t i = 0; i < 4; ++i) {
        size_t x = pool.TcmBlock(i), y = pool.TcmBlock(i + 4);
        if (x >= banks.size() || y >= banks.size() || x >= 8 || y >= 8) return;
        uint64_t mask = (uint64_t{1} << (8 + x)) | (uint64_t{1} << (8 + y));
        if ((banks[x].cpu_mask & mask) != mask || (banks[y].cpu_mask & mask) != mask) return;
    }
    for (const auto& values : times) {
        if (values.size() != 64 * kTimeWidth) return;
        for (size_t row = 1; row < 64; ++row)
            if (!std::equal(values.begin(), values.begin() + kTimeWidth, values.begin() + row * kTimeWidth)) return;
    }
    constexpr size_t suffix = 2 * kTimeWidth - kTimeSplit;
    for (size_t step = 0; step < times.size(); ++step) {
        const auto& values = times[step];
        auto packed = PackF16(values.data(), 16, kTimeWidth, 16);
        auto first = packed.data.begin();
        time_prefix_[step].assign(first, first + 16 * (kTimeSplit - kTimeWidth));
        auto& constant = time_suffix_[step];
        constant.resize(kTimeWidth);
        pool.Run([&](size_t id) {
            auto* ap = reinterpret_cast<Half*>(tcm->Data(pool.TcmBlock(id)));
            auto* bp = ap + 16 * suffix;
            auto* acc = reinterpret_cast<float*>(bp + 32 * suffix);
            CopyBytes(ap, packed.data.data() + 16 * (kTimeSplit - kTimeWidth), 16 * suffix * sizeof(Half));
            for (size_t n = id * 32; n < kTimeWidth; n += 8 * 32) {
                CopyBytes(bp, weight.f16.data.data() + n * 2 * kTimeWidth + 32 * kTimeSplit, 32 * suffix * sizeof(Half));
                TileF16Accumulate(ap, bp, suffix / 8, acc, 32, false);
                std::copy_n(acc, 32, constant.data() + n);
            }
        });
        time_ids_[step] = &values;
    }
}

HalfArray ActionModel::TimeProjection(WorkerPool& pool, Tcm& tcm, const HalfArray& action, size_t step) const {
    auto packed = PackLinearInput(pool, &tcm, action, kTimeWidth);
    auto bank = [&](size_t id) { return reinterpret_cast<Half*>(tcm.Data(pool.TcmBlock(id))); };
    const auto& weight = encoder_[1];
    // Publish the paired banks' immutable input halves before computing any output columns.
    pool.Run([&](size_t id) {
        for (size_t m = 0; m < 32; m += 16) {
            auto* dest = bank(id) + m * kTimeSplit;
            CopyBytes(dest, packed.data.data() + ((id < 4 ? 0 : 32) + m) * kTimeWidth, 16 * kTimeWidth * sizeof(Half));
            CopyBytes(dest + 16 * kTimeWidth, time_prefix_[step].data(), 16 * (kTimeSplit - kTimeWidth) * sizeof(Half));
        }
    });
    HalfArray out(64 * kTimeWidth);
    pool.Run([&](size_t id) {
        auto* bp = bank(id) + 32 * kTimeSplit;
        auto* acc = reinterpret_cast<float*>(bp + 32 * kTimeSplit);
        for (size_t n = id * 32; n < kTimeWidth; n += 8 * 32) {
            CopyBytes(bp, weight.f16.data.data() + n * 2 * kTimeWidth, 32 * kTimeSplit * sizeof(Half));
            for (size_t m = 0; m < 64; m += 16) {
                const Half* ap = bank(id % 4 + (m < 32 ? 0 : 4)) + (m % 32) * kTimeSplit;
                TileF16Accumulate(ap, bp, kTimeSplit / 8, acc + m * 32, 32, false);
            }
            auto* suffix = reinterpret_cast<float*>(bp);
            auto* bias = reinterpret_cast<Half*>(suffix + 32);
            CopyBytes(suffix, time_suffix_[step].data() + n, 32 * sizeof(float));
            if (!weight.bias.empty()) CopyBytes(bias, weight.bias.data() + n, 32 * sizeof(Half));
            for (size_t m = 0; m < 64; ++m) {
                auto* row = acc + m * 32;
                AddFloat(suffix, row, row, 32);
                FinishFloat(row, weight.bias.empty() ? nullptr : bias, nullptr, out.data() + m * kTimeWidth + n,
                    32, weight.round_before_bias);
            }
        }
    });
    return out;
}

HalfArray ActionModel::VisualLanguage(WorkerPool& pool, Tcm* tcm, const HalfArray& input) const {
    if (input.empty() || input.size() % 2048) throw std::invalid_argument("VL input shape");
    ModelOps ops(pool, tcm);
    HalfArray hidden = input;
    size_t rows = input.size() / 2048;
    AttentionOptions attention;
    attention.query_heads = attention.kv_heads = 32;
    attention.head_width = 64;
    attention.half_scores = attention.half_pre_scale = true;
    for (size_t i = 0; i < vl_.size(); ++i) {
        const auto& block = vl_[i];
        const auto& norms = vl_norms_[i];
        auto norm = ops.NormHalf(hidden, 2048, &norms[0], &norms[1], 1e-5f);
        auto q = ops.LinearHalf(norm, block[0]);
        auto k = ops.LinearHalf(norm, block[1]);
        auto v = ops.LinearHalf(norm, block[2]);
        auto context = AttentionHalf(pool, tcm, q, k, v, rows, rows, attention);
        hidden = ops.LinearHalf(context, block[3], &hidden);
        norm = ops.NormHalf(hidden, 2048, &norms[2], &norms[3], 1e-5f);
        auto up = ops.LinearHalf(norm, block[4]);
        ApplyActivation(pool, tcm, &up);
        hidden = ops.LinearHalf(up, block[5], &hidden);
    }
    return hidden;
}

std::pair<HalfArray, HalfArray> ActionModel::CrossKeyValue(WorkerPool& pool, Tcm* tcm, const HalfArray& input) const {
    if (input.empty() || input.size() % 2048) throw std::invalid_argument("Cross KV input shape");
    size_t extent = input.size() / 2048 * 1536;
    std::pair<HalfArray, HalfArray> output{HalfArray(16 * extent), HalfArray(16 * extent)};
    ModelOps ops(pool, tcm);
    auto quantized = ops.QuantizeHalf(input, 2048);
    bool shared = std::all_of(cross_.begin(), cross_.end(), [](const auto& b) {
        return b[0].i8.rows && !b[0].quantization && b[1].i8.rows && !b[1].quantization;
    });
    if (shared) {
        std::array<const LinearWeight*, 32> weights;
        std::array<Half*, 32> dest;
        for (size_t i = 0; i < 16; ++i) {
            weights[2 * i] = &cross_[i][0];
            weights[2 * i + 1] = &cross_[i][1];
            dest[2 * i] = output.first.data() + i * extent;
            dest[2 * i + 1] = output.second.data() + i * extent;
        }
        ProjectGroup(pool, tcm, quantized, weights, dest);
        return output;
    }
    for (size_t i = 0; i < 16; ++i) {
        auto key = cross_[i][0].i8.rows && !cross_[i][0].quantization ? ops.LinearQuantized(quantized, cross_[i][0])
                                                                        : ops.LinearHalf(input, cross_[i][0]);
        auto value = cross_[i][1].i8.rows && !cross_[i][1].quantization ? ops.LinearQuantized(quantized, cross_[i][1])
                                                                        : ops.LinearHalf(input, cross_[i][1]);
        std::copy(key.begin(), key.end(), output.first.begin() + i * extent);
        std::copy(value.begin(), value.end(), output.second.begin() + i * extent);
    }
    return output;
}

HalfArray ActionModel::Denoise(WorkerPool& pool, Tcm* tcm, const HalfArray& input, const HalfArray& key,
    const HalfArray& value, const HalfArray& modulation, const HalfArray& output_modulation,
    const std::vector<uint8_t>& visual, std::vector<HalfArray>* trace, std::array<PackedAttentionKV, 16>* packed_kv) const {
    size_t tokens = visual.size();
    if (input.size() != 65 * 1536 || !tokens || key.size() != 16 * tokens * 1536 || key.size() != value.size() ||
        modulation.size() != 32 * 3072 || output_modulation.size() != 3072)
        throw std::invalid_argument("DiT input shape");
    ModelOps ops(pool, tcm);
    HalfArray hidden = input;
    AttentionOptions attention;
    attention.query_heads = attention.kv_heads = 32;
    attention.head_width = 48;
    attention.half_scores = attention.half_pre_scale = true;
    std::vector<uint8_t> keep(tokens);
    for (size_t i = 0; i < 32; ++i) {
        const auto& block = dit_[i];
        auto norm =
            ops.QuantizeHalf(hidden, 1536, true, modulation.data() + i * 3072, modulation.data() + i * 3072 + 1536);
        HalfArray q, k, v;
        size_t offset = 0;
        attention.packed_kv = nullptr;
        const bool staged_self = i % 2 && ops.StageSelfQkv(norm, block.data());
        if (i % 2) {
            if (!staged_self) {
                q.resize(hidden.size());
                k.resize(hidden.size());
                v.resize(hidden.size());
                std::array<const LinearWeight*, 3> weights{&block[0], &block[1], &block[2]};
                std::array<Half*, 3> dest{q.data(), k.data(), v.data()};
                ProjectGroup(pool, tcm, norm, weights, dest);
            }
            attention.keep = nullptr;
        } else {
            q = ops.LinearQuantized(norm, block[0]);
            offset = (i / 2) * tokens * 1536;
            if (packed_kv) attention.packed_kv = &(*packed_kv)[i / 2];
            for (size_t j = 0; j < tokens; ++j) keep[j] = (i % 4 == 0) ? !visual[j] : visual[j] != 0;
            attention.keep = keep.data();
        }
        auto context = staged_self ? StagedSelfAttention(pool, *tcm, attention) :
            AttentionHalf(pool, tcm, q, i % 2 ? k : key, i % 2 ? v : value, 65, i % 2 ? 65 : tokens, attention, offset);
        hidden = ops.LinearHalf(context, block[3], &hidden);
        hidden = ops.NormGeluResidual(hidden, block[4], block[5]);
        if (trace) trace->push_back(hidden);
    }
    auto norm = ModulatedNorm(pool, ops, hidden, output_modulation.data() + 1536, output_modulation.data());
    return ops.LinearHalf(norm, tail_);
}

HalfArray ActionModel::Auxiliary(
    WorkerPool& pool, Tcm* tcm, const std::string& name, const HalfArray& input, const HalfArray* time) const {
    ModelOps ops(pool, tcm);
    if (name == "state_encoder" || name == "action_decoder") {
        const auto& weights = name == "state_encoder" ? state_ : decoder_;
        auto hidden = ops.LinearHalf(input, weights[0]);
        ApplyActivation(pool, tcm, &hidden, true);
        return ops.LinearHalf(hidden, weights[1]);
    }
    if (name != "action_encoder" || !time || input.size() != 64 * 132 || time->size() != 64 * 1536)
        throw std::invalid_argument("Auxiliary input contract");
    auto action = ops.LinearHalf(input, encoder_[0]);
    for (size_t step = 0; step < time_ids_.size(); ++step) {
        if (time_ids_[step] != time || !tcm) continue;
        auto hidden = TimeProjection(pool, *tcm, action, step);
        ApplyHalfLookup(pool, tcm, &hidden, SiluTable().data());
        return ops.LinearHalf(hidden, encoder_[2]);
    }
    HalfArray joined(64 * 3072);
    for (size_t r = 0; r < 64; ++r) {
        std::copy_n(action.data() + r * 1536, 1536, joined.data() + r * 3072);
        std::copy_n(time->data() + r * 1536, 1536, joined.data() + r * 3072 + 1536);
    }
    auto hidden = ops.LinearHalf(joined, encoder_[1]);
    ApplyHalfLookup(pool, tcm, &hidden, SiluTable().data());
    return ops.LinearHalf(hidden, encoder_[2]);
}

}  // namespace groot_k3
