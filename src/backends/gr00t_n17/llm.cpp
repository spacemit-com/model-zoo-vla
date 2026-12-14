/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file llm.cpp
 * @brief Explicit Q/K normalization, multimodal RoPE, causal GQA and gated FFN.
 */
#include "llm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <ggml-spacemit/packed/half.h>
#include <ggml-spacemit/packed/vector_io.h>

namespace groot_k3 {
using namespace spacemit_packed;  // NOLINT(build/namespaces): local to this translation unit.
namespace {

HalfArray NormalizeRotate(WorkerPool &pool, const FloatArray &input, size_t heads, const FloatArray &gamma,
    const FloatArray &cosine, const FloatArray &sine) {
    constexpr size_t d = 128;
    HalfArray result(input.size());
    size_t tokens = input.size() / (heads * d);
    pool.Run([&](size_t id) {
        float normalized[128];
        for (size_t rh = id; rh < tokens * heads; rh += pool.Size()) {
            NormRow(input.data() + rh * d, normalized, d, gamma.data(), nullptr, 1e-6f, true);
            size_t row = rh / heads;
            FloatRotary(normalized, result.data() + rh * d, cosine.data() + row * 64, sine.data() + row * 64, d);
        }
    });
    return result;
}

bool ProjectHeads(WorkerPool& pool, Tcm* tcm, const QuantizedRows& x,
    const std::array<LinearWeight, 7>& weights, const FloatArray& qnorm, const FloatArray& knorm,
    const FloatArray& cosine, const FloatArray& sine, HalfArray* q, HalfArray* k, HalfArray* v) {
    constexpr size_t width = 2048, cap = 128;
    size_t rows = x.packed.rows, mp = (rows + 15) / 16 * 16;
    if (!tcm || pool.Size() != 8 || x.packed.panel_rows != 16 || x.packed.depth != width ||
        tcm->Capacity() < mp * cap * sizeof(int32_t) + (mp + 32) * width) return false;
    // Each worker keeps a 128-channel head in TCM through dequantization and rotary embedding.
    q->resize(rows * width);
    k->resize(rows * 1024);
    v->resize(rows * 1024);
    HalfArray* dsts[]{q, k, v};
    pool.Run([&](size_t id) {
        auto* acc = reinterpret_cast<int32_t*>(tcm->Data(pool.TcmBlock(id)));
        auto* ap = reinterpret_cast<int8_t*>(acc + mp * cap);
        auto* bp = ap + mp * width;
        CopyBytes(ap, x.packed.data.data(), mp * width);
        for (size_t i = 0; i < 3; ++i) {
            const auto& w = weights[i];
            size_t shard = w.Rows() / 8;
            constexpr size_t nc = cap;
            for (size_t n = id * shard; n < (id + 1) * shard; n += nc) {
                for (size_t j = 0; j < nc; j += 32) {
                    size_t c = (j + id * 32) % nc;
                    StageWeight(bp, w.i8.data.data() + (n + c) * width, 32 * width);
                    for (size_t m = 0; m < mp; m += 16)
                        TileI8Accumulate(ap + m * width, bp, width / 16, acc + m * nc + c, nc, false);
                }
                auto* cols = reinterpret_cast<float*>(bp);
                auto* row = cols + nc;
                auto* norm = row + nc;
                auto* gamma = norm + 128;
                CopyBytes(cols, w.scales.data() + n, nc * sizeof(float));
                if (i < 2) CopyBytes(gamma, i == 0 ? qnorm.data() : knorm.data(), 128 * sizeof(float));
                for (size_t m = 0; m < rows; ++m) {
                    FinishInteger(acc + m * nc, cols, x.scales[m], nullptr, nullptr, nullptr, row, nc, true);
                    Half* dest = dsts[i]->data() + m * w.Rows() + n;
                    if (i == 2) EncodeHalf(row, dest, nc);
                    else {
                        NormRow(row, norm, 128, gamma, nullptr, 1e-6f, true);
                        FloatRotary(norm, dest, cosine.data() + m * 64, sine.data() + m * 64, 128);
                    }
                }
            }
        }
    });
    return true;
}

}  // namespace

LanguageModel::LanguageModel(const std::string &root) {
    layers_.reserve(16);
    for (size_t index = 0; index < 16; ++index) {
        char filename[32];
        std::snprintf(filename, sizeof(filename), "/layer%02zu.bin", index);
        BinaryReader reader(root + filename);
        Layer layer;
        const size_t rows[] = {2048, 1024, 1024, 2048, 6144, 6144, 2048};
        const size_t depths[] = {2048, 2048, 2048, 2048, 2048, 2048, 6144};
        for (size_t i = 0; i < 7; ++i) layer.weights[i] = LinearWeight::ReadI8(&reader, rows[i], depths[i]);
        for (size_t i = 0; i < 4; ++i) layer.smooth[i] = reader.Read<float>(i == 3 ? 6144 : 2048);
        layer.input_norm = reader.Read<float>(2048);
        layer.q_norm = reader.Read<float>(128);
        layer.k_norm = reader.Read<float>(128);
        layer.ffn_norm = reader.Read<float>(2048);
        reader.End();
        layers_.push_back(std::move(layer));
    }
}

HalfArray LanguageModel::Run(WorkerPool &pool, Tcm *tcm, const HalfArray &embeddings, const HalfArray &deepstack,
    const std::vector<uint8_t> &visual, const std::vector<int32_t> &positions, size_t layer_count,
    std::vector<HalfArray> *trace) const {
    size_t tokens = visual.size();
    size_t visual_count = std::count_if(visual.begin(), visual.end(), [](uint8_t x) { return x != 0; });
    if (!tokens || tokens > 512 || !layer_count || layer_count > layers_.size() || embeddings.size() != tokens * 2048 ||
        deepstack.size() != 3 * visual_count * 2048 || positions.size() != 3 * tokens)
        throw std::invalid_argument("Language input contract");
    FloatArray cosine(tokens * 64), sine(tokens * 64);
    for (size_t row = 0; row < tokens; ++row) {
        for (size_t j = 0; j < 64; ++j) {
            float theta = positions[(j < 60 ? j % 3 : 0) * tokens + row] * std::pow(5000000.0f, -float(2 * j) / 128);
            cosine[row * 64 + j] = std::cos(theta);
            sine[row * 64 + j] = std::sin(theta);
        }
    }
    std::vector<size_t> visual_index(tokens);
    size_t image_row = 0;
    for (size_t i = 0; i < tokens; ++i)
        if (visual[i]) visual_index[i] = image_row++;
    HalfArray hidden = embeddings;
    ModelOps ops(pool, tcm);
    for (size_t index = 0; index < layer_count; ++index) {
        const auto &layer = layers_[index];
        FloatArray residual = ops.Decode(hidden);
        auto quantized = ops.Quantize(residual, 2048, &layer.smooth[0], &layer.input_norm);
        HalfArray query, key, value;
        if (!ProjectHeads(pool, tcm, quantized, layer.weights, layer.q_norm, layer.k_norm,
                cosine, sine, &query, &key, &value)) {
            query = NormalizeRotate(pool, ops.LinearFloat(quantized, layer.weights[0]), 16, layer.q_norm, cosine, sine);
            key = NormalizeRotate(pool, ops.LinearFloat(quantized, layer.weights[1]), 8, layer.k_norm, cosine, sine);
            value = ops.Encode(ops.LinearFloat(quantized, layer.weights[2]));
        }
        AttentionOptions attention;
        attention.query_heads = 16;
        attention.kv_heads = 8;
        attention.head_width = 128;
        attention.causal = true;
        attention.preserve_probabilities = true;
        auto context = Attention(pool, tcm, query, key, value, tokens, tokens, attention);
        auto projected = ops.LinearFloat(ops.Quantize(context, 2048, &layer.smooth[1]), layer.weights[3]);
        pool.Run([&](size_t id) {
            for (size_t r = id; r < tokens; r += pool.Size())
                AddFloat(projected.data() + r * 2048, residual.data() + r * 2048, residual.data() + r * 2048, 2048);
        });
        quantized = ops.Quantize(residual, 2048, &layer.smooth[2], &layer.ffn_norm);
        auto gated = ops.GatedQuantized(quantized, layer.weights[4], layer.weights[5], layer.smooth[3]);
        auto down = ops.LinearFloat(gated, layer.weights[6]);
        pool.Run([&](size_t id) {
            FloatArray row(2048), ds(2048);
            for (size_t r = id; r < tokens; r += pool.Size()) {
                AddFloat(down.data() + r * 2048, residual.data() + r * 2048, row.data(), 2048);
                Half *out = hidden.data() + r * 2048;
                EncodeHalf(row.data(), out, 2048);
                if (index < 3 && visual[r]) {
                    DecodeHalf(out, row.data(), 2048);
                    DecodeHalf(deepstack.data() + (index * visual_count + visual_index[r]) * 2048, ds.data(), 2048);
                    AddFloat(row.data(), ds.data(), row.data(), 2048);
                    EncodeHalf(row.data(), out, 2048);
                }
            }
        });
        if (trace) trace->push_back(hidden);
    }
    return hidden;
}

}  // namespace groot_k3
