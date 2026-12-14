/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file llm.h
 * @brief Independent sixteen-layer Qwen language forward for GR00T N1.7.
 */
#ifndef LLM_H
#define LLM_H

#include <array>
#include <string>
#include <vector>

#include <ggml-spacemit/packed/model_ops.h>

namespace groot_k3 {
using spacemit_packed::FloatArray;
using spacemit_packed::HalfArray;
using spacemit_packed::LinearWeight;
using spacemit_packed::Tcm;
using spacemit_packed::WorkerPool;

class LanguageModel {
public:
    explicit LanguageModel(const std::string& root);
    HalfArray Run(WorkerPool& pool, Tcm* tcm, const HalfArray& embeddings, const HalfArray& deepstack,
        const std::vector<uint8_t>& visual, const std::vector<int32_t>& positions, size_t layer_count = 16,
        std::vector<HalfArray>* trace = nullptr) const;

private:
    struct Layer {
        std::array<LinearWeight, 7> weights;
        std::array<FloatArray, 4> smooth;
        FloatArray input_norm, q_norm, k_norm, ffn_norm;
    };
    std::vector<Layer> layers_;
};

}  // namespace groot_k3

#endif  // LLM_H
