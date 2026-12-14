/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file action_model.h
 * @brief Independent visual-language context, diffusion and auxiliary heads.
 */
#ifndef ACTION_MODEL_H
#define ACTION_MODEL_H

#include <array>
#include <string>
#include <utility>
#include <vector>

#include <ggml-spacemit/packed/model_ops.h>

namespace groot_k3 {
using spacemit_packed::FloatArray;
using spacemit_packed::HalfArray;
using spacemit_packed::LinearWeight;
using spacemit_packed::PackedAttentionKV;
using spacemit_packed::Tcm;
using spacemit_packed::WorkerPool;

class ActionModel {
public:
    ActionModel(const std::string& assets, const std::string& auxiliary);
    // The caller owns these four immutable time arrays for the lifetime of the full model.
    void PrepareTimeSuffix(WorkerPool& pool, Tcm* tcm, const std::array<HalfArray, 4>& times);
    HalfArray VisualLanguage(WorkerPool& pool, Tcm* tcm, const HalfArray& input) const;
    std::pair<HalfArray, HalfArray> CrossKeyValue(WorkerPool& pool, Tcm* tcm, const HalfArray& input) const;
    HalfArray Denoise(WorkerPool& pool, Tcm* tcm, const HalfArray& input, const HalfArray& key, const HalfArray& value,
        const HalfArray& modulation, const HalfArray& output_modulation, const std::vector<uint8_t>& visual,
        std::vector<HalfArray>* trace = nullptr, std::array<PackedAttentionKV, 16>* packed_kv = nullptr) const;
    HalfArray Auxiliary(WorkerPool& pool, Tcm* tcm, const std::string& name, const HalfArray& input,
        const HalfArray* time = nullptr) const;

private:
    HalfArray TimeProjection(WorkerPool& pool, Tcm& tcm, const HalfArray& action, size_t step) const;
    std::array<const HalfArray*, 4> time_ids_{};
    std::array<FloatArray, 4> time_suffix_;
    std::array<HalfArray, 4> time_prefix_;
    using Block = std::array<LinearWeight, 6>;
    std::vector<Block> vl_, dit_;
    std::vector<std::array<FloatArray, 4>> vl_norms_;
    std::vector<std::array<LinearWeight, 2>> cross_;
    LinearWeight tail_;
    std::array<LinearWeight, 2> state_, decoder_;
    std::array<LinearWeight, 3> encoder_;
};

}  // namespace groot_k3

#endif  // ACTION_MODEL_H
