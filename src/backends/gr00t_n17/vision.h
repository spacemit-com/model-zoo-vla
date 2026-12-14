/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file vision.h
 * @brief Independent image transformer and four image-token merger heads.
 */
#ifndef VISION_H
#define VISION_H

#include <array>
#include <string>
#include <utility>
#include <vector>

#include <ggml-spacemit/packed/model_ops.h>

namespace groot_k3 {
using spacemit_packed::FloatArray;
using spacemit_packed::HalfArray;
using spacemit_packed::LinearWeight;
using spacemit_packed::PackedI8;
using spacemit_packed::Tcm;
using spacemit_packed::WorkerPool;

class VisionModel {
public:
    explicit VisionModel(const std::string& path);
    std::pair<HalfArray, HalfArray> Run(
        WorkerPool& pool, Tcm* tcm, const HalfArray& pixels, std::vector<HalfArray>* trace = nullptr) const;

private:
    struct Block {
        std::array<LinearWeight, 3> projections;
        std::array<PackedI8, 4> down_tiles;
        FloatArray down_scales;
        HalfArray down_bias;
        float execution_scale;
        std::array<FloatArray, 4> norms;
    };
    struct Tail {
        std::array<LinearWeight, 2> weights;
        std::array<std::vector<int32_t>, 2> sums;
        FloatArray gamma, beta;
    };
    HalfArray FeedForward(WorkerPool& pool, Tcm& tcm, const HalfArray& input, const Block& block) const;
    HalfArray ChannelFFN(WorkerPool& pool, Tcm& tcm, const HalfArray& input, const Block& block) const;
    LinearWeight head_;
    HalfArray position_;
    FloatArray cosine_, sine_;
    std::vector<Block> blocks_;
    std::array<Tail, 4> tails_;
};

}  // namespace groot_k3

#endif  // VISION_H
