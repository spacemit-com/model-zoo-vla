/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file full_model.h
 * @brief Complete source-only GR00T forward with one shared execution context.
 */
#ifndef FULL_MODEL_H
#define FULL_MODEL_H

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "action_model.h"
#include "llm.h"
#include "vision.h"

namespace groot_k3 {
using spacemit_packed::Half;

class Embeddings {
public:
    explicit Embeddings(const std::string& path);
    ~Embeddings();
    Embeddings(const Embeddings&) = delete;
    Embeddings& operator=(const Embeddings&) = delete;
    HalfArray Lookup(const int32_t* ids, size_t count) const;

private:
    void* mapping_ = nullptr;
    size_t bytes_ = 0, offset_ = 0, vocabulary_ = 0;
};

struct ForwardResult {
    HalfArray actions;
    std::vector<HalfArray> trace;
    std::array<double, 12> milliseconds{};
};

class FullModel {
public:
    FullModel(const std::string& assets, const std::string& auxiliary, size_t threads, bool tcm);
    void PrepareHeadCamera(const uint8_t* rgb, const Half* lut, Half* patches);
    ForwardResult Run(const HalfArray& pixels, const std::vector<int32_t>& ids, const std::vector<uint8_t>& visual,
        const std::vector<int32_t>& positions, const HalfArray& state, const HalfArray& noise, bool capture);

private:
    WorkerPool pool_;
    std::unique_ptr<Tcm> tcm_;
    Embeddings embeddings_;
    VisionModel vision_;
    LanguageModel language_;
    ActionModel action_;
    HalfArray position_;
    FloatArray vlln_gamma_, vlln_beta_;
    std::array<HalfArray, 4> time_, mod_, outmod_;
};

} // namespace groot_k3

#endif // FULL_MODEL_H
