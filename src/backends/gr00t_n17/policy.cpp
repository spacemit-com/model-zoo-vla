/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file policy.cpp
 * @brief Resident LocoManiLab policy using the public llama vocabulary and packed K3 operators.
 */
#include "vla_service.h"

#include <llama.h>
#include <ggml-spacemit.h>
#include "full_model.h"
#include "policy.h"

#include <algorithm>
#include <array>

#include <random>
#include <stdexcept>
#include <utility>

#include "processor.h"

namespace vla {
namespace {
using Vocabulary = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

Vocabulary LoadVocabulary(const std::string& assets) {
    if (!ggml_spacemit_has_packed_ime2()) throw std::runtime_error("GR00T requires K3 IME2");
    auto params = llama_model_default_params();
    params.vocab_only = true;
    Vocabulary vocab(llama_model_load_from_file((assets + "/llm_libero_fused.gguf").c_str(), params),
                    llama_model_free);
    if (!vocab) throw std::runtime_error("Could not load GR00T vocabulary");
    return vocab;
}

class Groot final : public Policy {
public:
    explicit Groot(const ModelConfig& cfg)
        : contract_(cfg.assets + "/action_contract.json"), vocab_(LoadVocabulary(cfg.assets)),
        model_(cfg.assets, cfg.auxiliary, 8, true), generator_(cfg.noise_seed), pixels_(256 * 1536) {
        auto id = Tokens("<|image_pad|>");
        if (id.size() != 1) throw std::runtime_error("Invalid image pad vocabulary");
        image_pad_ = id.front();
        for (size_t i = 0; i < lut_.size(); ++i)
            lut_[i] = groot::RoundBfloatToHalf((float(i) / 255.f - .5f) / .5f);
    }

    ActionChunk Predict(const Observation& obs, const std::vector<uint16_t>& fixed_noise) override {
        if (obs.cameras.size() != 1) throw std::invalid_argument("Expected one ego_view RGB8 image");
        const auto& rgb = obs.cameras.at("ego_view");
        if (!rgb.data || rgb.width != 320 || rgb.height != 240 || rgb.bytes != 320 * 240 * 3)
            throw std::invalid_argument("Expected 320x240 contiguous ego_view RGB8");
        if (cached_instruction_ != obs.instruction || language_.ids.empty()) {
            auto next = groot::PackLanguage(Tokens(groot::Prompt(obs.instruction)), image_pad_);
            language_ = std::move(next);
            cached_instruction_ = obs.instruction;
        }
        const auto state = groot::PackState(obs, contract_);
        const size_t n = groot::kSteps * groot::kWidth;
        std::vector<uint16_t> generated;
        const auto* noise = &fixed_noise;
        if (fixed_noise.empty()) {
            generated.resize(n);
            for (auto& x : generated) x = groot::RoundBfloatToHalf(normal_(generator_));
            noise = &generated;
        } else if (fixed_noise.size() != n || std::any_of(fixed_noise.begin(), fixed_noise.end(),
                    [](uint16_t x) { return (x & 0x7c00) == 0x7c00; })) {
            throw std::invalid_argument("Expected finite FP16 noise [64,132]");
        }
        model_.PrepareHeadCamera(rgb.data, lut_.data(), pixels_.data());
        const auto result = model_.Run(pixels_, language_.ids, language_.mask, language_.positions,
                                    state, *noise, false);
        return groot::Decode({result.actions.begin(), result.actions.end()}, contract_);
    }

private:
    std::vector<int32_t> Tokens(const std::string& text) const {
        std::vector<int32_t> ids(text.size() + 16);
        const int count = llama_tokenize(llama_model_get_vocab(vocab_.get()), text.data(),
                                        static_cast<int32_t>(text.size()), ids.data(),
                                        static_cast<int32_t>(ids.size()), false, true);
        if (count < 1 || size_t(count) > ids.size()) throw std::runtime_error("Tokenization failed");
        ids.resize(count);
        return ids;
    }
    groot::Contract contract_;
    Vocabulary vocab_;
    groot_k3::FullModel model_;
    std::mt19937 generator_;
    std::normal_distribution<float> normal_;
    std::array<uint16_t, 256> lut_{};
    groot_k3::HalfArray pixels_;
    int32_t image_pad_;
    std::string cached_instruction_;
    groot::Language language_;
};
}  // namespace

std::unique_ptr<Policy> LoadGrootN17(const ModelConfig& config) {
    return std::make_unique<Groot>(config);
}
}  // namespace vla
