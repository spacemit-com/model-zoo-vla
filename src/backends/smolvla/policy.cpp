/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy.cpp
 * @brief Map SmolVLA observations and actions to the MTMD policy API.
 */
#include "policy.h"

#include <mtmd-vla.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace vla {
namespace {
class SmolVLAPolicy final : public FloatNoisePolicy {
public:
    explicit SmolVLAPolicy(const ModelConfig& config) {
        if (config.assets.empty() || config.auxiliary.empty())
            throw std::invalid_argument("smolvla requires model.gguf and mmproj.gguf");
        if (mtmd_vla_version() != MTMD_VLA_API_VERSION)
            throw std::runtime_error("Incompatible libmtmd VLA interface");
        char error[512]{};
        model_.reset(mtmd_vla_load(config.assets.c_str(), config.auxiliary.c_str(),
                                    config.noise_seed, error, sizeof(error)));
        if (!model_) throw std::runtime_error(error);
        if (std::string(mtmd_vla_policy(model_.get())) != "smolvla")
            throw std::invalid_argument("Expected a smolvla model pair");
    }

    ActionChunk Predict(const Observation& obs, const std::vector<uint16_t>& noise) override {
        return Run(obs, noise.empty() ? nullptr : noise.data(), nullptr, noise.size());
    }

    ActionChunk PredictWithFloatNoise(const Observation& obs, const std::vector<float>& noise) override {
        return Run(obs, nullptr, noise.empty() ? nullptr : noise.data(), noise.size());
    }

private:
    ActionChunk Run(const Observation& obs, const uint16_t* half, const float* full, size_t count) {
        std::vector<mtmd_vla_image> images;
        images.reserve(obs.cameras.size());
        for (const auto& [name, rgb] : obs.cameras) {
            images.push_back({name.c_str(), rgb.data, rgb.bytes, static_cast<uint32_t>(rgb.width),
                                static_cast<uint32_t>(rgb.height)});
        }
        const auto& values = obs.state.at("state");
        mtmd_vla_field state{"state", values.data(), values.size()};
        mtmd_vla_observation input{obs.instruction.c_str(), images.data(), images.size(), &state, 1, half, full, count};
        mtmd_vla_result result{};
        char error[512]{};
        if (mtmd_vla_predict(model_.get(), &input, &result, error, sizeof(error)))
            throw std::runtime_error(error);
        if (result.steps != 50 || result.n_fields != 1) throw std::runtime_error("Invalid SmolVLA action shape");
        const auto& field = result.fields[0];
        if (std::string(field.name) != "action" || !field.count || field.count % result.steps ||
            field.count > 32 * result.steps)
            throw std::runtime_error("Unexpected action channels");
        ActionChunk chunk;
        chunk.steps = result.steps;
        chunk.fields["action"].assign(field.data, field.data + field.count);
        return chunk;
    }

    std::unique_ptr<mtmd_vla, decltype(&mtmd_vla_free)> model_{nullptr, mtmd_vla_free};
};
}  // namespace

std::unique_ptr<Policy> LoadSmolVLA(const ModelConfig& config) {
    return std::make_unique<SmolVLAPolicy>(config);
}
}  // namespace vla
