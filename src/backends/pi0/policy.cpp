/**
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    *
    * @file policy.cpp
    * @brief Map LIBERO observations and controls to the MTMD policy API.
    */
#include "pi0_policy.h"

#include <mtmd-vla.h>

#include <stdexcept>
#include <utility>

namespace vla {
namespace {
class Pi0Policy final : public FloatNoisePolicy {
public:
    explicit Pi0Policy(const ModelConfig& config) {
        if (config.assets.empty() || config.auxiliary.empty())
            throw std::invalid_argument("pi0_libero requires model.gguf and mmproj.gguf");
        if (mtmd_vla_version() != MTMD_VLA_API_VERSION)
            throw std::runtime_error("Incompatible libmtmd VLA interface");
        char error[512]{};
        model_.reset(mtmd_vla_load(config.assets.c_str(), config.auxiliary.c_str(),
                                    config.noise_seed, error, sizeof(error)));
        if (!model_) throw std::runtime_error(error);
        if (std::string(mtmd_vla_policy(model_.get())) != "pi0_libero")
            throw std::invalid_argument("Expected a pi0_libero model pair");
    }

    ActionChunk Predict(const Observation& obs, const std::vector<uint16_t>& noise) override {
        return Run(obs, noise.empty() ? nullptr : noise.data(), nullptr, noise.size());
    }

    ActionChunk PredictWithFloatNoise(const Observation& obs, const std::vector<float>& noise) override {
        return Run(obs, nullptr, noise.empty() ? nullptr : noise.data(), noise.size());
    }

private:
    ActionChunk Run(const Observation& obs, const uint16_t* half, const float* full, size_t count) {
        auto camera = [&](const char* name) {
            const auto& rgb = obs.cameras.at(name);
            return mtmd_vla_image{name, rgb.data, rgb.bytes, static_cast<uint32_t>(rgb.width),
                                    static_cast<uint32_t>(rgb.height)};
        };
        const mtmd_vla_image images[] = {camera("agent"), camera("wrist")};
        const auto& values = obs.state.at("state");
        mtmd_vla_field state{"state", values.data(), values.size()};
        mtmd_vla_observation input{obs.instruction.c_str(), images, 2, &state, 1, half, full, count};
        mtmd_vla_result result{};
        char error[512]{};
        if (mtmd_vla_predict(model_.get(), &input, &result, error, sizeof(error)))
            throw std::runtime_error(error);
        if (result.steps != 50 || result.n_fields != 1) throw std::runtime_error("Invalid pi0_libero action shape");
        ActionChunk chunk;
        chunk.steps = result.steps;
        const auto& field = result.fields[0];
        if (std::string(field.name) != "action" || field.count != 50 * 7)
            throw std::runtime_error("Expected 50 x 7 LIBERO controls");
        chunk.fields["action"].assign(field.data, field.data + field.count);
        return chunk;
    }

    std::unique_ptr<mtmd_vla, decltype(&mtmd_vla_free)> model_{nullptr, mtmd_vla_free};
};
}  // namespace

std::unique_ptr<Policy> LoadPi0Libero(const ModelConfig& config) {
    return std::make_unique<Pi0Policy>(config);
}
}  // namespace vla
