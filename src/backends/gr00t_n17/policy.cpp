/**
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    *
    * @file policy.cpp
    * @brief Map G1 observations and motion tokens to the MTMD policy API.
    */
#include "policy.h"

#include <mtmd-vla.h>

#include <stdexcept>
#include <utility>

namespace vla {
namespace {
class GrootPolicy final : public Policy {
public:
    explicit GrootPolicy(const ModelConfig& config) {
        if (config.assets.empty() || config.auxiliary.empty())
            throw std::invalid_argument("gr00t_n17 requires model.gguf and mmproj.gguf");
        if (mtmd_vla_version() != MTMD_VLA_API_VERSION)
            throw std::runtime_error("Incompatible libmtmd VLA interface");
        char error[512]{};
        model_.reset(mtmd_vla_load(config.assets.c_str(), config.auxiliary.c_str(),
                                    config.noise_seed, error, sizeof(error)));
        if (!model_) throw std::runtime_error(error);
        if (std::string(mtmd_vla_policy(model_.get())) != "gr00t_n17")
            throw std::invalid_argument("Expected a gr00t_n17 model pair");
    }

    ActionChunk Predict(const Observation& obs, const std::vector<uint16_t>& noise) override {
        if (obs.cameras.size() != 1) throw std::invalid_argument("Expected one ego_view camera");
        const auto& rgb = obs.cameras.at("ego_view");
        mtmd_vla_image image{"ego_view", rgb.data, rgb.bytes, static_cast<uint32_t>(rgb.width),
                                static_cast<uint32_t>(rgb.height)};
        std::vector<mtmd_vla_field> state;
        for (const auto& item : obs.state)
            state.push_back({item.first.c_str(), item.second.data(), item.second.size()});
        mtmd_vla_observation input{obs.instruction.c_str(), &image, 1, state.data(), state.size(),
                                    noise.empty() ? nullptr : noise.data(), nullptr, noise.size()};
        mtmd_vla_result result{};
        char error[512]{};
        if (mtmd_vla_predict(model_.get(), &input, &result, error, sizeof(error)))
            throw std::runtime_error(error);
        if (result.steps != 64 || result.n_fields != 3) throw std::runtime_error("Invalid gr00t_n17 action shape");
        ActionChunk chunk;
        chunk.steps = result.steps;
        for (size_t i = 0; i < result.n_fields; ++i) {
            const auto& field = result.fields[i];
            const std::string name(field.name);
            const size_t width = name == "motion_token" ? 64 :
                (name == "left_hand_joints" || name == "right_hand_joints") ? 7 : 0;
            if (!width || field.count != 64 * width || chunk.fields.count(name))
                throw std::runtime_error("Invalid motion field: " + name);
            chunk.fields[name].assign(field.data, field.data + field.count);
        }
        return chunk;
    }

private:
    std::unique_ptr<mtmd_vla, decltype(&mtmd_vla_free)> model_{nullptr, mtmd_vla_free};
};
}  // namespace

std::unique_ptr<Policy> LoadGrootN17(const ModelConfig& config) {
    return std::make_unique<GrootPolicy>(config);
}
}  // namespace vla
