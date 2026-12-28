/**
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    *
    * @file policy.cpp
    * @brief Map GR00T observations and action chunks for G1, GR1 and LIBERO.
    */
#include "policy.h"

#include <mtmd-vla.h>

#include <stdexcept>
#include <utility>

namespace vla {
namespace {
class GrootPolicy final : public Policy {
public:
    explicit GrootPolicy(const ModelConfig& config)
        : libero_(config.backend == "gr00t_n17_libero"), gr1_(config.backend == "gr00t_n15_robocasa_gr1") {
        const std::string expected = config.backend == "llama_groot_n17_locomanilab" ? "gr00t_n17" : config.backend;
        if (config.assets.empty() || config.auxiliary.empty())
            throw std::invalid_argument(expected + " requires model.gguf and mmproj.gguf");
        if (mtmd_vla_version() != MTMD_VLA_API_VERSION)
            throw std::runtime_error("Incompatible libmtmd VLA interface");
        char error[512]{};
        model_.reset(mtmd_vla_load(config.assets.c_str(), config.auxiliary.c_str(),
                                    config.noise_seed, error, sizeof(error)));
        if (!model_) throw std::runtime_error(error);
        if (std::string(mtmd_vla_policy(model_.get())) != expected)
            throw std::invalid_argument("Expected a " + expected + " model pair");
    }

    ActionChunk Predict(const Observation& obs, const std::vector<uint16_t>& noise) override {
        auto camera = [&](const char* name) {
            const auto& rgb = obs.cameras.at(name);
            return mtmd_vla_image{name, rgb.data, rgb.bytes, static_cast<uint32_t>(rgb.width),
                                    static_cast<uint32_t>(rgb.height)};
        };
        mtmd_vla_image images[2] = {camera(libero_ ? "agent" : "ego_view"), {}};
        if (libero_) images[1] = camera("wrist");
        else if (obs.cameras.size() != 1) throw std::invalid_argument("Expected one ego_view camera");
        std::vector<mtmd_vla_field> state;
        for (const auto& item : obs.state)
            state.push_back({item.first.c_str(), item.second.data(), item.second.size()});
        mtmd_vla_observation input{obs.instruction.c_str(), images, libero_ ? 2u : 1u, state.data(), state.size(),
                                    noise.empty() ? nullptr : noise.data(), nullptr, noise.size()};
        mtmd_vla_result result{};
        char error[512]{};
        if (mtmd_vla_predict(model_.get(), &input, &result, error, sizeof(error)))
            throw std::runtime_error(error);
        if (result.steps != (gr1_ || libero_ ? 16u : 64u) || result.n_fields != (libero_ ? 1u : gr1_ ? 5u : 3u))
            throw std::runtime_error("Invalid GR00T action shape");
        ActionChunk chunk;
        chunk.steps = result.steps;
        for (size_t i = 0; i < result.n_fields; ++i) {
            const auto& field = result.fields[i];
            const std::string name(field.name);
            const size_t width = FieldWidth(name);
            if (!width || field.count != result.steps * width || chunk.fields.count(name))
                throw std::runtime_error("Invalid motion field: " + name);
            chunk.fields[name].assign(field.data, field.data + field.count);
        }
        return chunk;
    }

private:
    size_t FieldWidth(const std::string& name) const {
        if (libero_) return name == "action" ? 7 : 0;
        if (gr1_) {
            if (name == "waist") return 3;
            if (name == "left_arm" || name == "right_arm") return 7;
            if (name == "left_hand" || name == "right_hand") return 6;
        } else {
            if (name == "motion_token") return 64;
            if (name == "left_hand_joints" || name == "right_hand_joints") return 7;
        }
        return 0;
    }

    bool libero_;
    bool gr1_;
    std::unique_ptr<mtmd_vla, decltype(&mtmd_vla_free)> model_{nullptr, mtmd_vla_free};
};
}  // namespace

std::unique_ptr<Policy> LoadGroot(const ModelConfig& config) {
    return std::make_unique<GrootPolicy>(config);
}
}  // namespace vla
