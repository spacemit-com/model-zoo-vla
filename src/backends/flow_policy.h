/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file flow_policy.h
 * @brief Bridge flat state and action chunks to MTMD with FP32 noise support.
 */
#ifndef FLOW_POLICY_H
#define FLOW_POLICY_H

#include <mtmd-vla.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vla_service.h"

namespace vla {
class FlowPolicy final : public FloatNoisePolicy {
public:
    // Empty selectors defer camera names and action width to the GGUF pair.
    explicit FlowPolicy(const ModelConfig& config, std::vector<std::string> cameras = {}, size_t width = 0)
        : cameras_(std::move(cameras)), width_(width) {
        if (config.assets.empty() || config.auxiliary.empty())
            throw std::invalid_argument(config.backend + " requires model.gguf and mmproj.gguf");
        if (mtmd_vla_version() != MTMD_VLA_API_VERSION)
            throw std::runtime_error("Incompatible libmtmd VLA interface");
        char error[512]{};
        model_.reset(mtmd_vla_load(config.assets.c_str(), config.auxiliary.c_str(),
                                    config.noise_seed, error, sizeof(error)));
        if (!model_) throw std::runtime_error(error);
        if (std::string(mtmd_vla_policy(model_.get())) != config.backend)
            throw std::invalid_argument("Expected a " + config.backend + " model pair");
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
        auto append = [&](const std::string& name, const RgbImage& rgb) {
            images.push_back({name.c_str(), rgb.data, rgb.bytes, static_cast<uint32_t>(rgb.width),
                                static_cast<uint32_t>(rgb.height)});
        };
        if (cameras_.empty()) {
            for (const auto& item : obs.cameras) append(item.first, item.second);
        } else {
            for (const auto& name : cameras_) append(name, obs.cameras.at(name));
        }
        const auto& values = obs.state.at("state");
        mtmd_vla_field state{"state", values.data(), values.size()};
        mtmd_vla_observation input{obs.instruction.c_str(), images.data(), images.size(), &state, 1, half, full, count};
        mtmd_vla_result result{};
        char error[512]{};
        if (mtmd_vla_predict(model_.get(), &input, &result, error, sizeof(error)))
            throw std::runtime_error(error);
        if (result.steps != 50 || result.n_fields != 1) throw std::runtime_error("Invalid flow action shape");
        const auto& field = result.fields[0];
        if (std::string(field.name) != "action" || !field.count || field.count % result.steps ||
            field.count > 32 * result.steps || (width_ && field.count != result.steps * width_))
            throw std::runtime_error("Unexpected action channels");
        ActionChunk chunk;
        chunk.steps = result.steps;
        chunk.fields["action"].assign(field.data, field.data + field.count);
        return chunk;
    }

    const std::vector<std::string> cameras_;
    const size_t width_;
    std::unique_ptr<mtmd_vla, decltype(&mtmd_vla_free)> model_{nullptr, mtmd_vla_free};
};
}  // namespace vla
#endif  // FLOW_POLICY_H
