/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file vla_service.h
 * @brief Synchronous policy API. Robot-specific scheduling belongs to the caller.
 */
#ifndef VLA_SERVICE_H
#define VLA_SERVICE_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vla {
struct RgbImage {
    const uint8_t* data = nullptr;  // Tightly packed RGB8; valid for the entire Predict call.
    size_t bytes = 0;
    int width = 0, height = 0;
};

struct Observation {
    std::map<std::string, RgbImage> cameras;
    std::map<std::string, std::vector<float>> state;
    std::string instruction;
};

struct ActionChunk {
    size_t steps = 0;
    // Each field is row-major [steps, channels]; fields follow the model contract.
    std::map<std::string, std::vector<float>> fields;
};

struct ModelConfig {
    std::string backend;  // "gr00t_n17", "pi0_libero", "molmoact2_libero" or "smolvla"; accepts the GR00T alias.
    std::string library;  // Reserved for compatibility. Native backends link their dependencies.
    std::string assets, auxiliary;
    uint32_t noise_seed = 20261110;
};

class Policy {
public:
    virtual ~Policy() = default;
    // One caller per instance. Throws on a malformed observation or inference failure.
    virtual ActionChunk Predict(const Observation& observation,
                                const std::vector<uint16_t>& fixed_noise = {}) = 0;
};

// Optional replay interface for models whose original noise is FP32.
class FloatNoisePolicy : public Policy {
public:
    virtual ActionChunk PredictWithFloatNoise(const Observation&, const std::vector<float>& noise) = 0;
};

std::unique_ptr<Policy> LoadPolicy(const ModelConfig& config);
}  // namespace vla
#endif  // VLA_SERVICE_H
