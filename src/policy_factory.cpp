/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy_factory.cpp
 * @brief Select the native policy implementation.
 */
#include "vla_service.h"
#include <stdexcept>
#include "backends/gr00t/policy.h"
#include "backends/molmoact2/policy.h"
#include "backends/pi0/policy.h"
#include "backends/smolvla/policy.h"

namespace vla {
std::unique_ptr<Policy> LoadPolicy(const ModelConfig& config) {
    if (config.backend == "pi0_libero" || config.backend == "molmoact2_libero" || config.backend == "smolvla") {
#if defined(VLA_HAS_K3)
        if (config.backend == "molmoact2_libero") return LoadMolmoAct2Libero(config);
        return config.backend == "smolvla" ? LoadSmolVLA(config) : LoadPi0Libero(config);
#else
        throw std::runtime_error(config.backend + " unavailable: libvla built without K3 inference backends");
#endif
    }
    if (config.backend != "gr00t_n15_robocasa_gr1" && config.backend != "gr00t_n17_libero" &&
        config.backend != "gr00t_n17" && config.backend != "llama_groot_n17_locomanilab")
        throw std::invalid_argument("Unsupported VLA backend: " + config.backend);
#if defined(VLA_HAS_K3)
    return LoadGroot(config);
#else
    throw std::runtime_error("GR00T unavailable: libvla built without K3 inference backends");
#endif
}
}  // namespace vla
