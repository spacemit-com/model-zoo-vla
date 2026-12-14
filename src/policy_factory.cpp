/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy_factory.cpp
 * @brief Select the native policy implementation.
 */
#include "vla_service.h"
#include <stdexcept>
#include "backends/gr00t_n17/policy.h"
#include "backends/pi0/pi0_policy.h"

namespace vla {
std::unique_ptr<Policy> LoadPolicy(const ModelConfig& config) {
    if (config.backend == "pi0_libero") {
#if defined(VLA_HAS_K3)
        return LoadPi0Libero(config);
#else
        throw std::runtime_error("pi0 inference requires a K3 build of libvla");
#endif
    }
    if (config.backend != "gr00t_n17" && config.backend != "llama_groot_n17_locomanilab")
        throw std::invalid_argument("Unsupported VLA backend: " + config.backend);
#if defined(VLA_HAS_K3)
    return LoadGrootN17(config);
#else
    throw std::runtime_error("GR00T inference requires a K3 build of libvla");
#endif
}
}  // namespace vla
