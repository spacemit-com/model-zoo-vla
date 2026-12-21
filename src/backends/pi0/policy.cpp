/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy.cpp
 * @brief Map LIBERO observations and controls to the MTMD policy API.
 */
#include "pi0_policy.h"

#include "../flow_policy.h"

namespace vla {
std::unique_ptr<Policy> LoadPi0Libero(const ModelConfig& config) {
    return std::make_unique<FlowPolicy>(config, std::vector<std::string>{"agent", "wrist"}, 7);
}
}  // namespace vla
