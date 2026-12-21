/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy.cpp
 * @brief Use the camera and control layout in the SmolVLA GGUF pair.
 */
#include "smolvla_policy.h"

#include "../flow_policy.h"

namespace vla {
std::unique_ptr<Policy> LoadSmolVLA(const ModelConfig& config) {
    return std::make_unique<FlowPolicy>(config);
}
}  // namespace vla
