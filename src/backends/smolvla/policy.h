/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy.h
 * @brief SmolVLA policy constructor.
 */
#ifndef SMOLVLA_POLICY_H  // NOLINT(build/header_guard): the factory includes multiple policy.h files.
#define SMOLVLA_POLICY_H
#include "vla_service.h"

namespace vla {
std::unique_ptr<Policy> LoadSmolVLA(const ModelConfig& config);
}  // namespace vla
#endif  // SMOLVLA_POLICY_H
