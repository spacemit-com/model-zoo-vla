/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file pi0_policy.h
 * @brief LIBERO pi0 policy constructor.
 */
#ifndef PI0_POLICY_H
#define PI0_POLICY_H
#include "vla_service.h"

namespace vla {
std::unique_ptr<Policy> LoadPi0Libero(const ModelConfig& config);
}  // namespace vla
#endif  // PI0_POLICY_H
