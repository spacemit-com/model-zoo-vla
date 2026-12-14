/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy.h
 * @brief GR00T N1.7 policy constructor.
 */
#ifndef POLICY_H
#define POLICY_H
#include "vla_service.h"

namespace vla {
std::unique_ptr<Policy> LoadGrootN17(const ModelConfig& config);
}  // namespace vla
#endif  // POLICY_H
