/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * @file policy.h
 * @brief LIBERO MolmoAct2 policy constructor.
 */
#ifndef MOLMOACT2_POLICY_H  // NOLINT(build/header_guard): the factory includes multiple policy.h files.
#define MOLMOACT2_POLICY_H
#include "vla_service.h"

namespace vla {
std::unique_ptr<Policy> LoadMolmoAct2Libero(const ModelConfig& config);
}  // namespace vla
#endif  // MOLMOACT2_POLICY_H
