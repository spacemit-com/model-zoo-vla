/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file processor.h
 * @brief LocoManiLab state, language positions and action packing.
 */
#ifndef PROCESSOR_H
#define PROCESSOR_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "vla_service.h"

namespace vla::groot {
constexpr size_t kSteps = 64, kWidth = 132;
struct Field {
    std::string name;
    std::vector<float> low, high;
};
struct Contract {
    std::vector<Field> state, actions;
    explicit Contract(const std::string& path);
};
struct Language {
    std::vector<int32_t> ids, positions;
    std::vector<uint8_t> mask;
};
std::string Prompt(const std::string& instruction);
Language PackLanguage(std::vector<int32_t> ids, int32_t image_pad);
uint16_t RoundBfloatToHalf(float value);
std::vector<uint16_t> PackState(const Observation& input, const Contract& contract);
ActionChunk Decode(const std::vector<uint16_t>& raw, const Contract& contract);
}  // namespace vla::groot
#endif  // PROCESSOR_H
