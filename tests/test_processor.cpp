/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file test_processor.cpp
 * @brief Check precision boundaries, prompt layout and invalid model inputs.
 */
#include <iostream>
#include <stdexcept>
#include <vector>
#include "processor.h"

namespace {
void Check(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
}
}  // namespace

int main() {
    using vla::groot::RoundBfloatToHalf;
    try {
        Check(RoundBfloatToHalf(-0.f) == 0x8000, "negative zero");
        Check(RoundBfloatToHalf(1.f) == 0x3c00, "one");
        Check(RoundBfloatToHalf(0x1p-24f) == 1, "half subnormal");
        Check(RoundBfloatToHalf(0x1p-25f) == 0, "half subnormal tie");
        Check(RoundBfloatToHalf(0x1.01p0f) == 0x3c00, "bfloat even tie");
        std::vector<int32_t> ids(66, 42);
        ids.front() = 1;
        ids.back() = 2;
        auto l = vla::groot::PackLanguage(ids, 42);
        Check(!l.mask.front() && l.mask[64] && !l.mask.back(), "mask");
        Check(l.positions[65] == 9 && l.positions[66 + 64] == 8 && l.positions[132 + 64] == 8,
            "three-axis positions");
        Check(vla::groot::Prompt("Open, DOOR!").find("open door<|im_end|>") != std::string::npos,
            "prompt cleanup");
        ids[7] = 2;
        try {
            vla::groot::PackLanguage(ids, 42);
            throw std::runtime_error("Accepted split image span");
        } catch (const std::invalid_argument&) {}
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
