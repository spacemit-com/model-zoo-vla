/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file camera_input.cpp
 * @brief Exact area resize and patch layout for the 240x320 head camera.
 */
#include "full_model.h"

#include <algorithm>
#include <array>

namespace groot_k3 {
using namespace spacemit_packed;  // NOLINT(build/namespaces): local to this translation unit.
namespace {
struct Interpolation {
    int first, second, weight;
};

const std::array<Interpolation, 256>& CropMap() {
    static const auto lookup = [] {
        std::array<Interpolation, 256> result{};
        for (int x = 0; x < 256; ++x) {
            int i = x * 243 / 256;
            int remainder = std::max(0, (x + 1) * 243 - (i + 1) * 256);
            result[x] = {i, std::min(242, i + 1), (remainder * 2048 + 121) / 243};
        }
        return result;
    }();
    return lookup;
}
}  // namespace

void FullModel::PrepareHeadCamera(const uint8_t* rgb, const Half* lut, Half* patches) {
    constexpr int kPitch = 256 * 3;
    static constexpr uint8_t black[320 * 3]{};
    auto raw = [rgb](int y) { return y >= 0 && y < 240 ? rgb + y * 320 * 3 : black; };
    const auto& map = CropMap();
    ScratchArray<uint16_t> horizontal(243 * kPitch);
    pool_.Run([&](size_t id) {
        uint8_t area[kPitch];
        for (size_t y = id * 243 / pool_.Size(); y < (id + 1) * 243 / pool_.Size(); ++y) {
            int dy = static_cast<int>(y) + 6, sy = dy * 5 / 4 - 40, wy = 4 - dy % 4;
            const auto* top = raw(sy);
            const auto* bottom = raw(sy + 1);
            // 320 -> 256: exact coverage is an integer numerator over 25.
            for (int x = 0; x < 256; ++x) {
                int sx = x * 5 / 4 * 3, wx = 4 - x % 4;
                for (int c = 0; c < 3; ++c) {
                    int a = top[sx + c] * wx + top[sx + c + 3] * (5 - wx);
                    int b = bottom[sx + c] * wx + bottom[sx + c + 3] * (5 - wx);
                    area[x * 3 + c] = (a * wy + b * (5 - wy) + 12) / 25;
                }
            }
            for (int x = 0; x < 256; ++x) {
                auto p = map[x];
                for (int c = 0; c < 3; ++c) {
                    int a = area[(p.first + 6) * 3 + c], b = area[(p.second + 6) * 3 + c];
                    horizontal[y * kPitch + x * 3 + c] = (a * (2048 - p.weight) + b * p.weight) >> 4;
                }
            }
        }
    });
    pool_.Run([&](size_t id) {
        for (size_t tile = id * 256 / pool_.Size(); tile < (id + 1) * 256 / pool_.Size(); ++tile) {
            size_t y0 = tile / 32 * 32 + tile % 4 / 2 * 16;
            size_t x0 = tile / 4 % 8 * 32 + tile % 2 * 16;
            for (int y = 0; y < 16; ++y) {
                auto p = map[y0 + y];
                const auto* a = horizontal.data() + p.first * kPitch + x0 * 3;
                const auto* b = horizontal.data() + p.second * kPitch + x0 * 3;
                for (int c = 0; c < 3; ++c) {
                    auto* out = patches + tile * 1536 + c * 512 + y * 16;
                    for (int x = 0; x < 16; ++x) {
                        int j = x * 3 + c;
                        // Match the uint8 INTER_AREA upsampling path's two integer truncations.
                        int v = ((a[j] * (2048 - p.weight)) >> 16) + ((b[j] * p.weight) >> 16);
                        out[x] = out[x + 256] = lut[(v + 2) >> 2];
                    }
                }
            }
        }
    });
}
}  // namespace groot_k3
