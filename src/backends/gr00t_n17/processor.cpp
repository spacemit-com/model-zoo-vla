/**
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 *
 * @file processor.cpp
 * @brief Preprocessing and action decoding for the one-camera LocoManiLab checkpoint.
 */
#include "processor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>
#include <nlohmann/json.hpp>

namespace vla::groot {
namespace {
using Json = nlohmann::json;

std::vector<Field> Fields(const Json& keys, const Json& stats) {
    std::vector<Field> fields;
    size_t used = 0;
    std::set<std::string> names;
    for (const auto& key : keys) {
        Field f;
        f.name = key.get<std::string>();
        const auto& p = stats.at(f.name);
        f.low = p.at("min").get<std::vector<float>>();
        f.high = p.at("max").get<std::vector<float>>();
        if (!names.insert(f.name).second || f.low.empty() || f.low.size() != f.high.size() ||
            f.low.size() != p.at("dim").get<size_t>() || f.low.size() > kWidth - used)
            throw std::invalid_argument("Invalid contract field: " + f.name);
        for (size_t i = 0; i < f.low.size(); ++i) {
            if (!std::isfinite(f.low[i]) || !std::isfinite(f.high[i]) || f.high[i] < f.low[i])
                throw std::invalid_argument("Invalid normalization range: " + f.name);
        }
        used += f.low.size();
        fields.push_back(std::move(f));
    }
    if (fields.empty()) throw std::invalid_argument("Empty modality");
    return fields;
}

float FromHalf(uint16_t x) {
    const int exp = (x >> 10) & 31;
    if (exp == 31) throw std::runtime_error("Nonfinite action from inference");
    const float v = std::ldexp(float((x & 1023) + (exp ? 1024 : 0)), exp ? exp - 25 : -24);
    return x & 0x8000 ? -v : v;
}
}  // namespace

Contract::Contract(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path);
    const auto c = Json::parse(in);
    const auto& m = c.at("modality");
    const auto steps = m.at("delta_indices").get<std::vector<int>>();
    if (steps.size() != kSteps) throw std::invalid_argument("Expected 64 action steps");
    for (size_t i = 0; i < kSteps; ++i)
        if (steps[i] != int(i)) throw std::invalid_argument("Invalid action step indices");
    actions = Fields(m.at("modality_keys"), c.at("norm"));
    if (m.at("action_configs").size() != actions.size())
        throw std::invalid_argument("Invalid action configuration");
    for (const auto& cfg : m.at("action_configs"))
        if (cfg.at("rep") != "absolute") throw std::invalid_argument("Expected absolute actions");
    state = Fields(c.at("state_modality").at("modality_keys"), c.at("state_norm"));
}

uint16_t RoundBfloatToHalf(float value) {
    if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite policy input");
    uint32_t u;
    std::memcpy(&u, &value, sizeof(u));
    const uint32_t bf = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    const uint16_t sign = (bf & 0x8000);
    const int e = int((bf >> 7) & 255) - 127;
    const unsigned m = bf & 127;
    if (e > 15) throw std::invalid_argument("Input overflows FP16");
    if (e >= -14) return sign | ((e + 15) << 10) | (m << 3);
    if (e < -25) return sign;
    // Round subnormals to nearest even, including the tie at half the least subnormal.
    const unsigned shift = unsigned(-e - 17);
    if (e >= -17) return sign | ((128 + m) << (e + 17));
    const unsigned sig = 128 + m, half = 1u << (shift - 1);
    return sign | ((sig + half - 1 + ((sig >> shift) & 1)) >> shift);
}

std::string Prompt(const std::string& instruction) {
    if (instruction.size() > 4096) throw std::invalid_argument("Instruction too long");
    std::string text;
    for (unsigned char c : instruction) {
        if (c >= 128) throw std::invalid_argument("This task suite expects English ASCII prompts");
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == ' ' ||
            (c >= 9 && c <= 13)) text.push_back(static_cast<char>(c));
    }
    if (text.find_first_not_of(" \t\r\n\f\v") == std::string::npos)
        throw std::invalid_argument("Empty instruction");
    std::string result = "<|im_start|>user\n<|vision_start|>";
    for (size_t i = 0; i < 64; ++i) result += "<|image_pad|>";
    return result + "<|vision_end|>" + text + "<|im_end|>\n";
}

Language PackLanguage(std::vector<int32_t> ids, int32_t image_pad) {
    const size_t n = ids.size();
    if (n < 64 || n > 512) throw std::invalid_argument("Invalid token count");
    Language l{std::move(ids), std::vector<int32_t>(3 * n), std::vector<uint8_t>(n)};
    int32_t offset = 0;
    bool seen = false;
    for (size_t i = 0; i < n;) {
        if (l.ids[i] != image_pad) {
            l.positions[i] = l.positions[n + i] = l.positions[2 * n + i] = offset++;
            ++i;
        } else {
            if (seen || n - i < 64) throw std::invalid_argument("Invalid image token span");
            seen = true;
            for (int j = 0; j < 64; ++j, ++i) {
                if (l.ids[i] != image_pad) throw std::invalid_argument("Split image tokens");
                l.mask[i] = 1;
                l.positions[i] = offset;
                l.positions[n + i] = offset + j / 8;
                l.positions[2 * n + i] = offset + j % 8;
            }
            offset += 8;
        }
    }
    if (!seen) throw std::invalid_argument("No image tokens");
    return l;
}

std::vector<uint16_t> PackState(const Observation& input, const Contract& contract) {
    std::vector<uint16_t> state(kWidth);
    size_t index = 0;
    for (const auto& f : contract.state) {
        const auto& v = input.state.at(f.name);
        if (v.size() != f.low.size()) throw std::invalid_argument("State dimension: " + f.name);
        for (size_t i = 0; i < v.size(); ++i) {
            if (!std::isfinite(v[i])) throw std::invalid_argument("Nonfinite state: " + f.name);
            const float span = f.high[i] - f.low[i];
            const float scaled = span > 1e-6f ? 2.f * (v[i] - f.low[i]) / span - 1.f : 0.f;
            state[index++] = RoundBfloatToHalf(std::clamp(scaled, -1.f, 1.f));
        }
    }
    return state;
}

ActionChunk Decode(const std::vector<uint16_t>& raw, const Contract& contract) {
    if (raw.size() != kWidth * kSteps) throw std::invalid_argument("Action tensor shape");
    ActionChunk out;
    out.steps = kSteps;
    size_t offset = 0;
    for (const auto& f : contract.actions) {
        const size_t d = f.low.size();
        auto& v = out.fields[f.name];
        v.resize(kSteps * d);
        for (size_t t = 0; t < kSteps; ++t) {
            for (size_t j = 0; j < d; ++j) {
                const float x = std::clamp(FromHalf(raw[t * kWidth + offset + j]), -1.f, 1.f);
                v[t * d + j] = ((x + 1.f) * .5f) * (f.high[j] - f.low[j]) + f.low[j];
            }
        }
        offset += d;
    }
    return out;
}
}  // namespace vla::groot
