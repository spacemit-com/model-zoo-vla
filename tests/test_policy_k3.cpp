/**
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    *
    * @file test_policy_k3.cpp
    * @brief Check both calls and reloading against a frozen action fixture on K3.
    */
#include "vla_service.h"

#include <cstring>
#include <filesystem>  // NOLINT(build/c++17): the SDK requires C++17.
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace {
namespace fs = std::filesystem;
template<class T>
std::vector<T> Read(const fs::path& path, size_t count) {
    std::vector<T> values(count);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(values.data()), count * sizeof(T)) || f.peek() != EOF)
        throw std::runtime_error("Wrong fixture size: " + path.string());
    return values;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 6) {
        std::cerr << "test_policy_k3 BACKEND MODEL MMPROJ SAMPLE GOLDEN.f32\n";
        return 2;
    }
    const vla::ModelConfig cfg{argv[1], {}, argv[2], argv[3]};
    const bool gr1 = cfg.backend == "gr00t_n15_robocasa_gr1";
    const bool molmo = cfg.backend == "molmoact2_libero";
    const bool groot_libero = cfg.backend == "gr00t_n17_libero";
    const bool libero = groot_libero || molmo || cfg.backend == "pi0_libero";
    const size_t steps = gr1 || groot_libero ? 16 : (molmo ? 10 : 50);
    const bool smol = cfg.backend == "smolvla";
    const bool flow = libero || smol;
    const bool float_noise = flow && !groot_libero;
    const fs::path dir(argv[4]);
    const auto meta = nlohmann::json::parse(std::ifstream(dir / "observation.json"));
    const size_t count = smol ? fs::file_size(argv[5]) / sizeof(float) :
                        (gr1 ? steps * 29 : (libero ? steps * 7 : 4992));
    if (smol && (!count || count % 50 || count > 1600)) throw std::invalid_argument("Invalid action fixture");
    const auto golden = Read<float>(argv[5], count);
    vla::Observation obs;
    obs.instruction = meta.at("instruction");
    obs.state = meta.at("state").get<decltype(obs.state)>();
    std::map<std::string, std::vector<uint8_t>> frames;
    std::vector<float> full;
    std::vector<uint16_t> half;
    if (flow) {
        const auto& cameras = meta.at("cameras");
        if (cameras.empty()) throw std::invalid_argument("Missing camera fixture");
        for (auto it = cameras.begin(); it != cameras.end(); ++it) {
            const int w = it->at("width"), h = it->at("height");
            if (w < 1 || h < 1 || w > 4096 || h > 4096) throw std::invalid_argument("Invalid frame size");
            auto& f = frames[it.key()];
            f = Read<uint8_t>(dir / it->at("file").get<std::string>(), w * h * 3);
            obs.cameras[it.key()] = {f.data(), f.size(), w, h};
        }
        if (libero) {
            if (frames.at("agent") == frames.at("wrist")) throw std::invalid_argument("Use distinct camera frames");
            obs.cameras["unused"] = {};
        }
        if (groot_libero) {
            half = Read<uint16_t>(dir / "noise.f16", 40 * 132);
            if (meta.contains("noise_f32") || meta.value("noise_count", half.size()) != half.size())
                throw std::invalid_argument("Invalid GR00T noise fixture");
        } else {
            full = Read<float>(dir / meta.at("noise_f32").get<std::string>(), steps * 32);
        }
    } else {
        auto& f = frames["ego_view"];
        const int w = gr1 ? 256 : 320, h = gr1 ? 256 : 240;
        f = Read<uint8_t>(dir / "ego_view.rgb", w * h * 3);
        obs.cameras["ego_view"] = {f.data(), f.size(), w, h};
        half = Read<uint16_t>(dir / "noise.f16", gr1 ? 16 * 32 : 64 * 132);
    }
    for (int load = 0; load < 2; ++load) {
        auto policy = vla::LoadPolicy(cfg);
        auto* fp = dynamic_cast<vla::FloatNoisePolicy*>(policy.get());
        if (float_noise != (fp != nullptr)) throw std::runtime_error("Wrong replay interface");
        auto predict = [&](const vla::Observation& input) {
            return float_noise ? fp->PredictWithFloatNoise(input, full) : policy->Predict(input, half);
        };
        if (load == 0) {
            auto reject = [&](const vla::Observation& input, const char* field) {
                try {
                    predict(input);
                } catch (const std::logic_error&) {
                    return;
                } catch (const std::runtime_error&) {
                    return;
                }
                throw std::runtime_error(std::string("Accepted malformed ") + field);
            };
            auto invalid = obs;
            invalid.cameras.at(smol ? frames.begin()->first : (libero ? "wrist" : "ego_view")).bytes--;
            reject(invalid, "RGB frame");
            invalid = obs;
            invalid.state.at(flow ? "state" : "left_arm").clear();
            reject(invalid, "state");
            if (float_noise) {
                full.push_back(0);
                reject(obs, "float noise");
                full.pop_back();
            } else {
                half.push_back(0);
                reject(obs, "half noise");
                half.pop_back();
            }
        }
        // A failed request must leave this same handle usable.
        for (int repeat = 0; repeat < 2; ++repeat) {
            auto chunk = predict(obs);
            if (chunk.steps != (flow || gr1 ? steps : 64u) ||
                chunk.fields.size() != (flow ? 1u : (gr1 ? 5u : 3u))) return 3;
            size_t offset = 0;
            auto check = [&](const char* name, size_t width) {
                const auto& values = chunk.fields.at(name);
                if (values.size() != chunk.steps * width ||
                    std::memcmp(values.data(), golden.data() + offset, values.size() * sizeof(float)))
                    throw std::runtime_error(std::string("Action mismatch: ") + name);
                offset += values.size();
            };
            if (flow) {
                check("action", count / steps);
            } else if (gr1) {
                check("left_arm", 7);
                check("right_arm", 7);
                check("left_hand", 6);
                check("right_hand", 6);
                check("waist", 3);
            } else {
                check("motion_token", 64);
                check("left_hand_joints", 7);
                check("right_hand_joints", 7);
            }
        }
    }
    std::cout << cfg.backend << ": two loads, four exact predictions\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
