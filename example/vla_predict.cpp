/**
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    *
    * @file vla_predict.cpp
    * @brief Run one or more raw observations with a persistent native VLA policy.
    */
#include <chrono>
#include <filesystem>  // NOLINT(build/c++17): the SDK requires C++17.
#include <fstream>
#include <iostream>
#include <map>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

#include "vla_service.h"

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
template<class T> std::vector<T> Read(const fs::path& path, size_t count) {
    std::ifstream in(path, std::ios::binary);
    std::vector<T> data(count);
    if (!in.read(reinterpret_cast<char*>(data.data()), count * sizeof(T)) || in.peek() != EOF)
        throw std::runtime_error("Wrong size or missing input: " + path.string());
    return data;
}

void Predict(vla::Policy* policy, const fs::path& input, const fs::path& output,
                int warmup, int repeats, const std::string& backend) {
    const bool smolvla = backend == "smolvla";
    const bool groot_libero = backend == "gr00t_n17_libero";
    const auto json = Json::parse(std::ifstream(input / "observation.json"));
    vla::Observation obs;
    std::map<std::string, std::vector<uint8_t>> frames;
    auto* replay = dynamic_cast<vla::FloatNoisePolicy*>(policy);
    std::vector<uint16_t> half;
    std::vector<float> full;
    if (replay || groot_libero) {
        std::vector<std::string> names;
        if (smolvla) {
            const auto& cameras = json.at("cameras");
            if (!cameras.is_object() || cameras.empty() || cameras.size() > 3)
                throw std::invalid_argument("Expected one to three RGB cameras");
            for (auto it = cameras.begin(); it != cameras.end(); ++it) names.push_back(it.key());
        } else {
            names = {"agent", "wrist"};
        }
        for (const auto& key : names) {
            const auto& camera = json.at("cameras").at(key);
            const int w = camera.at("width"), h = camera.at("height");
            if (w < 1 || h < 1 || w > 4096 || h > 4096) throw std::invalid_argument("Invalid RGB frame size");
            if (!smolvla && (w != 256 || h != 256)) throw std::invalid_argument("Expected 256x256 LIBERO frames");
            auto& frame = frames[key];
            frame = Read<uint8_t>(input / camera.at("file").get<std::string>(), w * h * 3);
            obs.cameras[key] = {frame.data(), frame.size(), w, h};
        }
        if (groot_libero) {
            if (json.contains("noise_f32")) throw std::invalid_argument("GR00T replay requires noise.f16");
            if (fs::exists(input / "noise.f16")) half = Read<uint16_t>(input / "noise.f16", 40 * 132);
            if (json.value("noise_count", half.size()) != half.size())
                throw std::invalid_argument("GR00T noise_count does not match noise.f16");
        } else if (json.contains("noise_f32")) {
            const auto count = json.at("noise_count").get<size_t>();
            if (count != 10 * 32 && count != 50 * 32) throw std::invalid_argument("Invalid LIBERO noise count");
            full = Read<float>(input / json.at("noise_f32").get<std::string>(), count);
        }
    } else {
        const bool gr1 = backend == "gr00t_n15_robocasa_gr1";
        const int w = gr1 ? 256 : 320, h = gr1 ? 256 : 240;
        auto& frame = frames["ego_view"];
        frame = Read<uint8_t>(input / "ego_view.rgb", w * h * 3);
        obs.cameras["ego_view"] = {frame.data(), frame.size(), w, h};
        if (fs::exists(input / "noise.f16")) half = Read<uint16_t>(input / "noise.f16", gr1 ? 16 * 32 : 64 * 132);
    }
    const bool fixed = !half.empty() || !full.empty();
    if ((warmup || repeats > 1) && !fixed) throw std::invalid_argument("Benchmark requires fixed noise");
    obs.state = json.at("state").get<decltype(obs.state)>();
    obs.instruction = json.at("instruction").get<std::string>();
    std::vector<double> times;
    vla::ActionChunk result;
    for (int i = -warmup; i < repeats; ++i) {
        auto begin = Clock::now();
        auto chunk = replay ? replay->PredictWithFloatNoise(obs, full) : policy->Predict(obs, half);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        if (i >= 0) times.push_back(ms);
        result = std::move(chunk);
    }
    auto prefix = (output / input.filename()).string();
    std::ofstream out(prefix + ".json");
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << Json{{"steps", result.steps}, {"predict_ms", times}, {"fields", result.fields},
                {"fixed_noise", fixed}} << '\n';
    out.close();
    std::ofstream raw(prefix + ".f32", std::ios::binary);
    raw.exceptions(std::ios::failbit | std::ios::badbit);
    for (const char* name : {"motion_token", "left_hand_joints", "right_hand_joints", "action",
                            "left_arm", "right_arm", "left_hand", "right_hand", "waist"}) {
        if (!result.fields.count(name)) continue;
        const auto& v = result.fields.at(name);
        raw.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
    }
    raw.close();
    std::cout << input.filename().string() << ": " << result.steps << " steps, " << times.back() << " ms\n";
}
}  // namespace

int main(int argc, char** argv) try {
    vla::ModelConfig model;
    fs::path output;
    std::vector<fs::path> inputs;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--benchmark") {
            bench = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + arg);
        if (arg == "--backend") model.backend = argv[i];
        else if (arg == "-m") model.assets = argv[i];
        else if (arg == "--mmproj") model.auxiliary = argv[i];
        else if (arg == "--input") inputs.emplace_back(fs::canonical(argv[i]));
        else if (arg == "--output") output = argv[i];
        else throw std::invalid_argument("Unknown option: " + arg);
    }
    if (inputs.empty() || model.backend.empty() || model.assets.empty() ||
        model.auxiliary.empty() || output.empty() || fs::exists(output)) {
        std::cerr << "vla_predict --backend NAME -m MODEL --mmproj PROJECTOR "
                        "--input DIR [--input DIR ...] --output NEW_DIR [--benchmark]\n";
        return 2;
    }
    auto policy = vla::LoadPolicy(model);
    if (!fs::create_directories(output)) throw std::runtime_error("Cannot create output directory");
    for (const auto& input : inputs) {
        if (fs::exists(output / (input.filename().string() + ".json")))
            throw std::invalid_argument("Duplicate observation basename");
        Predict(policy.get(), input, output, bench ? 4 : 0, bench ? 12 : 1, model.backend);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
