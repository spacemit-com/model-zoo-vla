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

void Predict(vla::Policy* policy, const fs::path& input, const fs::path& output) {
    std::ifstream meta(input / "observation.json");
    const auto json = Json::parse(meta);
    auto rgb = Read<uint8_t>(input / "ego_view.rgb", 320 * 240 * 3);
    vla::Observation obs;
    obs.cameras["ego_view"] = {rgb.data(), rgb.size(), 320, 240};
    obs.state = json.at("state").get<decltype(obs.state)>();
    obs.instruction = json.at("instruction").get<std::string>();
    std::vector<uint16_t> noise;
    if (fs::exists(input / "noise.f16")) noise = Read<uint16_t>(input / "noise.f16", 64 * 132);
    auto begin = Clock::now();
    const auto result = policy->Predict(obs, noise);
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    std::ofstream out(output);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << Json{{"steps", result.steps}, {"predict_ms", ms}, {"fields", result.fields}} << '\n';
    out.close();
    std::cout << input.filename().string() << ": " << result.steps << " steps, " << ms << " ms\n";
}
// Explicit backend mode: images and state are described by the observation, not the robot type.
int Replay(int argc, char** argv) {
    if (argc != 7) throw std::invalid_argument("usage: vla_predict --backend NAME MODEL_DIR OBS_DIR NEW_ACTION.f32 ROUNDS");
    const auto root = fs::path(argv[4]);
    const fs::path dest(argv[5]);
    const int rounds = std::stoi(argv[6]);
    if (rounds < 1 || rounds > 100 || fs::exists(dest)) throw std::invalid_argument("expected 1..100 rounds and a new output");
    std::ifstream meta(root / "observation.json");
    const auto j = Json::parse(meta);
    auto policy = vla::LoadPolicy({argv[2], {}, argv[3], j.value("auxiliary", ""), 12345});
    vla::Observation obs;
    obs.instruction = j.at("instruction").get<std::string>();
    obs.state = j.at("state").get<decltype(obs.state)>();
    std::map<std::string, std::vector<uint8_t>> frames;
    for (const auto& item : j.at("cameras").items()) {
        const auto& c = item.value();
        int w = c.at("width"), h = c.at("height");
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096) throw std::invalid_argument("invalid image size");
        auto& rgb = frames[item.key()];
        rgb = Read<uint8_t>(root / c.at("file").get<std::string>(), size_t(w) * h * 3);
        obs.cameras[item.key()] = {rgb.data(), rgb.size(), w, h};
    }
    const auto* noise_key = "noise_f32";
    std::vector<float> fixed;
    auto* replay = dynamic_cast<vla::FloatNoisePolicy*>(policy.get());
    if (j.contains(noise_key)) {
        if (!replay) throw std::invalid_argument("backend does not accept FP32 replay noise");
        fixed = Read<float>(root / j.at(noise_key).get<std::string>(), j.at("noise_count").get<size_t>());
    }
    for (int r = -1; r < rounds; ++r) {
        const auto start = Clock::now();
        auto chunk = fixed.empty() ? policy->Predict(obs) : replay->PredictWithFloatNoise(obs, fixed);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
        std::cout << "round=" << r << " steps=" << chunk.steps << " wall_ms=" << ms << std::endl;
        if (r == rounds - 1) {
            const auto& field = chunk.fields.at(j.at("output_field").get<std::string>());
            std::ofstream file(dest, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.write(reinterpret_cast<const char*>(field.data()), field.size() * sizeof(float));
            file.close();
        }
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--backend") {
        try { return Replay(argc, argv); }
        catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    }
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const int base = bench ? 2 : 1;
    if (argc < base + 4) {
        std::cerr << "usage: vla_predict [--bench] ASSETS AUX NEW_OUTPUT_DIR OBS_DIR...\n";
        return 2;
    }
    try {
        const fs::path output(argv[base + 2]);
        auto model = vla::LoadPolicy({"gr00t_n17", {}, argv[base], argv[base + 1]});
        if (!fs::create_directory(output)) throw std::runtime_error("Output directory already exists");
        for (int i = base + 3; i < argc; ++i) {
            const auto input = fs::canonical(argv[i]);
            const auto prefix = input.filename().string();
            if (bench && !fs::exists(input / "noise.f16"))
                throw std::runtime_error("Benchmark requires a fixed noise fixture");
            for (int j = bench ? -4 : 0; j < (bench ? 12 : 1); ++j) {
                const auto dest = output / (prefix + (bench ? "." + std::to_string(j) : "") + ".json");
                if (fs::exists(dest)) throw std::runtime_error("Duplicate observation basename");
                Predict(model.get(), input, dest);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
