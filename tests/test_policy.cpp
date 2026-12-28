/**
    * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
    * SPDX-License-Identifier: Apache-2.0
    *
    * @file test_policy.cpp
    * @brief Check policy selection without a model or device.
    */
#include "vla_service.h"

#include <stdexcept>
#include <string>

int main() {
    for (const char* name : {"gr00t_n17", "llama_groot_n17_locomanilab", "pi0_libero", "molmoact2_libero",
                            "smolvla", "gr00t_n15_robocasa_gr1", "gr00t_n17_libero", "unknown"}) {
        vla::ModelConfig config;
        config.backend = name;
        const bool unknown = config.backend == "unknown";
        try {
            vla::LoadPolicy(config);
            return 1;
        } catch (const std::invalid_argument& e) {
            if (!unknown && !VLA_EXPECT_INFERENCE) return 2;
            if (unknown != (std::string(e.what()).find("Unsupported VLA backend") == 0)) return 2;
        } catch (const std::runtime_error& e) {
            if (unknown || VLA_EXPECT_INFERENCE ||
                std::string(e.what()).find("without K3 inference backends") == std::string::npos) return 3;
        }
    }
    return 0;
}
