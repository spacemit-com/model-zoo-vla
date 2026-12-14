/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file core_profile.h
 * @brief Stage CPU occupancy and task-body accounting for isolated diagnostics.
 */
#ifndef CORE_PROFILE_H
#define CORE_PROFILE_H

#include <array>
#include <cstdio>

#include <ggml-spacemit/packed/worker_pool.h>

namespace spacemit_packed {
class CoreProfile {
public:
    explicit CoreProfile(WorkerPool& pool) : pool_(pool), previous_(pool.ReadAccounting()) {}
    void Stamp(size_t index) {
        if (!pool_.AccountingMode()) return;
        const auto current = pool_.ReadAccounting();
        auto& value = stages_.at(index);
        value.wall_ms += current.wall_ms - previous_.wall_ms;
        value.process_cpu_ms += current.process_cpu_ms - previous_.process_cpu_ms;
        value.dispatch_wall_ms += current.dispatch_wall_ms - previous_.dispatch_wall_ms;
        value.dispatches += current.dispatches - previous_.dispatches;
        value.snapshot_ms += previous_.snapshot_ms;
        for (size_t id = 0; id < pool_.Size(); ++id) {
            value.cpu_ms[id] += current.cpu_ms[id] - previous_.cpu_ms[id];
            value.task_cpu_ms[id] += current.task_cpu_ms[id] - previous_.task_cpu_ms[id];
            value.task_wall_ms[id] += current.task_wall_ms[id] - previous_.task_wall_ms[id];
        }
        previous_ = current;
    }
    void Flush() const {
        if (!pool_.AccountingMode()) return;
        constexpr const char* names[] = {"vit", "embedding", "llm", "vlln", "vl", "cross_kv", "state",
            "action_encoder", "dit", "decoder", "euler"};
        for (size_t index = 0; index < stages_.size(); ++index) {
            const auto& value = stages_[index];
            std::fprintf(stderr, "{\"owned_cores\":\"%s\",\"mode\":%d,\"wall_ms\":%.9f,"
                "\"process_cpu_ms\":%.9f,\"dispatch_wall_ms\":%.9f,\"dispatches\":%zu,\"snapshot_ms\":%.9f",
                names[index], pool_.AccountingMode(), value.wall_ms, value.process_cpu_ms, value.dispatch_wall_ms,
                value.dispatches, value.snapshot_ms);
            auto array = [&](const char* name, const std::array<double, 8>& values) {
                std::fprintf(stderr, ",\"%s\":[", name);
                for (size_t id = 0; id < pool_.Size(); ++id)
                    std::fprintf(stderr, "%s%.9f", id ? "," : "", values[id]);
                std::fputc(']', stderr);
            };
            array("thread_cpu_ms", value.cpu_ms);
            array("task_cpu_ms", value.task_cpu_ms);
            array("task_wall_ms", value.task_wall_ms);
            std::fputs("}\n", stderr);
        }
    }

private:
    WorkerPool& pool_;
    WorkerAccounting previous_;
    std::array<WorkerAccounting, 11> stages_{};
};
}  // namespace spacemit_packed
#endif  // CORE_PROFILE_H
