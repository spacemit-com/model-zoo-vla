/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file full_model.cpp
 * @brief GGUF embedding lookup and the complete four-step action forward.
 */
#include "full_model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>

#include <ggml-spacemit/packed/half.h>
#include "core_profile.h"
#include <gguf.h>

namespace groot_k3 {
using namespace spacemit_packed;  // NOLINT(build/namespaces): local to this translation unit.
namespace {


double Milliseconds() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

Embeddings::Embeddings(const std::string& path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    if (!gguf) throw std::runtime_error("Public GGUF metadata load failed");
    auto index = gguf_find_tensor(gguf.get(), "token_embd.weight");
    if (index < 0) throw std::runtime_error("GGUF token embeddings absent");
    const auto* shape = gguf_get_tensor_ne(gguf.get(), index);
    if (gguf_get_tensor_type(gguf.get(), index) != GGML_TYPE_F16 || shape[0] != 2048 || shape[1] <= 0 ||
        shape[1] > 1000000 || shape[2] != 1 || shape[3] != 1)
        throw std::runtime_error("GGUF requires FP16 2048-wide token embeddings");
    offset_ = gguf_get_tensor_offset(gguf.get(), index);
    vocabulary_ = shape[1];
    uint64_t data_offset = gguf_get_data_offset(gguf.get());
    int descriptor = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat status {};
    if (descriptor < 0) throw std::runtime_error("Cannot open GGUF mapping");
    if (fstat(descriptor, &status) || status.st_size < 0) {
        close(descriptor);
        throw std::runtime_error("Cannot stat GGUF");
    }
    bytes_ = status.st_size;
    if (offset_ > bytes_ || data_offset > bytes_ - offset_ || vocabulary_ * 4096 > bytes_ - offset_ - data_offset) {
        close(descriptor);
        throw std::runtime_error("GGUF embedding bounds");
    }
    offset_ += data_offset;
    mapping_ = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, descriptor, 0);
    close(descriptor);
    if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        throw std::runtime_error("GGUF mmap failed");
    }
}

Embeddings::~Embeddings() {
    if (mapping_) munmap(mapping_, bytes_);
}

HalfArray Embeddings::Lookup(const int32_t* ids, size_t count) const {
    HalfArray result(count * 2048);
    auto* base = reinterpret_cast<const Half*>(static_cast<const uint8_t*>(mapping_) + offset_);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= vocabulary_)
            throw std::invalid_argument("Token outside vocabulary");
        std::copy_n(base + size_t(ids[i]) * 2048, 2048, result.data() + i * 2048);
    }
    return result;
}

FullModel::FullModel(
    const std::string& assets, const std::string& auxiliary, size_t threads, bool tcm)
    : pool_(threads),
        tcm_(tcm ? std::make_unique<Tcm>(true) : nullptr),
        embeddings_(assets + "/llm_libero_fused.gguf"),
        vision_(assets + "/vit_fp8.weights.bin"),
        language_(assets + "/llm_fused"),
        action_(assets, auxiliary) {
    BinaryReader constants(auxiliary + "/constants.bin");
    auto magic = constants.Read<char>(8);
    if (std::string(magic.begin(), magic.end()) != "GROOTC01") throw std::runtime_error("Constants format");
    position_ = constants.Read<Half>(64 * 1536);
    for (auto* norm : {&vlln_gamma_, &vlln_beta_}) {
        auto source = constants.Read<Half>(2048);
        norm->resize(2048);
        for (size_t i = 0; i < 2048; ++i) (*norm)[i] = HalfToFloat(source[i]);
    }
    for (auto& time : time_) time = constants.Read<Half>(64 * 1536);
    for (auto& mod : mod_) mod = constants.Read<Half>(32 * 3072);
    for (auto& outmod : outmod_) outmod = constants.Read<Half>(3072);
    constants.End();
    action_.PrepareTimeSuffix(pool_, tcm_.get(), time_);
}

ForwardResult FullModel::Run(const HalfArray& pixels, const std::vector<int32_t>& ids,
    const std::vector<uint8_t>& visual, const std::vector<int32_t>& positions, const HalfArray& state,
    const HalfArray& noise, bool capture) {
    if (ids.size() != visual.size() ||
        std::count_if(visual.begin(), visual.end(), [](uint8_t x) { return x != 0; }) != 64 || state.size() != 132 ||
        noise.size() != 64 * 132)
        throw std::invalid_argument("Full model input contract");
    ForwardResult result;
    auto record = [&](const HalfArray& value) {
        if (capture) result.trace.push_back(value);
    };
    auto& times = result.milliseconds;
    CoreProfile cores(pool_);
    double start = Milliseconds(), last = start;
    auto stamp = [&](size_t index) {
        double now = Milliseconds();
        times[index] += now - last;
        last = now;
        cores.Stamp(index);
    };
    ModelOps ops(pool_, tcm_.get());
    // Each call completes before the other executor touches its TCM scratch.
    auto auxiliary = [&](int mode, const char* name, const HalfArray& input, const HalfArray* time = nullptr) {
        return action_.Auxiliary(pool_, tcm_.get(), name, input, time);
    };
    auto image = vision_.Run(pool_, tcm_.get(), pixels);
    stamp(0);
    record(image.first);
    record(image.second);
    auto embedding = embeddings_.Lookup(ids.data(), ids.size());
    size_t visual_index = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (visual[i]) std::copy_n(image.first.data() + (visual_index++) * 2048, 2048, embedding.data() + i * 2048);
    stamp(1);
    auto hidden = language_.Run(pool_, tcm_.get(), embedding, image.second, visual, positions);
    stamp(2);
    record(hidden);
    auto norm = ops.Encode(ops.Norm(ops.Decode(hidden), 2048, &vlln_gamma_, &vlln_beta_, 1e-5f, false));
    stamp(3);
    record(norm);
    auto vl = action_.VisualLanguage(pool_, tcm_.get(), norm);
    stamp(4);
    record(vl);
    auto kv = action_.CrossKeyValue(pool_, tcm_.get(), vl);
    stamp(5);
    auto sf = auxiliary(0, "state_encoder", state);
    stamp(6);
    record(sf);
    auto actions = noise;
    std::array<PackedAttentionKV, 16> packed_kv;
    for (size_t step = 0; step < 4; ++step) {
        auto af = auxiliary(1, "action_encoder", actions, &time_[step]);
        HalfArray sa(sf.size() + af.size());
        std::copy(sf.begin(), sf.end(), sa.begin());
        pool_.Run([&](size_t id) {
            const size_t begin = af.size() * id / pool_.Size(), end = af.size() * (id + 1) / pool_.Size();
            AddHalf(af.data() + begin, position_.data() + begin, sa.data() + sf.size() + begin, end - begin, false);
        });
        stamp(7);
        auto dit = action_.Denoise(pool_, tcm_.get(), sa, kv.first, kv.second, mod_[step], outmod_[step], visual,
            nullptr, &packed_kv);
        stamp(8);
        record(dit);
        auto velocity = auxiliary(2, "action_decoder", dit);
        stamp(9);
        record(velocity);
        pool_.Run([&](size_t id) {
            const size_t begin = actions.size() * id / pool_.Size(), end = actions.size() * (id + 1) / pool_.Size();
            AddHalf(actions.data() + begin, velocity.data() + 132 + begin, actions.data() + begin, end - begin, true);
        });
        stamp(10);
        record(actions);
    }
    times[11] = Milliseconds() - start;
    result.actions = std::move(actions);
    cores.Flush();
    return result;
}

} // namespace groot_k3
