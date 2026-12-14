/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file policy.cpp
 * @brief Resident pi0 LIBERO batch-one policy using the ggml SpaceMIT packed kernels.
 */
#include <ggml-spacemit/packed/half.h>
#include <ggml-spacemit/packed/model_ops.h>
#include <ggml-spacemit/packed/profile.h>
#include <ggml-spacemit/packed/vector_io.h>
#include <llama.h>
#include <ggml-spacemit.h>
#include "vla_service.h"
#include "pi0_policy.h"
#include <random>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>  // NOLINT(build/c++17): libvla requires C++17.
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vla {
namespace {
namespace sp = spacemit_packed;
namespace fs = std::filesystem;
using H = sp::HalfArray;
using F = sp::FloatArray;
using Q = sp::QuantizedRows;
template <class T>
auto Read(const fs::path& p, size_t count) {
    std::vector<T> v(count);
    std::ifstream f(p, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(v.data()), count * sizeof(T)) || f.peek() != EOF)
        throw std::runtime_error("invalid tensor file: " + p.string());
    return v;
}

struct Input {
    std::vector<uint8_t> first, second;
    F state, noise;
    std::vector<int32_t> ids;
};

struct Network {
    explicit Network(const fs::path& root, const fs::path& prefix)
        : dir(root),
        tcm(true),
        pool(8),
        ops(pool, &tcm),
        embedding(root / "language_model.embed_tokens.raw", std::ios::binary),
        lut(65536), silu(65536) {
        if (!sp::HasIme() || !embedding)
            throw std::runtime_error("require IME build and token embedding");
        for (size_t i = 0; i < lut.size(); ++i) {
            float x = sp::HalfToFloat(i);
            float gelu = x;
            if (x < -10) gelu = 0;
            else if (x <= 10) gelu = .5f * x * (1 + std::tanh(.7978845608f * (x + .044715f * x * x * x)));
            lut[i] = sp::FloatToHalf(gelu);
            silu[i] = sp::FloatToHalf(x / (1.f + std::exp(-x)));
        }
        for (size_t step = 0; step < time_embeddings.size(); ++step) {
            auto& tm = time_embeddings[step];
            tm.resize(1024);
            for (int j = 0; j < 512; ++j) {
                float phase = (1.f - step * .1f) * 6.28318530718f / (.004f * std::pow(1000.f, j / 511.f));
                tm[j] = sp::FloatToHalf(std::sin(phase));
                tm[512 + j] = sp::FloatToHalf(std::cos(phase));
            }
        }
        s4_dir = prefix;
        auto signs = Read<float>(prefix / "signs-2048.f32", 2048);
        if (!std::all_of(signs.begin(), signs.end(), [](float x) { return x == 1 || x == -1; }))
            throw std::invalid_argument("invalid signed rotation");
        s4_signs = std::move(signs);
        stats = Read<float>(dir / "norm_stats.f32", 30);
    }
    fs::path dir;
    struct S4Weight { sp::PackedI8 data; F scales; size_t block; H bias; };
    fs::path s4_dir;
    std::map<std::string, S4Weight> s4_weights;
    F s4_signs;
    sp::Tcm tcm;
    sp::WorkerPool pool;
    sp::ModelOps ops;
    sp::GatedLookupWorkspace gated_buffers;
    std::ifstream embedding;
    std::map<std::string, sp::LinearWeight> weights;
    std::map<std::string, F> params;
    H lut, silu, pos;
    std::array<H, 10> time_embeddings;
    F stats, co, si;
    std::array<H, 18> pk, pv;
    std::array<sp::MultiQueryPrefixCache, 18> prefix_cache;
    sp::LinearWeight& W(const std::string& name) {
        auto it = weights.find(name);
        if (it == weights.end())
            it = weights.emplace(name, sp::LinearWeight::Load((dir / (name + ".bin")).string())).first;
        return it->second;
    }
    F& Param(const std::string& key, size_t dim, bool offset = false) {
        auto it = params.find(key);
        if (it == params.end()) {
            F data = Read<float>(dir / (key + ".raw"), dim);
            if (offset)
                for (float& x : data)
                    x += 1;
            it = params.emplace(key, std::move(data)).first;
        }
        return it->second;
    }
    H Linear(const H& x, const std::string& key) {
        auto& w = W(key);
        return ops.LinearQuantized(ops.QuantizeHalf(x, w.Depth()), w);
    }
    H Norm(const H& x, const std::string& key, size_t width, bool rms) {
        auto& gamma = Param(key, width, rms);
        auto* beta = rms ? nullptr : &Param(key + ".bias", width);
        return ops.Encode(ops.Norm(ops.Decode(x), width, &gamma, beta, 1e-6f, rms));
    }
    Q NormPacked(const H& x, const std::string& key, size_t width, bool rms) {
        auto& gamma = Param(key, width, rms);
        return ops.QuantizeNormalizedHalf(x, width, gamma, rms ? nullptr : &Param(key + ".bias", width), 1e-6f, rms);
    }
    H FfnPacked(const Q& q, const std::string& key, const H* residual) {
        auto& gate = W(key + ".gate_proj");
        auto& up = W(key + ".up_proj");
        auto& down = W(key + ".down_proj");
        return ops.LinearQuantized(ops.GatedLookupQuantized(q, gate, up, lut.data(), &gated_buffers), down, residual);
    }
    S4Weight& Four(const std::string& name, size_t n, size_t k) {
        auto it = s4_weights.find(name);
        if (it != s4_weights.end()) return it->second;
        const auto& root = s4_dir;
        sp::BinaryReader rd((root / (name + ".s4")).string());
        auto info = rd.Read<uint32_t>(4);
        const size_t extent = info[3] & 0x7fffffffu;
        const bool striped = (info[3] >> 31) != 0;
        if (info[0] != 0x3453504b || info[1] != n || info[2] != k ||
            (striped ? (extent != 4 && extent != 8) : extent < 32) || (extent & (extent - 1)) || k % extent)
            throw std::runtime_error("invalid signed-four tensor: " + name);
        S4Weight w{{n, k / 2, 32, rd.Read<int8_t>(n * k / 2)}, rd.Read<float>(n), info[3], {}};
        rd.End();
        return s4_weights.emplace(name, std::move(w)).first->second;
    }
    void FourLinear(const Q& q, const S4Weight& w, const H* residual, H* out) {
        out->resize(q.packed.rows * w.data.rows);
        sp::QuantizedOutput target{q.scales.data(), w.scales.data(), w.bias.empty() ? nullptr : w.bias.data(),
            residual ? residual->data() : nullptr, out->data(), nullptr, true};
        sp::GemmI4Quantized(pool, tcm, q.packed, w.data, target);
    }
    H PrefixFfn(const H& x, const std::string& layer) {
        auto& g = Four(layer + "mlp.gate_proj", 16384, 2048);
        auto& u = Four(layer + "mlp.up_proj", 16384, 2048);
        if (g.block != u.block) throw std::runtime_error("incompatible projection rotations");
        auto q = ops.QuantizeRotatedNormS4(x, Param(layer + "post_attention_layernorm", 2048, true),
            nullptr, s4_signs, g.block, 1e-6f, true);
        FourLinear(q, g, nullptr, &gated_buffers.gate);
        FourLinear(q, u, nullptr, &gated_buffers.up);
        auto inner = ops.QuantizeGatedHalf(gated_buffers.gate, gated_buffers.up, 16384, lut.data());
        return ops.LinearQuantized(inner, W(layer + "mlp.down_proj"), &x);
    }
    H ImageEmbedding(const std::vector<uint8_t>& pixels) {
        // Bilinear align_corners=false; flatten patches in original conv [C,14,14] order.
        F patch(256 * 588);
        for (size_t y = 0; y < 224; ++y) {
            float fy = (y + .5f) * 256 / 224 - .5f;
            int y0 = int(fy);
            for (size_t x = 0; x < 224; ++x) {
                float fx = (x + .5f) * 256 / 224 - .5f;
                int x0 = int(fx);
                for (int c = 0; c < 3; ++c) {
                    auto pixel = [&](int i, int j) { return float(pixels[(i * 256 + j) * 3 + c]) / 255; };
                    float a = pixel(y0, x0) + (fx - x0) * (pixel(y0, x0 + 1) - pixel(y0, x0));
                    float b = pixel(y0 + 1, x0) + (fx - x0) * (pixel(y0 + 1, x0 + 1) - pixel(y0 + 1, x0));
                    size_t at = ((y / 14) * 16 + x / 14) * 588 + c * 196 + y % 14 * 14 + x % 14;
                    patch[at] = 2 * (a + (fy - y0) * (b - a)) - 1;
                }
            }
        }
        const std::string v = "vision_model.";
        auto h = Linear(ops.Encode(patch), v + "embeddings.patch_embedding");
        if (pos.empty())
            pos = Read<sp::Half>(dir / (v + "embeddings.position_embedding.raw"), 256 * 1152);
        sp::AddHalf(h.data(), pos.data(), h.data(), h.size(), false);
        return h;
    }
    H VisionTower(H h) {
        const std::string v = "vision_model.";
        sp::AttentionOptions att;
        att.query_heads = att.kv_heads = 16;
        att.head_width = 72;
        for (int i = 0; i < 27; ++i) {
            std::string l = v + "encoder.layers." + std::to_string(i) + ".";
            auto n = NormPacked(h, l + "layer_norm1", 1152, false);
            auto q = ops.LinearQuantized(n, W(l + "self_attn.q_proj"));
            auto k = ops.LinearQuantized(n, W(l + "self_attn.k_proj"));
            auto value = ops.LinearQuantized(n, W(l + "self_attn.v_proj"));
            auto ctx = sp::AttentionHalf(pool, &tcm, q, k, value, 256, 256, att);
            h = ops.LinearQuantized(ops.QuantizeHalf(ctx, 1152), W(l + "self_attn.out_proj"), &h);
            auto up = ops.LinearQuantized(NormPacked(h, l + "layer_norm2", 1152, false), W(l + "mlp.fc1"));
            auto inner = ops.QuantizeHalf(up, 4304, false, nullptr, nullptr, nullptr, nullptr, 1e-6f, lut.data());
            h = ops.LinearQuantized(inner, W(l + "mlp.fc2"), &h);
        }
        return ops.LinearQuantized(NormPacked(h, v + "post_layernorm", 1152, false), W("projector.linear"));
    }
    H Images(const Input& in) {
        auto first = VisionTower(ImageEmbedding(in.first));
        auto second = VisionTower(ImageEmbedding(in.second));
        first.insert(first.end(), second.begin(), second.end());
        return first;
    }
    void Rotary(H* x, size_t heads, size_t offset) {
        size_t rows = x->size() / (heads * 256);
        if (co.size() < (offset + rows) * 256) {
            size_t prev = co.size() / 256;
            co.resize((offset + rows) * 256);
            si.resize(co.size());
            for (size_t r = prev; r < offset + rows; ++r)
                for (size_t j = 0; j < 256; ++j) {
                    float rad = r / std::pow(10000.f, (j % 128) / 128.f);
                    co[r * 256 + j] = std::cos(rad);
                    si[r * 256 + j] = std::sin(rad);
                }
        }
        pool.Run([&](size_t id) {
            for (size_t r = id; r < rows; r += pool.Size())
                for (size_t h = 0; h < heads; ++h) {
                    auto* a = x->data() + (r * heads + h) * 256;
                    sp::HalfRotary(a, a, co.data() + (offset + r) * 256, si.data() + (offset + r) * 256, 256);
                }
        });
    }
    H Decoder(H h, bool prefix, size_t prefix_rows) {
        const size_t width = prefix ? 2048 : 1024;
        for (int i = 0; i < 18; ++i) {
            std::string l = (prefix ? "language_model.layers." : "gemma_expert.layers.") + std::to_string(i) + ".";
            auto n = NormPacked(h, l + "input_layernorm", width, true);
            auto& kw = W(l + "self_attn.k_proj");
            auto& vw = W(l + "self_attn.v_proj");
            auto k = ops.LinearQuantized(n, kw);
            auto v = ops.LinearQuantized(n, vw);
            Rotary(&k, 1, prefix ? 0 : prefix_rows);
            if (prefix) {
                pk[i] = k;
                pv[i] = v;
                prefix_cache[i].Invalidate();
                if (i == 17)
                    break;  // Only K/V from the final prefix layer feed the expert.
            } else {
                auto append_suffix = [prefix_rows](H* buffer, const H& suffix) {
                    size_t offset = prefix_rows * 256;
                    buffer->resize(offset + suffix.size());
                    std::copy(suffix.begin(), suffix.end(), buffer->begin() + offset);
                };
                append_suffix(&pk[i], k);
                append_suffix(&pv[i], v);
            }
            auto q = ops.LinearQuantized(n, W(l + "self_attn.q_proj"));
            Rotary(&q, 8, prefix ? 0 : prefix_rows);
            auto ctx = prefix ? sp::MultiQueryAttentionHalf(pool, tcm, q, k, v, 8, 256) :
                sp::MultiQueryAttentionHalfCached(pool, tcm, q, pk[i], pv[i], 8, 256, prefix_rows + 1,
                    prefix_rows, &prefix_cache[i]);
            h = ops.LinearQuantized(ops.QuantizeHalf(ctx, 2048), W(l + "self_attn.o_proj"), &h);
            h = prefix ? PrefixFfn(h, l) :
                FfnPacked(NormPacked(h, l + "post_attention_layernorm", width, true), l + "mlp", &h);
        }
        return prefix ? H{} : Norm(h, "gemma_expert.norm", 1024, true);
    }
    F Predict(const Input& in) {
        auto prefix = Images(in);
        for (size_t i = 0; i < in.ids.size(); ++i) {
            if (in.ids[i] < 0 || in.ids[i] >= 257152)
                throw std::invalid_argument("token id");
            H word(2048);
            embedding.seekg(in.ids[i] * 4096);
            if (!embedding.read(reinterpret_cast<char*>(word.data()), 4096))
                throw std::runtime_error("embedding read");
            sp::MultiplyHalf(word.data(), word.data(), std::sqrt(2048.f), 2048);
            prefix.insert(prefix.end(), word.begin(), word.end());
        }
        size_t n = prefix.size() / 2048;
        Decoder(std::move(prefix), true, 0);
        F state(32, 0.f);
        for (size_t j = 0; j < 8; ++j)
            state[j] = (in.state[j] - stats[j]) / (stats[8 + j] + 1e-8f);
        H state_emb = Linear(ops.Encode(state), "state_proj");
        F xt = in.noise;
        for (int step = 0; step < 10; ++step) {
            auto a = Linear(ops.Encode(xt), "action_in_proj");
            const auto& tm = time_embeddings[step];
            H both(50 * 2048);
            for (int r = 0; r < 50; ++r) {
                std::copy_n(a.data() + r * 1024, 1024, both.data() + r * 2048);
                std::copy(tm.begin(), tm.end(), both.data() + r * 2048 + 1024);
            }
            auto mid = Linear(both, "action_time_mlp_in");
            sp::ApplyHalfLookup(pool, &tcm, &mid, silu.data());
            auto suffix = Linear(mid, "action_time_mlp_out");
            suffix.insert(suffix.begin(), state_emb.begin(), state_emb.end());
            auto dec = Decoder(std::move(suffix), false, n);
            H actions(dec.begin() + 1024, dec.end());
            auto velocity = Linear(actions, "action_out_proj");
            for (size_t i = 0; i < xt.size(); ++i)
                xt[i] -= .1f * sp::HalfToFloat(velocity[i]);
        }
        F out(50 * 7);
        for (int r = 0; r < 50; ++r)
            for (int j = 0; j < 7; ++j)
                out[r * 7 + j] = xt[r * 32 + j] * stats[23 + j] + stats[16 + j];
        return out;
    }
};
using Vocab = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

Vocab LoadVocab(const fs::path& root) {
    auto params = llama_model_default_params();
    params.vocab_only = true;
    Vocab v(llama_model_load_from_file((root / "vocab.gguf").c_str(), params), llama_model_free);
    if (!v) throw std::runtime_error("cannot load pi0 vocab.gguf");
    return v;
}

class Pi0 final : public FloatNoisePolicy {
public:
    explicit Pi0(const ModelConfig& c)
        : vocab_(LoadVocab(c.assets)), network_(fs::path(c.assets) / "weights", fs::path(c.assets) / "prefix"),
        rng_(c.noise_seed) {}

    ActionChunk Predict(const Observation& obs, const std::vector<uint16_t>& noise) override {
        std::vector<float> fixed;
        for (auto x : noise) fixed.push_back(sp::HalfToFloat(x));
        return PredictWithFloatNoise(obs, fixed);
    }

    ActionChunk PredictWithFloatNoise(const Observation& obs, const std::vector<float>& noise) override {
        Input in;
        auto camera = [&](const char* name) {
            const auto& c = obs.cameras.at(name);
            if (!c.data || c.width != 256 || c.height != 256 || c.bytes != 256 * 256 * 3)
                throw std::invalid_argument("pi0 expects two 256x256 RGB8 cameras");
            return std::vector<uint8_t>(c.data, c.data + c.bytes);
        };
        in.first = camera("agent");
        in.second = camera("wrist");
        in.state = obs.state.at("state");
        if (in.state.size() != 8 || !Finite(in.state)) throw std::invalid_argument("pi0 expects eight finite state values");
        if (obs.instruction.empty() || obs.instruction.size() > 8192)
            throw std::invalid_argument("expected a nonempty task instruction of at most 8192 bytes");
        if (obs.instruction != instruction_) {
            auto text = obs.instruction + "\n";
            std::vector<int32_t> ids(text.size() + 8);
            auto n = llama_tokenize(llama_model_get_vocab(vocab_.get()), text.data(), text.size(),
                                    ids.data(), ids.size(), true, true);
            if (n < 1 || size_t(n) > ids.size()) throw std::runtime_error("pi0 tokenization failed");
            ids.resize(std::min(n, 48));
            ids_ = std::move(ids);
            instruction_ = obs.instruction;
        }
        in.ids = ids_;
        if (noise.empty()) {
            std::normal_distribution<float> normal(0, 1);
            in.noise.resize(50 * 32);
            for (auto& x : in.noise) x = normal(rng_);
        } else {
            if (noise.size() != 50 * 32 || !Finite(noise)) throw std::invalid_argument("invalid pi0 FP32 noise");
            in.noise = noise;
        }
        auto actions = network_.Predict(in);
        if (!Finite(actions)) throw std::runtime_error("nonfinite pi0 action");
        ActionChunk chunk;
        chunk.steps = 50;
        chunk.fields["action"].assign(actions.begin(), actions.end());
        return chunk;
    }

private:
    template <class T> static bool Finite(const T& x) {
        return std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); });
    }
    Vocab vocab_;
    Network network_;
    std::mt19937 rng_;
    std::string instruction_;
    std::vector<int32_t> ids_;
};
}  // namespace

std::unique_ptr<Policy> LoadPi0Libero(const ModelConfig& c) {
    if (!ggml_spacemit_has_packed_ime2()) throw std::runtime_error("pi0 requires K3 IME2");
    return std::make_unique<Pi0>(c);
}
}  // namespace vla
