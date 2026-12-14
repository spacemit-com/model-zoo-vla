/**
 * Copyright (c) 2026 SpaceMIT
 * SPDX-License-Identifier: MIT
 * @file vision.cpp
 * @brief Independent image graph using explicit INT8 execution scales and FP16 attention.
 */
#include "vision.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>

#include <ggml-spacemit/packed/half.h>
#include <ggml-spacemit/packed/profile.h>
#include <ggml-spacemit/packed/vector_io.h>

namespace groot_k3 {
using namespace spacemit_packed;  // NOLINT(build/namespaces): local to this translation unit.
namespace {

class VisionWeights {
public:
    explicit VisionWeights(const std::string& path) : stream_(path, std::ios::binary | std::ios::ate) {
        if (!stream_) throw std::runtime_error("Cannot open vision weights");
        uint64_t total = stream_.tellg();
        stream_.seekg(0);
        struct Header {
            char magic[8];
            uint32_t version, count;
            char reserved[48];
        } header{};
        static_assert(sizeof(Header) == 64);
        stream_.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!stream_ || std::memcmp(header.magic, "VITK3V01", 8) || header.version != 1 || header.count > 2048)
            throw std::runtime_error("Vision container header");
        for (size_t i = 0; i < header.count; ++i) {
            struct Entry {
                char name[96];
                uint64_t offset, bytes;
                char reserved[16];
            } entry{};
            static_assert(sizeof(Entry) == 128);
            stream_.read(reinterpret_cast<char*>(&entry), sizeof(entry));
            if (!stream_ || !std::memchr(entry.name, 0, 96) || entry.offset < 64 + 128 * header.count ||
                entry.offset > total || entry.bytes > total - entry.offset || table_.count(entry.name))
                throw std::runtime_error("Vision container entry");
            table_[entry.name] = {entry.offset, entry.bytes};
        }
    }
    template <class T>
    std::vector<T> Get(const std::string& name, size_t count) {
        auto it = table_.find(name);
        if (it == table_.end() || it->second.second != count * sizeof(T))
            throw std::runtime_error("Vision tensor shape: " + name);
        std::vector<T> result(count);
        stream_.seekg(it->second.first);
        stream_.read(reinterpret_cast<char*>(result.data()), count * sizeof(T));
        if (!stream_) throw std::runtime_error("Vision tensor truncated: " + name);
        return result;
    }
    FloatArray Floats(const std::string& name, size_t count) {
        auto half = Get<Half>(name, count);
        FloatArray result(count);
        for (size_t i = 0; i < count; ++i) result[i] = HalfToFloat(half[i]);
        return result;
    }
    LinearWeight Linear(const std::string& prefix, size_t index, size_t n, size_t k) {
        std::string stem = prefix + "w" + std::to_string(index);
        LinearWeight result;
        result.i8 = {n, k, 32, Get<int8_t>(stem + ".i8", n * k)};
        result.scales = Get<float>(stem + ".scale", n);
        result.bias = Get<Half>(prefix + "b" + std::to_string(index) + ".f16", n);
        result.round_before_bias = false;
        return result;
    }

private:
    std::ifstream stream_;
    std::map<std::string, std::pair<uint64_t, uint64_t>> table_;
};

void AddHalf(WorkerPool& pool, HalfArray* x, const HalfArray& residual) {
    if (x->size() != residual.size()) throw std::invalid_argument("Vision residual shape");
    pool.Run([&](size_t id) {
        FloatArray a(1024), b(1024);
        for (size_t offset = id * 1024; offset < x->size(); offset += pool.Size() * 1024) {
            size_t count = std::min(size_t(1024), x->size() - offset);
            DecodeHalf(x->data() + offset, a.data(), count);
            DecodeHalf(residual.data() + offset, b.data(), count);
            AddFloat(a.data(), b.data(), a.data(), count);
            EncodeHalf(a.data(), x->data() + offset, count);
        }
    });
}

const Half* VisionGeluTable() {
    static const std::vector<Half> lookup = [] {
        std::vector<Half> table(65536);
        for (size_t i = 0; i < table.size(); ++i) table[i] = GeluVisionHalf(i);
        return table;
    }();
    return lookup.data();
}

void VisionActivation(WorkerPool& pool, Tcm* tcm, HalfArray* values) {
    ProfileEvent profile("vision_activation", values->size());
    ApplyHalfLookup(pool, tcm, values, VisionGeluTable());
}

bool FastAffine(const WorkerPool& pool, Tcm* tcm, size_t rows, size_t depth, size_t columns) {
    return tcm && pool.Size() == 8 && rows == 64 && depth == 4096 &&
        (columns == 4096 || columns == 2048) && tcm->Capacity() >= 64 * 256 * sizeof(int32_t) + (64 + 32) * 2048;
}

HalfArray AffineLinear(
    WorkerPool& pool, Tcm* tcm, const HalfArray& input, const LinearWeight& weight, const std::vector<int32_t>& sums,
    bool activate = false) {
    size_t depth = weight.Depth(), columns = weight.Rows(), rows = input.size() / depth;
    ProfileEvent profile("vision_affine", rows, columns, depth);
    auto packed = EmptyI8Pack(rows, depth, 16);
    FloatArray scales(rows);
    std::vector<int> zero(rows);
    // Four image-feature taps each project 64 rows twice. Both layers share this geometry.
    const bool fast = FastAffine(pool, tcm, rows, depth, columns);
    if (fast) {
        const auto* table = activate ? VisionGeluTable() : nullptr;
        pool.Run([&](size_t id) {
            const size_t first = id * 8;
            auto* base = tcm->Data(pool.TcmBlock(id));
            auto* pack = reinterpret_cast<int8_t*>(base);
            auto* row = reinterpret_cast<float*>(pack + 8 * depth);
            auto* h = reinterpret_cast<Half*>(row + depth);
            auto* local_table = h + depth;
            if (table) CopyBytes(local_table, table, 65536 * sizeof(Half));
            for (size_t r = first; r < first + 8; ++r) {
                const auto* source = input.data() + r * depth;
                if (activate) {
                    CopyBytes(h, source, depth * sizeof(Half));
                    HalfLookup(h, local_table, depth);
                    source = h;
                }
                DecodeHalf(source, row, depth);
                float lo, hi;
                AffineRange(row, depth, &lo, &hi);
                scales[r] = hi != lo ? (hi - lo) / 255 : 1;
                zero[r] = static_cast<int>(std::nearbyint(lo * (1 / scales[r]))) + 128;
                QuantizeRow(row, nullptr, depth, pack, r - first, &scales[r], scales[r], zero[r], true, 8);
            }
            CopyStripes128(packed.data.data() + (first / 16) * 16 * depth + (first % 16) * 16,
                pack, depth / 16, 256);
        });
    } else {
        pool.Run([&](size_t id) {
            FloatArray row(depth);
            for (size_t r = id; r < rows; r += pool.Size()) {
                DecodeHalf(input.data() + r * depth, row.data(), depth);
                auto bounds = std::minmax_element(row.begin(), row.end());
                float lo = std::min(0.0f, *bounds.first), hi = std::max(0.0f, *bounds.second);
                scales[r] = hi != lo ? (hi - lo) / 255 : 1;
                zero[r] = static_cast<int>(std::nearbyint(lo * (1 / scales[r]))) + 128;
                QuantizeRow(row.data(), nullptr, depth, packed.data.data(), r, &scales[r], scales[r], zero[r], true);
            }
        });
    }
    if (fast) {
        // Keep the integer dot products in TCM through zero-point correction and rounding.
        constexpr size_t kc = 2048, nc = 256;
        HalfArray output(rows * columns);
        pool.Run([&](size_t id) {
            auto* acc = reinterpret_cast<int32_t*>(tcm->Data(pool.TcmBlock(id)));
            auto* ap = reinterpret_cast<int8_t*>(acc + rows * nc);
            auto* bp = ap + rows * kc;
            for (size_t n = id * (columns / 8); n < (id + 1) * (columns / 8); n += nc) {
                for (size_t k = 0; k < depth; k += kc) {
                    for (size_t m = 0; m < rows; m += 16)
                        CopyBytes(ap + m * kc, packed.data.data() + m * depth + 16 * k, 16 * kc);
                    for (size_t j = 0; j < nc; j += 32) {
                        size_t c = (j + id * 32) % nc;
                        StageWeight(bp, weight.i8.data.data() + (n + c) * depth + 32 * k, 32 * kc);
                        for (size_t m = 0; m < rows; m += 16)
                            TileI8Accumulate(ap + m * kc, bp, kc / 16, acc + m * nc + c, nc, k != 0);
                    }
                }
                auto* sum = reinterpret_cast<int32_t*>(bp);
                auto* col = reinterpret_cast<float*>(sum + nc);
                auto* bias = reinterpret_cast<Half*>(col + nc);
                CopyBytes(sum, sums.data() + n, nc * sizeof(int32_t));
                CopyBytes(col, weight.scales.data() + n, nc * sizeof(float));
                CopyBytes(bias, weight.bias.data() + n, nc * sizeof(Half));
                for (size_t r = 0; r < rows; ++r) {
                    CorrectAffine(acc + r * nc, sum, zero[r], nc);
                    FinishInteger(acc + r * nc, col, scales[r], bias, nullptr,
                        output.data() + r * columns + n, nullptr, nc, false);
                }
            }
        });
        return output;
    }
    std::vector<int32_t> accumulator(rows * columns);
    GemmI8Parallel(pool, tcm, packed, weight.i8, accumulator.data());
    HalfArray output(rows * columns);
    pool.Run([&](size_t id) {
        FloatArray row(columns), bias(columns);
        DecodeHalf(weight.bias.data(), bias.data(), columns);
        for (size_t r = id; r < rows; r += pool.Size()) {
            auto* acc = accumulator.data() + r * columns;
            for (size_t c = 0; c < columns; ++c) acc[c] += zero[r] * sums[c];
            ScaleInteger(acc, weight.scales.data(), scales[r], row.data(), columns);
            AddFloat(row.data(), bias.data(), row.data(), columns);
            EncodeHalf(row.data(), output.data() + r * columns, columns);
        }
    });
    return output;
}

HalfArray OnlineDown(WorkerPool& pool, Tcm* tcm, const HalfArray& hidden, const std::array<PackedI8, 4>& weights,
    const FloatArray& weight_scales, const HalfArray& bias, float base_scale, const HalfArray& residual) {
    constexpr size_t rows = 256, width = 1024;
    ProfileEvent profile("vision_online_down", rows, width, 4096);
    std::array<PackedI8, 4> packed;
    for (auto& p : packed) p = EmptyI8Pack(rows, width, 16);
    FloatArray scales(rows);
    std::vector<uint8_t> shifts(4 * rows);
    pool.Run([&](size_t id) {
        FloatArray row_storage(tcm ? 0 : width);
        std::vector<int8_t> packed_storage(tcm ? 0 : 16 * width);
        auto* row = tcm ? reinterpret_cast<float*>(tcm->Data(pool.TcmBlock(id))) : row_storage.data();
        auto* p = tcm ? reinterpret_cast<int8_t*>(row + width) : packed_storage.data();
        for (size_t first = id * 16; first < rows; first += pool.Size() * 16) {
            std::array<int, 16> exponents;
            exponents.fill(-16);
            for (size_t tile = 0; tile < 4; ++tile) {
                for (size_t r = first; r < first + 16; ++r) {
                    DecodeHalf(hidden.data() + r * 4096 + tile * width, row, width);
                    float maximum = AbsoluteMaximum(row, width);
                    int exponent = -16;
                    if (maximum > 0) {
                        int e;
                        float fraction = std::frexp(maximum / (127 * base_scale), &e);
                        exponent = e - (fraction == .5f);
                    }
                    exponent = std::max(exponent, exponents[r - first]);
                    shifts[tile * rows + r] = std::min(31, exponent - exponents[r - first]);
                    exponents[r - first] = exponent;
                    scales[r] = std::ldexp(base_scale, exponent);
                    QuantizeRow(row, nullptr, width, p, r - first, &scales[r], scales[r]);
                }
                CopyBytes(packed[tile].data.data() + first * width, p, 16 * width);
            }
        }
    });
    HalfArray output(rows * width);
    QuantizedOutput sink;
    sink.row_scales = scales.data();
    sink.column_scales = weight_scales.data();
    sink.bias = bias.data();
    sink.half = output.data();
    sink.round_before_bias = false;
    sink.residual = residual.data();
    GemmI8Sequence(pool, tcm, packed.data(), weights.data(), 4, shifts.data(), sink);
    return output;
}

}  // namespace

VisionModel::VisionModel(const std::string& path) {
    VisionWeights reader(path);
    auto head = reader.Get<Half>("head/weight.f16", 1024 * 1536);
    head_.f16 = {1024, 1536, 32, std::move(head)};
    head_.bias = reader.Get<Half>("head/bias.f16", 1024);
    head_.round_before_bias = false;
    position_ = reader.Get<Half>("head/position.f16", 256 * 1024);
    cosine_ = reader.Get<float>("rope/cos.f32", 256 * 64);
    sine_ = reader.Get<float>("rope/sin.f32", 256 * 64);
    for (size_t i = 0; i < 24; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "blocks/%02zu/", i);
        std::string prefix(name);
        Block block;
        const size_t ns[] = {3072, 1024, 4096};
        for (size_t j = 0; j < 3; ++j) block.projections[j] = reader.Linear(prefix, j, ns[j], 1024);
        auto down = reader.Linear(prefix, 3, 1024, 4096);
        block.down_scales = std::move(down.scales);
        block.down_bias = std::move(down.bias);
        for (size_t j = 0; j < 4; ++j) {
            auto& tile = block.down_tiles[j];
            tile = {1024, 1024, 32, std::vector<int8_t>(1024 * 1024)};
            for (size_t n = 0; n < 1024; n += 32)
                std::copy_n(down.i8.data.data() + n * 4096 + j * 1024 * 32, 32 * 1024, tile.data.data() + n * 1024);
            block.norms[j] =
                reader.Floats(prefix + "ln" + std::to_string(j / 2 + 1) + (j % 2 ? "_bias.f16" : "_weight.f16"), 1024);
        }
        block.execution_scale = reader.Get<float>(prefix + "scales.f32", 8)[7];
        if (!(block.execution_scale > 0)) throw std::runtime_error("Vision execution scale");
        blocks_.push_back(std::move(block));
    }
    for (size_t i = 0; i < 4; ++i) {
        auto& tail = tails_[i];
        std::string prefix = "tail/" + std::to_string(i) + "/";
        size_t width = i == 3 ? 1024 : 4096;
        tail.gamma = reader.Floats(prefix + "norm_weight.f16", width);
        tail.beta = reader.Floats(prefix + "norm_bias.f16", width);
        for (size_t j = 0; j < 2; ++j) {
            size_t n = j ? 2048 : 4096;
            tail.weights[j] = reader.Linear(prefix, j, n, 4096);
            tail.sums[j] = reader.Get<int32_t>(prefix + "w" + std::to_string(j) + ".sum", n);
        }
    }
}

HalfArray VisionModel::ChannelFFN(WorkerPool& pool, Tcm& tcm, const HalfArray& input, const Block& block) const {
    // Each group computes 128 image positions. Its four workers own disjoint output channels.
    constexpr size_t lanes = 4;
    constexpr size_t width = 1024, rows = 32 * lanes, shard = width / lanes, tile = 128;
    constexpr size_t scratch = rows * shard * (sizeof(int32_t) + sizeof(Half)) + width * tile +
        16 * width + 16 * tile * sizeof(int32_t) + (sizeof(float) + sizeof(Half)) * tile;
    if (pool.Size() != 8 || scratch > tcm.Capacity()) throw std::runtime_error("Vision channel geometry");
    struct alignas(128) Gate {
        std::atomic<unsigned> arrivals{0}, generation{0};
    };
    std::array<Gate, 8 / lanes> gates;
    alignas(128) float peaks[8][rows];
    alignas(128) float input_scale[256], scale[256];
    alignas(128) int exponent[256], shift[256];
    ScratchArray<int8_t> normalized(256 * width), activation(256 * width);
    HalfArray output(input.size());
    pool.Run([&](size_t id) {
        const size_t group = id / lanes, lane = id % lanes, first = group * rows, col = lane * shard;
        auto* base = tcm.Data(pool.TcmBlock(id));
        auto* acc = reinterpret_cast<int32_t*>(base);
        auto* h = reinterpret_cast<Half*>(acc + rows * shard);
        auto* weight = reinterpret_cast<int8_t*>(h + rows * shard);
        auto* panel = weight + width * tile;
        auto* partial = reinterpret_cast<int32_t*>(panel + 16 * width);
        auto* coeff = reinterpret_cast<float*>(partial + 16 * tile);
        auto* bias = reinterpret_cast<Half*>(coeff + tile);
        auto* work = reinterpret_cast<float*>(weight);
        auto* gamma = work + width;
        auto* beta = gamma + width;
        auto* converted = reinterpret_cast<Half*>(beta + width);
        CopyBytes(gamma, block.norms[2].data(), width * sizeof(float));
        CopyBytes(beta, block.norms[3].data(), width * sizeof(float));
        // Publish packed activations and per-row quantization scales within this group only.
        unsigned phase = 0;
        auto wait = [&] {
            ++phase;
            auto& g = gates[group];
            if (g.arrivals.fetch_add(1, std::memory_order_acq_rel) + 1 == lanes) {
                g.arrivals.store(0, std::memory_order_relaxed);
                g.generation.store(phase, std::memory_order_release);
            } else {
                while (g.generation.load(std::memory_order_acquire) < phase) {}
            }
        };
        for (size_t m = id * 32; m < (id + 1) * 32; m += 16) {
            for (size_t i = 0; i < 16; ++i) {
                size_t r = m + i;
                DecodeHalf(input.data() + r * width, work, width);
                NormRow(work, work, width, gamma, beta, 1e-6f, false);
                EncodeHalf(work, converted, width);
                DecodeHalf(converted, work, width);
                QuantizeRow(work, nullptr, width, panel, i, input_scale + r);
                exponent[r] = -16;
            }
            CopyBytes(normalized.data() + m * width, panel, 16 * width);
        }
        wait();
        const auto& up = block.projections[2];
        for (size_t chunk = 0; chunk < 4; ++chunk) {
            for (size_t j = 0; j < shard; j += tile) {
                const size_t n = chunk * width + col + j;
                StageWeight(weight, up.i8.data.data() + n * width, tile * width);
                CopyBytes(coeff, up.scales.data() + n, tile * sizeof(float));
                CopyBytes(bias, up.bias.data() + n, tile * sizeof(Half));
                for (size_t m = 0; m < rows; m += 16) {
                    CopyBytes(panel, normalized.data() + (first + m) * width, 16 * width);
                    for (size_t c = 0; c < tile; c += 32)
                        TileI8Accumulate(panel, weight + c * width, width / 16, partial + c, tile, false);
                    for (size_t i = 0; i < 16; ++i)
                        FinishInteger(partial + i * tile, coeff, input_scale[first + m + i], bias, nullptr,
                                    h + (m + i) * shard + j, nullptr, tile, false);
                }
            }
            for (size_t r = 0; r < rows; ++r) peaks[id][r] = VisionGeluPeak(h + r * shard, shard);
            wait();
            for (size_t r = lane * 32; r < (lane + 1) * 32; ++r) {
                float maxval = 0;
                for (size_t l = 0; l < lanes; ++l) maxval = std::max(maxval, peaks[group * lanes + l][r]);
                int e = -16;
                if (maxval > 0) {
                    const float fraction = std::frexp(maxval / (127 * block.execution_scale), &e);
                    e -= fraction == .5f;
                }
                size_t g = first + r;
                e = std::max(e, exponent[g]);
                shift[g] = std::min(31, e - exponent[g]);
                scale[g] = std::ldexp(block.execution_scale, e);
                exponent[g] = e;
            }
            wait();
            for (size_t m = 0; m < rows; m += 16) {
                for (size_t i = 0; i < 16; ++i) {
                    size_t r = m + i, g = first + r;
                    if (chunk && shift[g]) RoundShiftInteger(acc + r * shard, shard, shift[g]);
                    PackHalfShard(h + r * shard, shard, scale[g], panel, i);
                }
                CopyBytes(activation.data() + (first + m) * width + 16 * col, panel, 16 * shard);
            }
            wait();
            for (size_t j = 0; j < shard; j += tile) {
                StageWeight(weight, block.down_tiles[chunk].data.data() + (col + j) * width, tile * width);
                for (size_t m = 0; m < rows; m += 16) {
                    CopyBytes(panel, activation.data() + (first + m) * width, 16 * width);
                    for (size_t c = 0; c < tile; c += 32)
                        TileI8Accumulate(panel, weight + c * width, width / 16, acc + m * shard + j + c, shard, chunk != 0);
                }
            }
        }
        for (size_t j = 0; j < shard; j += tile) {
            CopyBytes(coeff, block.down_scales.data() + col + j, tile * sizeof(float));
            CopyBytes(bias, block.down_bias.data() + col + j, tile * sizeof(Half));
            for (size_t r = 0; r < rows; ++r) {
                size_t dst = (first + r) * width + col + j;
                FinishInteger(acc + r * shard + j, coeff, scale[first + r], bias, input.data() + dst,
                            output.data() + dst, nullptr, tile, false);
            }
        }
    });
    return output;
}

HalfArray VisionModel::FeedForward(WorkerPool& pool, Tcm& tcm, const HalfArray& input, const Block& block) const {
    ProfileEvent profile("vision_fused_ffn", 256, 1024, 4096);
    if (pool.Size() == 8) return ChannelFFN(pool, tcm, input, block);
    constexpr size_t rows = 32, width = 1024, nc = 512;
    HalfArray output(input.size());
    const auto& up = block.projections[2];
    pool.Run([&](size_t id) {
        auto* base = tcm.Data(pool.TcmBlock(id));
        auto* normalized = reinterpret_cast<int8_t*>(base);
        auto* activation = normalized + rows * width;
        auto* weight = activation + rows * width;
        auto* accumulated = reinterpret_cast<int32_t*>(weight + 32 * width);
        auto* row_matrix = accumulated + rows * width;
        auto* hidden = reinterpret_cast<Half*>(row_matrix + rows * nc);
        auto* row = reinterpret_cast<float*>(hidden + rows * width);
        auto* gamma = row + width;
        auto* beta = gamma + width;
        auto* scales = beta + width;
        auto* bias = reinterpret_cast<Half*>(scales + width);
        if (reinterpret_cast<uint8_t*>(bias + width) - base > static_cast<ptrdiff_t>(tcm.Capacity()))
            throw std::invalid_argument("Fused vision FFN TCM capacity");
        CopyBytes(gamma, block.norms[2].data(), width * sizeof(float));
        CopyBytes(beta, block.norms[3].data(), width * sizeof(float));
        for (size_t first = id * rows; first < 256; first += pool.Size() * rows) {
            float input_scale[rows], final_scale[rows];
            std::array<int, rows> exponents;
            exponents.fill(-16);
            for (size_t r = 0; r < rows; ++r) {
                DecodeHalf(input.data() + (first + r) * width, row, width);
                NormRow(row, row, width, gamma, beta, 1e-6f, false);
                EncodeHalf(row, hidden, width);
                DecodeHalf(hidden, row, width);
                QuantizeRow(row, nullptr, width, normalized, r, input_scale + r);
            }
            for (size_t chunk = 0; chunk < 4; ++chunk) {
                size_t offset = chunk * width;
                CopyBytes(scales, up.scales.data() + offset, width * sizeof(float));
                CopyBytes(bias, up.bias.data() + offset, width * sizeof(Half));
                for (size_t first_c = 0; first_c < width; first_c += nc) {
                    for (size_t c = 0; c < nc; c += 32) {
                        CopyBytes(weight, up.i8.data.data() + (offset + first_c + c) * width, 32 * width);
                        for (size_t m = 0; m < rows; m += 16)
                            TileI8Accumulate(normalized + m * width, weight, width / 16,
                                row_matrix + m * nc + c, nc, false);
                    }
                    for (size_t r = 0; r < rows; ++r)
                        FinishInteger(row_matrix + r * nc, scales + first_c, input_scale[r], bias + first_c, nullptr,
                            hidden + r * width + first_c, nullptr, nc, false);
                }
                for (size_t r = 0; r < rows; ++r) {
                    float maximum = VisionGeluPeak(hidden + r * width, width);
                    int exponent = -16;
                    if (maximum > 0) {
                        int e;
                        float fraction = std::frexp(maximum / (127 * block.execution_scale), &e);
                        exponent = e - (fraction == .5f);
                    }
                    exponent = std::max(exponent, exponents[r]);
                    if (chunk && exponent > exponents[r])
                        RoundShiftInteger(accumulated + r * width, width, std::min(31, exponent - exponents[r]));
                    exponents[r] = exponent;
                    final_scale[r] = std::ldexp(block.execution_scale, exponent);
                    PackHalfShard(hidden + r * width, width, final_scale[r], activation + (r / 16) * 16 * width, r % 16);
                }
                for (size_t c = 0; c < width; c += 32) {
                    CopyBytes(weight, block.down_tiles[chunk].data.data() + c * width, 32 * width);
                    for (size_t m = 0; m < rows; m += 16) {
                        TileI8Accumulate(
                            activation + m * width, weight, width / 16, accumulated + m * width + c, width, chunk != 0);
                    }
                }
            }
            CopyBytes(scales, block.down_scales.data(), width * sizeof(float));
            CopyBytes(bias, block.down_bias.data(), width * sizeof(Half));
            for (size_t r = 0; r < rows; ++r)
                FinishInteger(accumulated + r * width, scales, final_scale[r], bias, input.data() + (first + r) * width,
                    output.data() + (first + r) * width, nullptr, width, false);
        }
    });
    return output;
}

std::pair<HalfArray, HalfArray> VisionModel::Run(
    WorkerPool& pool, Tcm* tcm, const HalfArray& pixels, std::vector<HalfArray>* trace) const {
    ProfileEvent profile("vision_total", 256);
    if (pixels.size() != 256 * 1536) throw std::invalid_argument("Vision patch tensor shape");
    ModelOps ops(pool, tcm);
    auto hidden = ops.LinearHalf(pixels, head_);
    AddHalf(pool, &hidden, position_);
    if (trace) trace->push_back(hidden);
    std::array<HalfArray, 4> saved;
    for (size_t i = 0; i < 24; ++i) {
        const auto& block = blocks_[i];
        auto normalized =
            ops.QuantizeHalf(hidden, 1024, true, nullptr, nullptr, &block.norms[0], &block.norms[1], 1e-6f);
        auto qkv = ops.LinearQuantized(normalized, block.projections[0]);
        auto context = ProjectedVisionAttention(pool, tcm, qkv, cosine_, sine_);
        hidden = ops.LinearHalf(context, block.projections[1], &hidden);
        if (tcm) {
            hidden = FeedForward(pool, *tcm, hidden, block);
        } else {
            normalized =
                ops.QuantizeHalf(hidden, 1024, true, nullptr, nullptr, &block.norms[2], &block.norms[3], 1e-6f);
            auto ff = ops.LinearQuantized(normalized, block.projections[2]);
            VisionActivation(pool, tcm, &ff);
            hidden = OnlineDown(
                pool, tcm, ff, block.down_tiles, block.down_scales, block.down_bias, block.execution_scale, hidden);
        }
        if (i == 5 || i == 11 || i == 17) saved[(i - 5) / 6] = hidden;
        if (trace) trace->push_back(hidden);
    }
    saved[3] = std::move(hidden);
    std::pair<HalfArray, HalfArray> output{HalfArray(64 * 2048), HalfArray(3 * 64 * 2048)};
    for (size_t i = 0; i < 4; ++i) {
        const auto& tail = tails_[i];
        auto normalized = ops.NormHalf(saved[i], tail.gamma.size(), &tail.gamma, &tail.beta, 1e-6f);
        auto ff = AffineLinear(pool, tcm, normalized, tail.weights[0], tail.sums[0]);
        const bool fuse = FastAffine(pool, tcm, ff.size() / tail.weights[1].Depth(),
            tail.weights[1].Depth(), tail.weights[1].Rows());
        if (!fuse) VisionActivation(pool, tcm, &ff);
        auto merged = AffineLinear(pool, tcm, ff, tail.weights[1], tail.sums[1], fuse);
        if (i == 3)
            output.first.swap(merged);
        else
            std::copy(merged.begin(), merged.end(), output.second.begin() + i * 64 * 2048);
    }
    return output;
}

}  // namespace groot_k3
