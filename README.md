# VLA 组件

## 1. 项目简介

`libvla` 为 SpacemiT K3 提供视觉语言动作模型（Vision-Language-Action，VLA）的 C++ 推理接口。
应用传入相机图像、任务指令和机器人状态，模型一次预测未来多步动作。应用负责选择执行哪些动作、何时更新观测。

| 模型 | 后端名称 | 图像输入 | 每次预测的输出 |
| --- | --- | --- | --- |
| GR00T N1.7（LocoManiLab G1） | `gr00t_n17` | 头部相机，320 × 240 | 64 步，每步包含供 SONIC v1.1 解码的身体动作编码及双手关节目标 |
| π0（LIBERO） | `pi0_libero` | 外部相机和腕部相机，各 256 × 256 | 50 步，每步包含机械臂末端位姿增量和夹爪指令 |

两个模型共用 [C++ 接口](include/vla_service.h) 和 [命令行示例](example/vla_predict.cpp)。推理在本地进程内完成。

## 2. 验证模型

### 2.1. 安装依赖

编译需要 CMake 3.16 及以上版本、C++17 编译器和 nlohmann/json。

```bash
sudo apt install build-essential cmake nlohmann-json3-dev
```

K3 上还需安装支持 IME2 的 SpacemiT 版 llama.cpp 及配套的 SPERT 运行库。
编译时需要同一版本的 `llama.h`、`ggml-spacemit/packed/` 开发头文件，以及
`libllama`、`libggml-base` 和 `libggml-spacemit`。π0 需要其中的有符号 INT4 和多查询注意力算子。

### 2.2. 编译与测试

在本仓库根目录执行：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
(cd build && ctest --output-on-failure)
```

- **K3（riscv64）**：编译两个推理后端。若 llama.cpp 安装在自定义目录，配置时增加 `-DVLA_ENGINE_PREFIX=/path/to/prefix`，该目录下应有 `include/` 和 `lib/`。运行时需确保动态库可被系统找到。
- **PC（x86_64）**：可编译公共接口并运行 GR00T 数据处理单元测试。模型推理示例需要在 K3 上运行。

### 2.3. 准备模型并运行示例

模型权重和示例观测需另行准备。请按[模型与观测格式](docs/models.md)放好对应的 K3 模型包和一组输入。
以下命令假设模型与观测放在 `~/.cache/models/vla/` 下，可替换为实际路径。

```bash
root="$HOME/.cache/models/vla"
out=$(mktemp -d)

# GR00T N1.7：输出每组观测对应的动作和推理耗时
./build/vla_predict "$root/gr00t_n17/model" "$root/gr00t_n17/auxiliary" \
    "$out/gr00t" "$root/gr00t_n17/sample"

# π0：预热一次，重复预测 10 次，保存最后一次的动作
./build/vla_predict --backend pi0_libero "$root/pi0_libero" \
    "$root/pi0_libero/sample" "$out/action.f32" 10
```

两条命令可按模型任选一条。GR00T 输出 `$out/gr00t/sample.json`，其中 `steps` 为 64；
π0 输出 `$out/action.f32`，包含 50 × 7 个 FP32 值，共 1,400 字节。

## 3. 应用开发

应用包含 `vla_service.h` 并链接 `vla`。通过 CMake 将本仓库作为子目录引入时：

```cmake
add_subdirectory(model-zoo-vla)
target_link_libraries(my_app PRIVATE vla)
```

以 π0 为例，应用启动时调用一次 `LoadPolicy`，收到新观测后复用同一个策略实例。
GR00T 的双手和身体动作分开返回，详见 [GR00T 调用示例](docs/models.md#gr00t-调用示例)。

```cpp
#include "vla_service.h"

std::unique_ptr<vla::Policy> LoadLibero(const std::string& model_dir) {
    vla::ModelConfig config;
    config.backend = "pi0_libero";
    config.assets = model_dir;
    return vla::LoadPolicy(config);
}

vla::ActionChunk PredictLibero(vla::Policy& policy, const std::string& instruction,
                               const std::vector<uint8_t>& agent_rgb,
                               const std::vector<uint8_t>& wrist_rgb,
                               const std::vector<float>& state) {
    vla::Observation obs;
    obs.instruction = instruction;
    obs.cameras["agent"] = {agent_rgb.data(), agent_rgb.size(), 256, 256};
    obs.cameras["wrist"] = {wrist_rgb.data(), wrist_rgb.size(), 256, 256};
    obs.state["state"] = state;
    return policy.Predict(obs);
}
```

- `Predict` 同步返回。对同一个策略实例请串行调用，调用期间保持 RGB8 图像缓冲区有效。
- `ActionChunk::steps` 是预测步数。各输出字段按步连续排列，例如 π0 第 `t` 步的 7 个值从 `chunk.fields.at("action").data() + 7 * t` 开始，步号从 0 起算。
- 模型加载失败、观测格式错误或推理失败时，接口抛出异常。
