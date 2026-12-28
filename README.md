# VLA 组件

## 1. 项目简介

`libvla` 为 SpacemiT K3 提供视觉语言动作模型（Vision-Language-Action，VLA）的 C++ 推理接口。
应用传入相机图像、任务指令和机器人状态，模型一次预测未来多步动作。应用负责选择执行哪些动作、何时更新观测。

| 模型 | 后端名称 | 图像输入 | 每次预测的输出 |
| --- | --- | --- | --- |
| GR00T N1.5（RoboCasa GR1） | `gr00t_n15_robocasa_gr1` | 头部相机，256 × 256 | 16 步，每步包含双臂、双手及腰部的 29 个关节目标 |
| GR00T N1.7（LocoManiLab G1） | `gr00t_n17` | 头部相机，320 × 240 | 64 步，每步包含供 SONIC v1.1 解码的身体动作编码及双手关节目标 |
| GR00T N1.7（LIBERO） | `gr00t_n17_libero` | 外部相机和腕部相机，各 256 × 256 | 16 步，每步包含末端位姿增量和夹爪开度 |
| π0（LIBERO） | `pi0_libero` | 外部相机和腕部相机，各 256 × 256 | 50 步，每步包含机械臂末端位姿增量和夹爪指令 |
| SmolVLA | `smolvla` | 按模型配置输入 1 至 3 路 RGB 图像 | 50 步，动作维度由模型决定 |
| MolmoAct2（LIBERO） | `molmoact2_libero` | 外部相机和腕部相机，各 256 × 256 | 10 步，每步包含机械臂末端位姿增量和夹爪指令 |

模型共用 [C++ 接口](include/vla_service.h) 和 [命令行示例](example/vla_predict.cpp)。推理在本地进程内完成。

## 2. 验证模型

### 2.1. 安装依赖

编译需要 CMake 3.16 及以上版本、C++17 编译器和 nlohmann/json。

```bash
sudo apt install build-essential cmake nlohmann-json3-dev
```

K3 上还需安装支持 IME2 的 SpacemiT 版 llama.cpp 及配套的 SPERT 运行库。
编译推理后端需要同一版本的 `mtmd-vla.h`、`libsmt-vla.a` 和 MTMD、llama、GGML 动态库。更换策略静态库后须重新链接 `libvla`。

### 2.2. 下载模型

在本仓库根目录按完整模型名下载，无需先编译，也不依赖仿真组件。例如：

```bash
bash scripts/download_model.sh SmolVLA-LIBERO
```

| 下载用名 | 缓存子目录 | 推理后端 |
|---|---|---|
| `SmolVLA-Base` | `smolvla_base/` | `smolvla` |
| `SmolVLA-LIBERO` | `smolvla_libero/` | `smolvla` |
| `SmolVLA-SO101` | `smolvla_so101/` | `smolvla` |
| `Pi0-LIBERO` | `pi0_libero/` | `pi0_libero` |
| `MolmoAct2-LIBERO` | `molmoact2_libero/` | `molmoact2_libero` |
| `GR00T-N1.5-RoboCasa-GR1` | `gr00t_n15_robocasa_gr1/` | `gr00t_n15_robocasa_gr1` |
| `GR00T-N1.7-LocoManiLab-G1` | `gr00t_n17/` | `gr00t_n17` |
| `GR00T-N1.7-LIBERO` | `gr00t_n17_libero/` | `gr00t_n17_libero` |

默认缓存为 `~/.cache/models/vla/`（设置了 `XDG_CACHE_HOME` 时替代 `~/.cache`）。可用 `VLA_CACHE_DIR` 指定其他绝对路径。
脚本用 `curl` 从 [模型归档](https://archive.spacemit.com/spacemit-ai/model_zoo/vla/) 下载，经 `md5sum` 校验后用 GNU tar 解出配对的 `model.gguf` 和 `mmproj.gguf`，不覆盖已有目录。请预留压缩包和权重同时存在的空间。

### 2.3. 编译与测试

在本仓库根目录执行：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
(cd build && ctest --output-on-failure)
```

- **K3（riscv64）**：默认查找系统安装的 llama.cpp。缺少上述头文件或库时，CMake 会列出缺失项并跳过全部推理后端。此时策略选择测试仍可运行，但 `LoadPolicy` 无法加载模型。补齐依赖后须重新配置并编译。
- **K3 自定义引擎**：配置时增加 `-DVLA_ENGINE_PREFIX=/path/to/prefix`，指定目录的 `include/` 和 `lib/` 中必须有完整依赖，否则配置失败。手动运行下方示例时，在命令前加 `LD_LIBRARY_PATH="$PWD/build:/path/to/prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`，避免误用其他安装目录的同名库。
- **K3 分散安装**：不设置 `VLA_ENGINE_PREFIX` 时，可用 `-DMTMD_INCLUDE=/path/to/include` 和 `-DVLA_LIB_smt-vla=/path/to/libsmt-vla.a` 等分别指定头文件目录和库文件。其余库按默认路径查找。设置 `VLA_ENGINE_PREFIX` 后仅查找该前缀，不混用单项配置。
- **PC（x86_64）**：可编译公共接口并运行策略选择测试。模型推理示例需要在 K3 上运行。

默认 CTest 只验证策略选择，不加载权重。K3 上可单独或同时启用以下回放。只需准备所选模型的双 GGUF、固定观测和参考动作，测试不会自动下载。

```text
<root>/
├── gr00t_n15_robocasa_gr1/{model.gguf,mmproj.gguf}
├── gr00t_n17_libero/{model.gguf,mmproj.gguf}
├── assets/vla/samples/gr00t_n15_robocasa_gr1/can-00/{observation.json,ego_view.rgb,noise.f16}
├── assets/vla/samples/gr00t_n17_libero/episode00_step0000/{observation.json,agent.rgb,wrist.rgb,noise.f16}
├── assets/golden/vla/gr00t_n15_robocasa_gr1/can-00.f32
└── assets/golden/vla/gr00t_n17_libero/episode00_step0000.f32
```

```bash
cmake -S . -B build -DVLA_GR00T_LIBERO_REPLAY_ROOT=/path/to/root
cmake --build build -j4
(cd build && ctest --output-on-failure)
```

上例启用 `vla_gr00t_libero_replay`（16 步 × 7 维）。要验证 RoboCasa GR1，改用或追加 `-DVLA_GR1_REPLAY_ROOT=/path/to/root`，启用 `vla_gr1_replay`（16 步、5 个动作字段）。每项回放加载策略两次，共预测四次，逐位比对每次输出。将对应的 CMake 路径设为空并重新配置即可关闭该项回放。

### 2.4. 运行示例

权重包不含观测样本。按[模型与观测格式](docs/models.md)单独准备与权重匹配的样本，将下方 `--input` 改为实际样本目录，以下示例任选一条：

```bash
models="${VLA_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/models/vla}"
GGML_SPACEMIT_BACKEND=1 ./build/vla_predict --backend gr00t_n15_robocasa_gr1 -m "$models/gr00t_n15_robocasa_gr1/model.gguf" --mmproj "$models/gr00t_n15_robocasa_gr1/mmproj.gguf" --input gr00t_n15_robocasa_gr1/sample --output out-gr1
./build/vla_predict --backend gr00t_n17 -m "$models/gr00t_n17/model.gguf" --mmproj "$models/gr00t_n17/mmproj.gguf" --input gr00t_n17/sample --output out-g1
GGML_SPACEMIT_BACKEND=1 ./build/vla_predict --backend gr00t_n17_libero -m "$models/gr00t_n17_libero/model.gguf" --mmproj "$models/gr00t_n17_libero/mmproj.gguf" --input gr00t_n17_libero/sample --output out-gr00t-libero
./build/vla_predict --backend pi0_libero -m "$models/pi0_libero/model.gguf" --mmproj "$models/pi0_libero/mmproj.gguf" --input pi0_libero/sample --output out-libero
GGML_SPACEMIT_BACKEND=1 ./build/vla_predict --backend smolvla -m "$models/smolvla_libero/model.gguf" --mmproj "$models/smolvla_libero/mmproj.gguf" --input smolvla_libero/sample --output out-smol
GGML_SPACEMIT_BACKEND=1 ./build/vla_predict --backend molmoact2_libero -m "$models/molmoact2_libero/model.gguf" --mmproj "$models/molmoact2_libero/mmproj.gguf" --input molmoact2_libero/sample --output out-molmo
```

输出目录须为新目录。每个样本生成一份 JSON 和一份 FP32 动作文件。可重复指定 `--input`；提供固定噪声后，加 `--benchmark` 对每组观测预热 4 次、计时 12 次，耗时只覆盖预测调用。

## 3. 应用开发

应用包含 `vla_service.h` 并链接 `vla`。通过 CMake 将本仓库作为子目录引入时：

```cmake
add_subdirectory(model-zoo-vla)
target_link_libraries(my_app PRIVATE vla)
```

以 π0 为例，应用启动时调用一次 `LoadPolicy`，收到新观测后复用同一个策略实例。
GR00T G1 的双手和身体动作分开返回，详见 [GR00T 调用示例](docs/models.md#gr00t-调用示例)。

```cpp
#include "vla_service.h"

std::unique_ptr<vla::Policy> LoadLibero(const std::string& model_dir) {
    vla::ModelConfig config;
    config.backend = "pi0_libero";
    config.assets = model_dir + "/model.gguf";
    config.auxiliary = model_dir + "/mmproj.gguf";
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
