# VLA 组件

## 1. 项目简介

`libvla` 为 SpacemiT K3 提供视觉语言动作模型（Vision-Language-Action，VLA）的 C++ 推理接口。
应用传入相机图像、任务指令和机器人状态，模型一次预测未来多步动作。应用负责选择执行哪些动作、何时更新观测。

| 模型 | 后端名称 | 图像输入 | 每次预测的输出 |
| --- | --- | --- | --- |
| GR00T N1.7（LocoManiLab G1） | `gr00t_n17` | 头部相机，320 × 240 | 64 步，每步包含供 SONIC v1.1 解码的身体动作编码及双手关节目标 |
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
编译需要同一版本的 `mtmd-vla.h`、`libsmt-vla.a` 和 MTMD、llama、GGML 动态库。更换策略静态库后须重新链接 `libvla`。

### 2.2. 编译与测试

在本仓库根目录执行：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
(cd build && ctest --output-on-failure)
```

- **K3（riscv64）**：编译三个推理后端。若 llama.cpp 安装在自定义目录，配置时增加 `-DVLA_ENGINE_PREFIX=/path/to/prefix`，该目录下应有 `include/` 和 `lib/`。运行时需确保动态库可被系统找到。
- **PC（x86_64）**：可编译公共接口并运行策略选择和 GR00T 数据处理测试。模型推理示例需要在 K3 上运行。

### 2.3. 准备模型并运行示例

每套模型由配对的 `model.gguf` 和 `mmproj.gguf` 组成。旧版目录需要先转换。按[模型与观测格式](docs/models.md)准备样本，以下示例任选一条：

```bash
./build/vla_predict --backend gr00t_n17 -m gr00t_n17/model.gguf --mmproj gr00t_n17/mmproj.gguf --input gr00t_n17/sample --output out-g1
./build/vla_predict --backend pi0_libero -m pi0_libero/model.gguf --mmproj pi0_libero/mmproj.gguf --input pi0_libero/sample --output out-libero
GGML_SPACEMIT_BACKEND=1 ./build/vla_predict --backend smolvla -m smolvla/model.gguf --mmproj smolvla/mmproj.gguf --input smolvla/sample --output out-smol
GGML_SPACEMIT_BACKEND=1 ./build/vla_predict --backend molmoact2_libero -m molmoact2_libero/model.gguf --mmproj molmoact2_libero/mmproj.gguf --input molmoact2_libero/sample --output out-molmo
```

输出目录须为新目录。每个样本生成一份 JSON 和一份 FP32 动作文件。可重复指定 `--input`；提供固定噪声后，加 `--benchmark` 对每组观测预热 4 次、计时 12 次，耗时只覆盖预测调用。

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
