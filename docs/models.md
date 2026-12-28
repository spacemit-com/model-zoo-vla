# 模型与观测格式

[运行示例](../README.md#24-运行示例)使用配对的两份 GGUF：`model.gguf` 含语言主干与词表，`mmproj.gguf` 含视觉、动作头和归一化参数。观测 `sample/` 可另行存放。

图像文件均为原始 RGB8 数据，无文件头，按行连续排列，每个像素依次存放 R、G、B 三个字节。
JSON 中的数值仅示意字段和维度。验证动作时，请使用同一时刻采集的图像和机器人状态。

## 1. GR00T N1.7

### LocoManiLab G1

#### 模型目录

```text
gr00t_n17/
├── model.gguf             # ModelConfig::assets
├── mmproj.gguf            # ModelConfig::auxiliary
└── sample/
    ├── observation.json
    ├── ego_view.rgb
    └── noise.f16          # 可选，固定推理噪声
```

#### 观测

头部相机 `ego_view` 的分辨率为 320 × 240，每帧 230,400 字节。
指令使用英文 ASCII。按模型的关节顺序填入各组关节位置，`projected_gravity` 是机身坐标系下的重力方向。
输入原始状态即可，引擎按 `mmproj.gguf` 中的范围归一化。

`sample/observation.json`：

```json
{
  "instruction": "open the fridge door in front of you",
  "state": {
    "left_leg": [0, 0, 0, 0, 0, 0],
    "right_leg": [0, 0, 0, 0, 0, 0],
    "waist": [0, 0, 0],
    "left_arm": [0, 0, 0, 0, 0, 0, 0],
    "right_arm": [0, 0, 0, 0, 0, 0, 0],
    "left_hand": [0, 0, 0, 0, 0, 0, 0],
    "right_hand": [0, 0, 0, 0, 0, 0, 0],
    "projected_gravity": [0, 0, -1]
  }
}
```

#### GR00T 调用示例

`model_dir` 是包含这两份 GGUF 的目录。
应用加载一次模型，随后将头部图像、指令和上述状态字段传给 `Predict`。

```cpp
#include "vla_service.h"

std::unique_ptr<vla::Policy> LoadGroot(const std::string& model_dir) {
    vla::ModelConfig config;
    config.backend = "gr00t_n17";
    config.assets = model_dir + "/model.gguf";
    config.auxiliary = model_dir + "/mmproj.gguf";
    return vla::LoadPolicy(config);
}

vla::ActionChunk PredictGroot(vla::Policy& policy, const std::string& instruction,
                              const std::vector<uint8_t>& head_rgb,
                              const std::map<std::string, std::vector<float>>& state) {
    vla::Observation obs;
    obs.instruction = instruction;
    obs.cameras["ego_view"] = {head_rgb.data(), head_rgb.size(), 320, 240};
    obs.state = state;
    return policy.Predict(obs);
}
```

#### 预测结果

`vla_predict` 重复指定 `--input` 可在一次加载后处理多组观测。
输出目录须为新目录，各观测目录的末级名称须互不相同。每个结果 JSON 包含步数 `steps`、
推理耗时列表 `predict_ms`（毫秒） 和以下 `fields`，每个字段按步展平成一维数组：

| 字段 | 形状 | 用途 |
| --- | --- | --- |
| `motion_token` | 64 × 64 | 每步 64 个值，交给 SONIC v1.1 解码为身体关节目标 |
| `left_hand_joints` | 64 × 7 | 左手关节目标 |
| `right_hand_joints` | 64 × 7 | 右手关节目标 |

身体与双手使用相同步号。SONIC 解码由调用方负责。

指定 `--benchmark` 时，每组观测必须提供 `noise.f16`（64 × 132 个 FP16 值）。
预热 4 次后保留 12 次正式计时。二进制输出按上表顺序连续存放三个字段，共 4,992 个 FP32 值。耗时仅覆盖 `Policy::Predict`。

### LIBERO

设置 `config.backend = "gr00t_n17_libero"`，加载配套的 `model.gguf`、`mmproj.gguf`。
图像和状态沿用下方 π0 LIBERO 的 `observation.json` 格式：两路 256 × 256 RGB（`agent`、`wrist`）及 `state.state` 的 8 个值（位置、轴角、两个夹爪关节）。
固定回放使用 `noise.f16`（40 × 132 个小端 FP16 数），JSON 顶层填写 `"noise_count": 5280`，不填 `noise_f32`。

4 轮去噪后从 40 步轨迹中返回前 16 步。`action` 为 16 × 7，依次为平移增量、旋转增量和夹爪值（1 表示打开，0 表示闭合）。
LIBERO 闭环评测默认执行前 8 步再获取新观测，夹爪控制指令为 `sign(0.5 - value)`。执行步数由评测端决定。

## 2. π0（LIBERO）

### 模型目录

```text
pi0_libero/
├── model.gguf             # ModelConfig::assets
├── mmproj.gguf            # ModelConfig::auxiliary
└── sample/
    ├── observation.json
    ├── agent.rgb
    └── wrist.rgb
```

按 [π0 调用示例](../README.md#3-应用开发)设置 `config.backend = "pi0_libero"`，
将 `config.assets` 和 `config.auxiliary` 分别指向主模型和对应的多模态文件。

### 观测

外部相机 `agent` 和腕部相机 `wrist` 各输入一帧 256 × 256 的图像，每帧 196,608 字节。
使用 LIBERO 的原始 `agentview_image` 和 `robot0_eye_in_hand_image` 时，先将两幅图像各旋转 180°。
8 维状态依次为末端位置（3）、轴角姿态（3）和夹爪关节位置（2）。

`sample/observation.json`：

```json
{
  "instruction": "pick up the black bowl and place it on the plate",
  "cameras": {
    "agent": {"file": "agent.rgb", "width": 256, "height": 256},
    "wrist": {"file": "wrist.rgb", "width": 256, "height": 256}
  },
  "state": {"state": [0, 0, 0, 0, 0, 0, 0, 0]},
  "output_field": "action"
}
```

如需固定噪声，在 JSON 顶层增加 `"noise_f32": "noise.f32"` 和 `"noise_count": 1600`，
并将 50 × 32 个 FP32 值写入同目录的 `noise.f32`。省略固定噪声时，策略每次预测都会生成新噪声。

### 预测结果

`--benchmark` 要求提供固定噪声，预热和计时次数与 GR00T 一致。程序将最后一轮的
`action` 字段写入新的二进制文件，每步依次为 3 个平移增量、3 个旋转增量和 1 个夹爪指令。
读取时按 50 行、每行 7 个 FP32 值解析。

## 3. SmolVLA

使用支持 SmolVLA 的 SpacemiT llama.cpp，在其根目录对同一个 LeRobot 检查点执行
`python convert_hf_to_gguf.py smolvla` 和 `python convert_hf_to_gguf.py smolvla --mmproj`。
首次转换需下载 SmolVLM2 分词器。微调模型使用自己的配置、权重和预处理、后处理统计文件。
将配套的 `model.gguf` 和 `mmproj.gguf` 交给 `config.assets` 和 `config.auxiliary`，
设置 `config.backend = "smolvla"`。应用调用方式同 π0。

示例 `smolvla/sample/observation.json`（Base 双相机）：

```json
{
  "instruction": "Pick up the cube and place it in the box.",
  "state": {"state": [0, 0, 0, 0, 0, 0]},
  "cameras": {
    "camera1": {"file": "top.rgb", "width": 640, "height": 480},
    "camera2": {"file": "wrist.rgb", "width": 640, "height": 480}
  }
}
```

同目录放置紧密排列的 RGB8 文件。相机键对应检查点配置中去掉 `observation.images.`
前缀的名称；只传实际存在的图像，按模型配置排序。引擎等比例缩放并补边至 512 × 512。
输入原始状态，输出 `action` 为 50 行 FP32。Base 状态和动作均为 6 维，LIBERO 为 8 和 7 维。
固定噪声回放使用与 π0 相同的 1600 个 FP32 值。Base 未匹配具体数据集的归一化统计时使用恒等变换，
不能将其原始输出直接作为实机控制指令。

## 4. MolmoAct2（LIBERO）

设置 `config.backend = "molmoact2_libero"`，将 `assets` 和 `auxiliary` 分别指向
同一次转换得到的 `molmoact2_libero/model.gguf` 和 `molmoact2_libero/mmproj.gguf`。
相机、图像方向、8 维状态及指令格式与上面的 π0 示例相同。

固定回放时，在 JSON 顶层设置 `"noise_f32": "noise.f32"` 和 `"noise_count": 320`，
并提供 10 × 32 个 FP32 值。不要复用 π0 的噪声文件。
模型执行 10 轮去噪，返回 `steps = 10`，`action` 按 10 行、每行 7 个 FP32 值解析，
动作通道顺序与 π0 相同。

## 5. GR00T N1.5（RoboCasa GR1）

后端名为 `gr00t_n15_robocasa_gr1`，使用 RoboCasa Tabletop 的 GR1 Arms & Waist 权重。
`ego_view.rgb` 对应环境的 `video.ego_view_bg_crop_pad_res256_freq20`（256 × 256）。
`observation.json` 中的 `instruction` 原样使用 `annotation.human.coarse_action`，保留
`unlocked_waist:` 前缀。将下列原始关节角填入 `state`，不要预先做正余弦变换。

| 字段（按二进制输出顺序） | 每步维度 |
| --- | ---: |
| `left_arm`、`right_arm` | 各 7 |
| `left_hand`、`right_hand` | 各 6 |
| `waist` | 3 |

预测返回同名字段，每个字段包含 16 步绝对关节目标。回放时使用 16 × 32 的
`noise.f16`。模型的填充维度不计入输出，不能将这些关节目标当作 G1 的动作编码。

```bash
./build/vla_predict --backend gr00t_n15_robocasa_gr1 -m model.gguf --mmproj mmproj.gguf --input sample --output out-gr1
```
