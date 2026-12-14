# 模型与观测格式

[运行示例](../README.md#23-准备模型并运行示例)使用针对 K3 打包的模型权重。每个模型需要完整的权重目录，
单独的 GGUF 文件只提供词表或词嵌入。下文的目录名与示例命令一致，`sample/` 可放在任意位置。

图像文件均为原始 RGB8 数据，无文件头，按行连续排列，每个像素依次存放 R、G、B 三个字节。
JSON 中的数值仅示意字段和维度。验证动作时，请使用同一时刻采集的图像和机器人状态。

## 1. GR00T N1.7（LocoManiLab G1）

### 模型目录

```text
gr00t_n17/
├── model/                 # ModelConfig::assets
│   ├── action_contract.json
│   ├── llm_libero_fused.gguf
│   ├── vit_fp8.weights.bin
│   ├── llm_fused/
│   ├── vl/
│   └── dit_i8self/
├── auxiliary/             # ModelConfig::auxiliary
│   ├── constants.bin
│   ├── state_encoder/
│   ├── action_encoder/
│   └── action_decoder/
└── sample/
    ├── observation.json
    ├── ego_view.rgb
    └── noise.f16          # 可选，固定推理噪声
```

### 观测

头部相机 `ego_view` 的分辨率为 320 × 240，每帧 230,400 字节。
指令使用英文 ASCII。按模型的关节顺序填入各组关节位置，`projected_gravity` 是机身坐标系下的重力方向。
输入原始状态即可，组件按 `action_contract.json` 中的范围归一化。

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

### GR00T 调用示例

`model_dir` 指向 `model/`，`auxiliary_dir` 指向 `auxiliary/`。
应用加载一次模型，随后将头部图像、指令和上述状态字段传给 `Predict`。

```cpp
#include "vla_service.h"

std::unique_ptr<vla::Policy> LoadGroot(const std::string& model_dir,
                                       const std::string& auxiliary_dir) {
    vla::ModelConfig config;
    config.backend = "gr00t_n17";
    config.assets = model_dir;
    config.auxiliary = auxiliary_dir;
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

### 预测结果

`vla_predict [--bench] MODEL_DIR AUX_DIR NEW_OUTPUT_DIR OBS_DIR...` 可在一次加载后处理多组观测。
输出目录须为新目录，各观测目录的末级名称须互不相同。每个结果 JSON 包含步数 `steps`、
推理耗时 `predict_ms` 和以下 `fields`，每个字段按步展平成一维数组：

| 字段 | 形状 | 用途 |
| --- | --- | --- |
| `motion_token` | 64 × 64 | 每步 64 个值，交给 SONIC v1.1 解码为身体关节目标 |
| `left_hand_joints` | 64 × 7 | 左手关节目标 |
| `right_hand_joints` | 64 × 7 | 右手关节目标 |

身体与双手使用相同步号。SONIC 解码由调用方负责。

指定 `--bench` 时，每组观测必须提供 `noise.f16`（64 × 132 个 FP16 值）。
编号 -4 至 -1 为预热，0 至 11 为正式计时。耗时仅覆盖 `Policy::Predict`。

## 2. π0（LIBERO）

### 模型目录

```text
pi0_libero/                # ModelConfig::assets
├── vocab.gguf
├── weights/               # 包含分层权重、language_model.embed_tokens.raw 和 norm_stats.f32
├── prefix/                # 包含有符号 INT4 权重和 signs-2048.f32
└── sample/
    ├── observation.json
    ├── agent.rgb
    └── wrist.rgb
```

按 [π0 调用示例](../README.md#3-应用开发)设置 `config.backend = "pi0_libero"`，
将 `config.assets` 指向包含 `vocab.gguf` 的目录，`config.auxiliary` 留空。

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

`vla_predict --backend pi0_libero MODEL_DIR OBS_DIR NEW_ACTION.f32 ROUNDS` 接受 1 至 100 轮预测。
日志中 `round=-1` 是预热，后续各轮的 `wall_ms` 为预测耗时。程序将最后一轮的
`action` 字段写入新的二进制文件，每步依次为 3 个平移增量、3 个旋转增量和 1 个夹爪指令。
读取时按 50 行、每行 7 个 FP32 值解析。
