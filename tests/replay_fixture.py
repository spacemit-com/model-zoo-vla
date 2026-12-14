"""Bridge archived NPZ test fixtures to vla_predict. Not part of the deployment."""

import argparse
import json
from pathlib import Path

import numpy as np


def prepare(reference, target, samples):
    with (reference / "manifest.json").open() as stream:
        prompts = {r["name"]: r["language"]["annotation.human.task_description"][0][0]
                   for r in json.load(stream)["records"]}
    target.mkdir()
    for name in samples:
        folder = target / name
        folder.mkdir()
        with np.load(reference / (name + ".npz"), allow_pickle=False) as data:
            image = data["raw_video_ego_view"][0, 0]
            noise = data["initial_actions"]
            if image.shape != (240, 320, 3) or image.dtype != np.uint8 or noise.size != 64 * 132:
                raise ValueError(f"Unexpected fixture layout: {name}")
            image.tofile(folder / "ego_view.rgb")
            noise.astype("<f2").tofile(folder / "noise.f16")
            state = {k.removeprefix("raw_state_"): data[k].reshape(-1).tolist()
                     for k in data.files if k.startswith("raw_state_")}
            (folder / "observation.json").write_text(json.dumps({"instruction": prompts[name], "state": state}))


def compare(oracle, output, samples):
    widths = {"motion_token": 64, "left_hand_joints": 7, "right_hand_joints": 7}
    for name in samples:
        actual = json.loads((output / (name + ".json")).read_text())
        if actual["steps"] != 64 or set(actual["fields"]) != set(widths):
            raise ValueError(f"Invalid action fields: {name}")
        with np.load(oracle / (name + ".npz"), allow_pickle=False) as expected:
            for field, width in widths.items():
                a = np.asarray(actual["fields"][field], np.float32)
                b = expected[field]
                if b.dtype != np.float32 or b.shape[-2:] != (64, width) or a.size != 64 * width:
                    raise ValueError(f"Invalid shape/dtype: {name}/{field}")
                if a.tobytes() != b.tobytes():
                    raise ValueError(f"Mismatch: {name}/{field}, max_abs={np.max(np.abs(a - b.reshape(-1)))}")
    print(f"PASS {len(samples)} observations, {len(samples) * len(widths)} bit-exact decoded arrays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "compare"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else compare)(args.source, args.target, args.samples)


if __name__ == "__main__":
    main()
