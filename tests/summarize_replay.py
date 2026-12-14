"""Audit four interleaved vla_predict runs against decoded, fixed-noise references."""

import argparse
import csv
import json
import math
import struct
from pathlib import Path
from statistics import mean


def fields(row):
    widths = {"motion_token": 64, "left_hand_joints": 7, "right_hand_joints": 7}
    if row["steps"] != 64 or row["fields"].keys() != widths.keys():
        raise ValueError("Unexpected action fields or horizon")
    return {k: struct.pack(f"<{64*w}f", *row["fields"][k]) for k, w in widths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="previously validated sampleNNN.json files")
    parser.add_argument("output", type=Path, help="new TSV path")
    parser.add_argument("runs", nargs=4, type=Path, metavar="RUN", help="A1 B1 B2 A2 in measurement order")
    parser.add_argument("--samples", nargs="+", required=True)
    args = parser.parse_args()
    rows, measured = [], {"A": [], "B": []}
    for arm, run in zip("ABBA", args.runs):
        for sample in args.samples:
            expected = fields(json.loads((args.reference / f"{sample}.json").read_text()))
            for iteration in range(-4, 12):
                row = json.loads((run / f"{sample}.{iteration}.json").read_text())
                if fields(row) != expected:
                    raise ValueError(f"Action mismatch: {run.name}/{sample}/{iteration}")
                latency = row["predict_ms"]
                if not (math.isfinite(latency) and latency > 0):
                    raise ValueError(f"Invalid latency: {latency}")
                rows.append((arm, run.name, sample, iteration, latency))
                if iteration >= 0:
                    measured[arm].append(latency)
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("arm", "run", "sample", "iteration", "predict_ms"))
        writer.writerows(rows)
    for arm, values in measured.items():
        values.sort()
        idx = .95 * (len(values) - 1)
        p95 = values[int(idx)] + (values[math.ceil(idx)] - values[int(idx)]) * (idx % 1)
        print(f"{arm}: n={len(values)} mean={mean(values):.3f} ms P95={p95:.3f} ms")
    print(f"PASS {len(rows)} predictions including warmup; {3*len(rows)} bit-exact decoded arrays")


if __name__ == "__main__":
    main()
