"""Paired bootstrap of experiment contrasts over the held-out representatives."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with (path / "proteins.csv").open() as f:
        rows = list(csv.DictReader(f))
    return json.loads((path / "summary.json").read_text()), rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("joint", type=Path)
    a = p.parse_args()
    base, b = read(a.baseline)
    joint, j = read(a.joint)
    if base.get("probe_distance_mode", "sampled") != joint.get("probe_distance_mode", "sampled"):
        raise ValueError("unmatched distance objective for frozen probes")
    if base.get("training_stream") != joint.get("training_stream"):
        raise ValueError("unmatched training stream")
    for key in ("training_loss_version", "mask_hash"):
        if base.get(key) != joint.get(key):
            raise ValueError(f"unmatched {key}")
    for key in ("seed", "split", "pack", "geom", "train_position", "probe_steps"):
        if base[key] != joint[key]:
            raise ValueError(f"unmatched {key}")
    if base["arm"] != "mlm" or joint["arm"] == "mlm":
        raise ValueError("specify baseline then comparison arm")
    _, residues, _, _, proteins = base["train_position"]
    print(
        json.dumps(
            dict(
                matched_training_protein_presentations=proteins, matched_training_residues=residues
            )
        )
    )
    if len(b) != len(j) or any(
        (x["row"], x["masked"], x["n"], x["tested_pairs"])
        != (y["row"], y["masked"], y["n"], y["tested_pairs"])
        for x, y in zip(b, j)
    ):
        raise ValueError("unmatched evaluation cases")
    rng = np.random.default_rng(2026)
    if ("cs219_accuracy" in b[0]) != ("cs219_accuracy" in j[0]):
        raise ValueError("unmatched CS219 probe configuration")
    metrics = ["contact_precision", "ss_accuracy", "nll_sum"]
    if "cs219_accuracy" in b[0]:
        metrics.append("cs219_accuracy")
    for metric in metrics:
        shared = [(x, y) for x, y in zip(b, j) if x[metric] and y[metric]]
        if not shared:
            print(f"{metric}: no jointly scorable proteins")
            continue
        diff = np.array([float(y[metric]) - float(x[metric]) for x, y in shared])
        weight = np.array([float(x["masked"]) if metric == "nll_sum" else 1.0 for x, _ in shared])
        estimates = []
        for _ in range(2000):
            k = rng.integers(len(diff), size=len(diff))
            estimates.append(diff[k].sum() / weight[k].sum())
        print(
            json.dumps(
                dict(
                    metric="masked_nll" if metric == "nll_sum" else metric,
                    **{joint["arm"] + "_minus_mlm": diff.sum() / weight.sum()},
                    n=len(diff),
                    ci95=np.quantile(estimates, [0.025, 0.975]).tolist(),
                )
            )
        )


if __name__ == "__main__":
    main()
