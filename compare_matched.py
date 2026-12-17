"""Compare matched 5M MLM runs in bf16/ and fp8/ on a fixed validation panel."""

import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

import numpy as np

PERCENT = (0, 1, 2, *range(5, 101, 5))
STAGES = ("first", "second")
ENDPOINTS = ((0, 0), (185_117_567, 1_000_000), (925_208_106, 5_000_000))
BATCH = {"bf16": 147_456, "fp8": 147_456}
RECIPES = {"bf16": "bf16_compiled", "fp8": "te_slim"}
PANEL = ("protocol", "split", "seed", "mask_hash", "masked_by_protein")
MATCHED_KEYS = (
    "batch_hash",
    "init_hash",
    "pack",
    "source",
    "schedule",
    "group_length",
    "loss_version",
    "parent_step",
)
RESAMPLES = 2000
SEED = 451


def _check_header(curve, reference, arm, stage, offset):
    if any(curve[k] != reference[k] for k in PANEL):
        raise ValueError(f"{arm} stage {stage} has a different validation panel")
    sig = curve["signature"]
    if (
        sig["arm"] != "mlm"
        or sig["seed"] != 7
        or sig["batch"] != BATCH[arm]
        or sig["precision"] != arm
        or sig["recipe"] != RECIPES[arm]
        or sig["preset"] != reference["signature"]["preset"]
        or sig["stage"] != STAGES[stage]
        or sig["parent_step"] != offset
        or sig["tokens"] != ENDPOINTS[stage + 1][0]
        or not re.fullmatch("[0-9a-f]{64}", sig.get("batch_hash", ""))
        or not re.fullmatch("[0-9a-f]{64}", sig.get("init_hash", ""))
        or sig["init_hash"] != reference["signature"]["init_hash"]
        or len(curve["points"]) != len(PERCENT)
    ):
        raise ValueError(f"Unexpected {arm} stage {stage} settings or curve length")


def _check_match(curves, stage):
    a, b = (curve["signature"] for curve in curves)
    for key in MATCHED_KEYS:
        if key not in a or key not in b or a[key] != b[key]:
            raise ValueError(f"Mismatched {key} at {STAGES[stage]}")
    if not stage:
        left, right = (curve["points"][0] for curve in curves)
        if abs(left["masked_nll"] - right["masked_nll"]) > 1e-5 or not np.allclose(
            left["nll_by_protein"], right["nll_by_protein"], rtol=1e-4, atol=1e-3
        ):
            raise ValueError("Different initial validation scores")


def _check_point(point, previous, arm, stage, percent, target):
    here = tuple(point[k] for k in ("tokens", "proteins", "step"))
    tokens, proteins, step = here
    if (
        any(type(x) is not int for x in here)
        or not target <= tokens < target + BATCH[arm]
        or (percent == 0 and (tokens, proteins) != ENDPOINTS[stage])
        or (percent == 100 and (tokens, proteins) != ENDPOINTS[stage + 1])
        or (stage == 0 and percent == 0 and step != 0)
    ):
        raise ValueError(f"Unexpected {arm} exposure at stage {stage}, {percent}%")
    if previous is None:
        return
    old = tuple(previous[k] for k in ("tokens", "proteins", "step"))
    if percent == 0:
        if (
            here != old
            or abs(point["masked_nll"] - previous["masked_nll"]) > 1e-5
            or not np.allclose(
                point["nll_by_protein"],
                previous["nll_by_protein"],
                rtol=1e-4,
                atol=1e-3,
            )
        ):
            raise ValueError(f"{arm} restart did not reproduce its 1M checkpoint")
    elif any(x <= y for x, y in zip(here, old)):
        raise ValueError(f"{arm} training exposure must increase")


def _metrics(row, sums, counts, draws, denominators):
    # Values are sums over masked sites. Recompute the denominator in every
    # resample so that longer proteins retain their original site weighting.
    means = sums.sum(axis=1) / counts.sum()
    sampled = np.stack([v[draws].sum(axis=1) / denominators for v in sums])
    for name, value in zip(BATCH, means):
        row[name + "_nll"] = float(value)
        row[name + "_perplexity"] = float(np.exp(value))
    for name, observed, estimates in (
        ("fp8_minus_bf16", means, sampled),
        ("fp8_minus_bf16_perplexity", np.exp(means), np.exp(sampled)),
    ):
        low, high = np.quantile(estimates[1] - estimates[0], [0.025, 0.975])
        row[name] = float(observed[1] - observed[0])
        row[name + "_ci_low"] = float(low)
        row[name + "_ci_high"] = float(high)


def compare(root):
    """Write comparison/mlm.csv and comparison/mlm.json and return the summary."""
    root = Path(root)

    def read(folder):
        return json.loads((folder / "validation_curve.json").read_text())

    stages = [tuple(read(root / arm / name) for arm in BATCH) for name in STAGES]
    reference = stages[0][0]
    counts = np.asarray(reference["masked_by_protein"])
    if (
        (reference["protocol"], reference["split"], reference["seed"])
        != (1, "valid", 91)
        or not re.fullmatch("[0-9a-f]{64}", reference["mask_hash"])
        or counts.shape != (1302,)
        or counts.dtype.kind not in "iu"
        or np.any((counts < 1) | (counts > 512))
        or counts.sum() != 36136
    ):
        raise ValueError("Expected the pilot's 1,302-protein validation panel")
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(counts), size=(RESAMPLES, len(counts)))
    denominators = counts[draws].sum(axis=1)
    rows = []
    previous = {}
    for stage, curves in enumerate(stages):
        start, end = ENDPOINTS[stage][0], ENDPOINTS[stage + 1][0]
        for arm, curve in zip(BATCH, curves, strict=True):
            offset = previous[arm]["step"] if stage else 0
            _check_header(curve, reference, arm, stage, offset)
        _check_match(curves, stage)
        for percent, *points in zip(
            PERCENT, *(c["points"] for c in curves), strict=True
        ):
            target = start + ((end - start) * percent + 99) // 100
            row = {
                "stage": STAGES[stage],
                "target_percent": percent,
                "target_residues": target,
                "validation_proteins": len(counts),
                "masked_tokens": int(counts.sum()),
            }
            sums = np.asarray([p["nll_by_protein"] for p in points], dtype=np.float64)
            if (
                sums.shape != (len(BATCH), len(counts))
                or not np.isfinite(sums).all()
                or np.any(sums < 0)
                or not np.allclose(
                    sums.sum(axis=1) / counts.sum(),
                    [p["masked_nll"] for p in points],
                    rtol=1e-10,
                    atol=1e-12,
                )
            ):
                raise ValueError(
                    "Invalid validation losses or inconsistent site weighting"
                )
            if any(
                points[0][k] != points[1][k] for k in ("tokens", "proteins", "step")
            ):
                raise ValueError(f"Unmatched exposure at {STAGES[stage]}, {percent}%")
            for arm, point in zip(BATCH, points, strict=True):
                _check_point(point, previous.get(arm), arm, stage, percent, target)
                previous[arm] = point
                row[arm + "_training_residues"] = point["tokens"]
                row[arm + "_training_proteins"] = point["proteins"]
                row[arm + "_step"] = point["step"]
            if stage and percent == 0:
                continue  # Each continuation starts at its own 1M endpoint.
            _metrics(row, sums, counts, draws, denominators)
            rows.append(row)

    summary = {
        "points": len(rows),
        "initial": rows[0],
        "at_one_million": rows[len(PERCENT) - 1],
        "final": rows[-1],
        "training_seed": 7,
        "padded_batch_tokens": BATCH,
        "signatures": {
            name: {
                arm: curve["signature"]
                for arm, curve in zip(BATCH, curves, strict=True)
            }
            for name, curves in zip(STAGES, stages, strict=True)
        },
        "validation": {key: reference[key] for key in PANEL[:-1]},
        "units": "NLL in nats per masked residue. Perplexity equals exp(NLL).",
        "bootstrap": {
            "unit": "paired validation protein",
            "resamples": RESAMPLES,
            "seed": SEED,
            "interval": "pointwise 95% percentile",
            "conditional_on_training_seed": True,
        },
        "interpretation": (
            "Negative differences favour FP8. The arms have matching batch order, "
            "training exposure, update counts and validation masks. The contrast "
            "compares two training implementations, including their numerical "
            "precision and kernels. Intervals describe sampling variation over "
            "validation proteins at one training seed. An interval containing zero "
            "does not establish equivalence."
        ),
        "curves": rows,
    }
    dest = root / "comparison"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder)
        with (tmp / "mlm.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        (tmp / "mlm.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        for name in ("mlm.csv", "mlm.json"):
            (tmp / name).replace(dest / name)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    print(json.dumps(compare(parser.parse_args().root)["final"]), flush=True)
