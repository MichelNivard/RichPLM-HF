"""Compare complete, paired validation curves on CPU. Usage: python hf_compare.py /work/runs"""

import argparse
import csv
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from protocol import CURRENT_VERSIONS, PROFILE_VERSION

# validation.py imports torch. Mirror its protocol 1 schedule without loading the model.
PERCENT = (0, 1, 2, *range(5, 101, 5))
BOOTSTRAP_SEED = 451
RESAMPLES = 2000


def check_inputs(plan, mlm, joint):
    for key in ("protocol", "split", "seed", "mask_hash", "masked_by_protein"):
        if mlm[key] != joint[key]:
            raise ValueError(f"unmatched validation {key}")
    if (mlm["protocol"], mlm["split"], mlm["seed"]) != (1, "valid", 91):
        raise ValueError("unexpected fixed-mask validation protocol")
    if any(
        not re.fullmatch("[0-9a-f]{64}", h)
        for h in (mlm["mask_hash"], plan["pack"], plan["geo"])
    ):
        raise ValueError("invalid mask, cohort or geometry hash")
    counts = np.asarray(mlm["masked_by_protein"])
    if (
        counts.ndim != 1
        or not counts.size
        or counts.dtype.kind not in "iu"
        or np.any((counts < 1) | (counts > 512))
    ):
        raise ValueError("invalid masked counts")
    if any(
        type(plan[k]) is not int or plan[k] <= 0
        for k in ("batch", "rows", "tokens", "optimizer_updates")
    ):
        raise ValueError("invalid plan size")
    if (
        plan["loss_version"] not in CURRENT_VERSIONS
        or plan["gpus"] != 1
        or type(plan["compile"]) is not bool
        or plan.get("compile_mode") != ("blocks" if plan["compile"] else None)
    ):
        raise ValueError("expected a supported single-GPU eager or block-compiled training plan")
    signatures = []
    for arm, curve in (("mlm", mlm), ("joint", joint)):
        sig = curve["signature"].copy()
        mode = sig.pop("distance_mode", None)
        if sig.pop("arm") != arm or mode != ("full" if arm == "joint" else None):
            raise ValueError(f"unexpected {arm} objective")
        for key in ("pack", "geo", "loss_version", "tokens", "batch"):
            if sig[key] != plan[key]:
                raise ValueError(f"{arm} {key} disagrees with plan")
        if (
            sig["seed"] != 7
            or sig.get("world_size", 1) != plan["gpus"]
            or sig.get("compile", False) != plan["compile"]
            or sig.get("compile_mode") != plan.get("compile_mode")
            or not sig["preset"]
            or sig["pairs"] < 1
        ):
            raise ValueError(f"unexpected {arm} training settings")
        signatures.append(sig)
        if len(curve["points"]) != len(PERCENT):
            raise ValueError(
                f"expected all {len(PERCENT)} validation measurements for {arm}"
            )
    if signatures[0] != signatures[1]:
        raise ValueError("training signatures disagree")
    return signatures[0], counts


def compare(plan, mlm, joint):
    signature, counts = check_inputs(plan, mlm, joint)
    # Match allocation_report.read_curves: sample whole, paired proteins and pool
    # their selected residues, preserving the same resamples at every exposure.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ix = rng.integers(len(counts), size=(RESAMPLES, len(counts)))
    weights = counts[ix].sum(1)
    masked = int(counts.sum())
    final = (plan["optimizer_updates"], plan["tokens"], plan["rows"])
    previous = (-1, -1, -1)
    rows = []
    for percent, left, right in zip(
        PERCENT, mlm["points"], joint["points"], strict=True
    ):
        positions = [
            tuple(p[k] for k in ("step", "tokens", "proteins")) for p in (left, right)
        ]
        step, tokens, proteins = positions[0]
        if positions[0] != positions[1] or any(
            type(x) is not int or x <= y for x, y in zip(positions[0], previous)
        ):
            raise ValueError(f"unmatched or nonincreasing exposure at {percent}%")
        previous = positions[0]
        target = (plan["tokens"] * percent + 99) // 100
        if not target <= tokens < target + plan["batch"]:
            raise ValueError(f"incorrect validation exposure at {percent}%")
        if percent == 0 and (previous != (0, 0, 0) or left != right):
            raise ValueError(
                "expected identical validation losses before the first update"
            )
        if percent == 100 and previous != final:
            raise ValueError("final step, residues or proteins disagree with plan")
        loss = np.array([p["nll_by_protein"] for p in (left, right)], dtype=float)
        if (
            loss.shape != (2, len(counts))
            or not np.isfinite(loss).all()
            or np.any(loss < 0)
        ):
            raise ValueError(f"invalid per-protein losses at {percent}%")
        means = loss.sum(1) / masked
        if not np.allclose(
            means, [left["masked_nll"], right["masked_nll"]], rtol=1e-12, atol=1e-12
        ):
            raise ValueError(
                f"reported masked loss disagrees with protein sums at {percent}%"
            )
        delta = loss[1] - loss[0]
        low, high = np.quantile(delta[ix].sum(1) / weights, [0.025, 0.975])
        rows.append(
            {
                "target_percent": percent,
                "training_residues": tokens,
                "training_proteins": proteins,
                "step": step,
                "validation_proteins": len(counts),
                "masked_tokens": masked,
                "mlm_nll": float(means[0]),
                "joint_nll": float(means[1]),
                "joint_minus_mlm": float(means[1] - means[0]),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    terms = ["mlm", "3di", "cs219"]
    if signature["loss_version"] == PROFILE_VERSION:
        terms += ["aa_profile", "three_di_profile"]
    terms += ["distance_global", "distance_long"]
    summary = {
        "signature": signature,
        "joint_terms": terms,
        "validation": {
            "protocol": mlm["protocol"],
            "split": mlm["split"],
            "seed": mlm["seed"],
            "mask_hash": mlm["mask_hash"],
        },
        "points": len(rows),
        "initial": rows[0],
        "final": rows[-1],
        "units": "nats per selected amino acid",
        "bootstrap": {
            "unit": "paired validation protein",
            "seed": BOOTSTRAP_SEED,
            "resamples": RESAMPLES,
            "interval": "pointwise 95% percentile",
            "conditional_on_training_seed": True,
        },
        "interpretation": "A negative difference favours the joint recipe. The comparison measures the combined effect of its auxiliary losses.",
    }
    return summary, rows


def chart(rows):
    """A self-contained SVG. The x coordinates use actual unpadded residue counts."""
    last = rows[-1]
    total = last["training_residues"]
    xs = [82 + 786 * r["training_residues"] / total for r in rows]
    blue, green, plum = "#205393", "#007660", "#633d96"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="686" viewBox="0 0 920 686" role="img">',
        "<title>Masked amino-acid prediction on held-out proteins</title>",
        "<desc>Validation loss by training exposure and the paired joint minus MLM difference. Negative differences favour joint training.</desc>",
        '<rect width="920" height="686" fill="white"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#15293d">',
    ]

    def label(x, y, text, size=13, color="#455768", anchor="start", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{text}</text>'
        )

    def axis(keys, top, height, digits):
        values = [row[k] for row in rows for k in keys]
        lo, hi = min(values), max(values)
        pad = max(0.08 * (hi - lo), 2 * 10 ** (-digits))
        lo -= pad
        hi += pad

        def y(value):
            return top + height * (hi - value) / (hi - lo)

        for v in np.linspace(lo, hi, 5):
            svg.append(f'<path d="M82 {y(v):.2f}h786" stroke="#e2e8ef"/>')
            label(70, y(v) + 4, f"{v:.{digits}f}", 12, anchor="end")

        def points(key):
            return [f"{x:.2f},{y(r[key]):.2f}" for x, r in zip(xs, rows)]

        return y, points

    def trace(key, color, dashed=False):
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        path = " ".join(points(key))
        svg.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"{dash}/>'
        )
        svg.append(f'<circle cx="{xs[-1]}" cy="{y(last[key])}" r="4" fill="{color}"/>')

    label(44, 43, "Masked amino-acid prediction", 26, "#15293d", weight=700)
    label(
        44,
        70,
        f"{last['validation_proteins']:,} held-out proteins   ·   {last['masked_tokens']:,} selected residues   ·   {len(rows)} matched measurements",
        14,
    )
    label(44, 114, "Validation loss", 17, "#15293d", weight=700)
    label(198, 114, "Nats per selected residue")
    for x, title, key, color, dash in (
        (548, "MLM", "mlm_nll", blue, "6 4"),
        (721, "Joint", "joint_nll", green, "none"),
    ):
        svg.append(
            f'<path d="M{x} 109h30" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>'
        )
        label(x + 40, 114, f"{title}  {last[key]:.4f}", 14, color, weight=700)
    y, points = axis(("mlm_nll", "joint_nll"), 137, 184, 3)
    trace("joint_nll", green)
    trace("mlm_nll", blue, True)
    label(44, 370, "Joint − MLM", 17, "#15293d", weight=700)
    label(
        199,
        370,
        f"Final difference  {last['joint_minus_mlm']:+.4f} nats",
        14,
        plum,
        weight=700,
    )
    label(
        868,
        370,
        f"Paired 95% interval  {last['ci_low']:+.4f} to {last['ci_high']:+.4f}",
        14,
        anchor="end",
    )
    y, points = axis(("joint_minus_mlm", "ci_low", "ci_high"), 393, 151, 4)
    band = " ".join(points("ci_low") + points("ci_high")[::-1])
    svg.append(f'<polygon points="{band}" fill="#ddd1f1" fill-opacity="0.82"/>')
    svg.append(f'<path d="M82 {y(0)}h786" stroke="#56677a" stroke-dasharray="4 4"/>')
    trace("joint_minus_mlm", plum)
    scale, units = (1e6, "millions") if total >= 1e6 else (1e3, "thousands")
    for i in range(6):
        label(
            82 + 786 * i / 5, 568, f"{total * i / (5 * scale):.1f}", 12, anchor="middle"
        )
    label(475, 596, f"Training residues per arm ({units})", 14, anchor="middle")
    label(
        44,
        635,
        "Negative differences favour joint training. Shading shows pointwise 95% intervals.",
        14,
        "#15293d",
    )
    label(
        44,
        660,
        "Each interval resamples paired validation proteins 2,000 times for this training seed.",
    )
    return "\n".join(svg + ["</g></svg>\n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    runs = parser.parse_args().runs
    plan = json.loads((runs / "plan.json").read_text())
    curves = [
        json.loads((runs / arm / "validation_curve.json").read_text())
        for arm in ("mlm", "joint")
    ]
    summary, rows = compare(plan, *curves)
    with tempfile.TemporaryDirectory(dir=runs) as tmp:
        dest = Path(tmp)
        with (dest / "curves.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        (dest / "curves.svg").write_text(chart(rows), encoding="utf-8")
        (dest / "comparison.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        for name in ("curves.csv", "curves.svg", "comparison.json"):
            (dest / name).replace(runs / name)
    print(json.dumps(summary["final"]), flush=True)


if __name__ == "__main__":
    main()
