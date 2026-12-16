"""Plan matched residue exposure and project each arm's single-H100 hours."""

import argparse
import json
import math
from pathlib import Path


def steady_rate(path, *, min_seconds=0):
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) < 5 or any(b["tokens"] <= a["tokens"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"{path}: need 5 or more increasing log entries from a clean calibration")
    # Discard initialization and two logging intervals. Rebuild elapsed seconds
    # from interval token counts and rates; different length buckets cost differently.
    deltas = [(b["tokens"] - a["tokens"], b["tokens_s"]) for a, b in zip(rows[2:], rows[3:])]
    if any(not math.isfinite(r) or r <= 0 for _, r in deltas):
        raise ValueError(f"{path}: invalid interval throughput")
    seconds = sum(n / r for n, r in deltas)
    if seconds < min_seconds:
        raise ValueError(f"{path}: insufficient steady measurement time")
    return sum(n for n, _ in deltas) / seconds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--rates", nargs=2, type=float, metavar=("MLM", "JOINT"))
    g.add_argument(
        "--calibration", type=Path, help="parent of mlm/steps.jsonl and joint/steps.jsonl"
    )
    p.add_argument("--hours-per-arm", type=float, default=400)
    p.add_argument("--efficiency", type=float, default=0.9)
    target_group = p.add_mutually_exclusive_group()
    target_group.add_argument(
        "--passes", type=int, help="exact whole passes over the training split"
    )
    target_group.add_argument("--max-passes", type=int, default=3, help="cap in rate-based mode")
    p.add_argument("--token-value", action="store_true")
    a = p.parse_args()
    if a.hours_per_arm <= 0 or not 0 < a.efficiency <= 1 or a.max_passes < 1:
        p.error("invalid hours, efficiency or maximum passes")
    rates = a.rates
    if a.calibration:
        rates = [steady_rate(a.calibration / arm / "steps.jsonl") for arm in ("mlm", "joint")]
    if rates and any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        p.error("rates must be finite and positive")
    train = json.loads((a.pack / "manifest.json").read_text())["splits"]["train"]
    if a.passes is not None:
        if a.passes < 1:
            p.error("--passes must be a positive whole number")
        target = train["tokens"] * a.passes
    elif rates:
        target = math.floor(
            min(train["tokens"] * a.max_passes, 3600 * a.hours_per_arm * a.efficiency * min(rates))
        )
    else:
        p.error("set --passes, or provide calibration rates for a budget-sized target")
    if target < 1:
        p.error("the training target is empty")
    report = dict(common_tokens=target, passes=target / train["tokens"], train_unique=train["rows"])
    if a.passes is not None:
        report["protein_presentations_per_arm"] = train["rows"] * a.passes
    if rates:
        hours = [target / (3600 * r * a.efficiency) for r in rates]
        report.update(
            measured_residues_s=rates,
            projected_hours=hours,
            hours_by_arm=dict(zip(("mlm", "joint"), hours)),
            fits_hours_per_arm=max(hours) <= a.hours_per_arm,
        )
    print(target if a.token_value else json.dumps(report))


if __name__ == "__main__":
    main()
