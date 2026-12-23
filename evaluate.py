"""Fixed-mask AA evaluation and identical fresh frozen-backbone probes for all arms."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from batches import Corpus
from model import load_checkpoint_model
from objectives import (
    LONG_RANGE,
    distance_angstrom,
    distance_scores,
    full_distance,
    profile_kl,
    profile_weight,
)
from torch import nn
from protocol import CS219_STATES, DEFAULT_CONTEXT, GEOMETRY, PROFILE_VERSION, residue_histogram
from validation import MaskedPanel, SEED, training_stream


class Probe(nn.Module):
    def __init__(self, width, *, cs219=False, context=DEFAULT_CONTEXT):
        super().__init__()
        self.pair_rank = 32
        self.distance_left_head = nn.Linear(width, 32)
        self.distance_right_head = nn.Linear(width, 32)
        self.distance_relpos_bias = nn.Embedding(context, 1)
        nn.init.zeros_(self.distance_relpos_bias.weight)
        self.heads = nn.ModuleDict({"ss": nn.Linear(width, 20)})
        if cs219:
            self.heads["cs219"] = nn.Linear(width, CS219_STATES)


def probe_batch(data, rows, device):
    batch = data.get(rows, True, True, device, want_cs219=data.loss_version >= 4)
    aa, good, ss, xyz = batch[:4]
    labels = {"ss": ss}
    if data.loss_version >= 4:
        labels["cs219"] = batch[4]
    return aa, good, labels, xyz


def probe_fit(model, probe, data, steps, seed, device, version):
    if not (data.ptr >= 0).any():
        raise ValueError("no training crops with confident coordinates for the probe")
    opt = torch.optim.AdamW(probe.parameters(), lr=0.001)
    step = epoch = 0
    while step < steps:
        for rows in data.batches(seed, epoch, 2048, geom_only=True):
            aa, good, labels, xyz = probe_batch(data, rows, device)
            with torch.no_grad():
                hidden = model(aa, good)["hidden"]
            loss, _ = full_distance(probe, hidden, xyz, good, version)
            for name, head in probe.heads.items():
                target = labels[name].flatten()
                ce = F.cross_entropy(head(hidden).flatten(0, 1), target, reduction="sum")
                loss = loss + ce / (target != -100).sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step >= steps:
                break
        epoch += 1


class HeldOutRows:
    """Remap panel rows without changing any compressed-track pointers."""

    def __init__(self, corpus, rows):
        self.base = corpus
        self.rows = np.asarray(rows)
        self.length = corpus.length[self.rows]
        self.ptr = corpus.ptr[self.rows]
        self.context, self.loss_version = corpus.context, corpus.loss_version

    def get(self, rows, *args, **kwargs):
        return self.base.get(self.rows[rows], *args, **kwargs)

    def foldcomp_targets(self, rows, *args):
        return self.base.foldcomp_targets(self.rows[rows], *args)

    def batches(self, seed, epoch, budget, geom_only=False, *, group_lengths=True):
        # Reuse the length buckets on just this part of the validation split.
        import copy
        view = copy.copy(self.base)
        view.length, view.ptr = self.length, self.ptr
        yield from view.batches(seed, epoch, budget, geom_only, group_lengths=group_lengths)


def heldout_probes(data, seed):
    if len(data.length) < 2:
        raise ValueError("need distinct probe-fitting and evaluation rows")
    fit, score_rows = np.array_split(np.random.default_rng(seed).permutation(len(data.length)), 2)
    return HeldOutRows(data, fit), HeldOutRows(data, score_rows)


def residue_baseline(pack, train, device, name):
    key = "3di" if name == "ss" else name
    counts = json.loads((pack / "manifest.json").read_text()).get(f"train_aa_{key}_counts")
    if isinstance(train, HeldOutRows):
        states = 20 if name == "ss" else CS219_STATES
        counts = np.zeros((20, states), dtype=np.int64)
        track = train.base.ss if name == "ss" else train.base.cs
        for row in train.rows:
            region = slice(train.base.off[row], train.base.off[row + 1])
            counts += residue_histogram(train.base.aa[region], track[region], states)
    if counts is None:  # Older packs lack the cached training-only table.
        states, labels = (20, train.ss) if name == "ss" else (CS219_STATES, train.cs)
        counts = np.zeros((20, states), dtype=np.int64)
        for start in range(0, len(train.aa), 1_000_000):
            block = slice(start, start + 1_000_000)
            counts += residue_histogram(train.aa[block], labels[block], states)
    counts = np.asarray(counts)
    states = np.where(counts.sum(1) > 0, counts.argmax(1), counts.sum(0).argmax())
    return torch.as_tensor(states, device=device), int(counts.sum(0).argmax())


class DistanceCalibration:
    """Pool errors by true long-range distance without storing individual pairs."""

    def __init__(self, device, native):
        self.edges = torch.tensor([8, 20, 40, 64], device=device, dtype=torch.float32)
        self.stats = {
            name: torch.zeros(5, 5, device=device, dtype=torch.float64)
            for name in (("probe", "trained") if native else ("probe",))
        }

    def add(self, name, target, scores):
        predicted = distance_angstrom(scores)
        error = predicted - target
        values = torch.stack(
            (torch.ones_like(target), target, predicted, error.abs(), error.square()), 1
        )
        bins = torch.bucketize(target, self.edges, right=True)
        self.stats[name].index_add_(0, bins, values.double())

    def rows(self):
        for name, stats in self.stats.items():
            for label, (n, true, pred, absolute, squared) in zip(
                ("[0,8)", "[8,20)", "[20,40)", "[40,64)", "[64,inf)"), stats.tolist()
            ):
                yield dict(
                    head=name,
                    true_range_A=label,
                    pairs=int(n),
                    true_mean_A=true / n if n else None,
                    predicted_mean_A=pred / n if n else None,
                    bias_A=(pred - true) / n if n else None,
                    mae_A=absolute / n if n else None,
                    rmse_A=(squared / n) ** 0.5 if n else None,
                )


@torch.inference_mode()
def score(model, probe, data, panel, nll_sums, device, baselines, calibration=None):
    for row in range(len(data.length)):
        aa, good, labels, xyz = probe_batch(data, np.array([row]), device)
        hidden = model(aa, good)["hidden"]

        result = dict(
            row=row,
            n=int(good.sum()),
            masked=int(panel.counts[row]),
            nll_sum=float(nll_sums[row]),
            contact_precision=None,
            tested_pairs=0,
        )
        for name, head in probe.heads.items():
            aa_baseline, majority = baselines[name]
            use = good & (labels[name] != -100)
            target = labels[name][use]
            predictions = {
                "majority_accuracy": majority,
                "aa_only_accuracy": aa_baseline[aa[use]],
                "accuracy": head(hidden).argmax(-1)[use],
            }
            for metric, pred in predictions.items():
                result[f"{name}_{metric}"] = (
                    (target == pred).float().mean().item() if target.numel() else None
                )
        if data.ptr[row] >= 0:
            length = result["n"]
            pos = torch.arange(length, device=device)
            sep = (pos[:, None] - pos).abs()
            pred = distance_scores(probe, hidden[:, :length], sep)[0]
            coord = xyz[0, :length].float()
            ok = torch.isfinite(coord).all(1)
            i, j = torch.where(
                torch.triu((sep >= LONG_RANGE) & ok[:, None] & ok[None, :], diagonal=1)
            )
            k = min(length // 5, len(i))
            if k:
                if calibration is not None:
                    target = (coord[i] - coord[j]).norm(dim=1)
                    calibration.add("probe", target, pred[i, j])
                    if "trained" in calibration.stats:
                        native = distance_scores(model, hidden[:, :length], sep)[0]
                        calibration.add("trained", target, native[i, j])
                selected_pairs = pred[i, j].topk(k, largest=False).indices
                contacts = (coord[i[selected_pairs]] - coord[j[selected_pairs]]).norm(dim=1) < 8
                result.update(
                    contact_precision=contacts.float().mean().item(),
                    tested_pairs=len(i),
                )
        yield result


@torch.inference_mode()
def profile_metrics(model, data, panel, device):
    """Diagnostic for the trained heads only, using the same fixed corruption as validation."""
    totals = {
        name: torch.zeros(3, device=device, dtype=torch.float64)
        for name in ("aa_profile", "three_di_profile")
    }
    visible = torch.zeros(5, device=device, dtype=torch.float64)
    for rows, ids, valid, labels in panel.batches:
        output = model(ids, valid, objectives={"profiles"}, return_hidden=False)
        aa_p, aa_n, di_p, di_n = data.profile_targets(rows, ids.size(1), device)
        for name, p, n, include in (
            ("aa_profile", aa_p, aa_n, valid),
            ("three_di_profile", di_p, di_n, valid),
        ):
            mean, mass, count = profile_kl(output[name], p, n, include)
            totals[name] += torch.stack((mean * mass, mass, count))
        # Restrict the copy comparison to uncorrupted, unselected positions.
        weight = profile_weight(aa_n, valid & (labels == -100))
        index = ids.clamp_max(19).unsqueeze(-1)
        true_alt = 1 - aa_p.gather(-1, index).squeeze(-1).float() / 255.0
        pred_alt = 1 - output["aa_profile"].float().softmax(-1).gather(-1, index).squeeze(-1)
        visible += torch.stack(
            (
                (weight > 0).sum(),
                weight.sum(),
                (weight * true_alt).sum(),
                (weight * pred_alt).sum(),
                (weight * (pred_alt - true_alt).abs()).sum(),
            )
        )
    result = {}
    for name, values in totals.items():
        total, mass, count = values.tolist()
        result[name] = dict(kl_nats=total / mass if mass else None, weight=mass, labels=int(count))
    count, mass, true, pred, error = visible.tolist()
    result["aa_visible"] = dict(
        labels=int(count),
        weight=mass,
        true_alternative_mass=true / mass if mass else None,
        predicted_alternative_mass=pred / mass if mass else None,
        copy_mae=true / mass if mass else None,
        model_mae=error / mass if mass else None,
    )
    return result


@torch.inference_mode()
def foldcomp_metrics(model, data, panel, device):
    """Report errors in degrees under the same fixed corruption as masked AA validation."""
    names = tuple(model.foldcomp_heads)
    totals = {name: torch.zeros(4, dtype=torch.float64, device=device) for name in names}
    for rows, ids, valid, labels in panel.batches:
        output = model(ids, valid, objectives=names, return_hidden=False)
        targets = data.foldcomp_targets(rows, ids.size(1), device, names)
        for name, degrees in targets.items():
            error = model.angle_degrees(name, output[name]) - degrees
            if name != "bond_angle":
                error = (error + 180).remainder(360) - 180
            use = valid.unsqueeze(-1) & torch.isfinite(degrees)
            masked = use & (labels != -100).unsqueeze(-1)
            absolute = error.abs().masked_fill(~use, 0)
            totals[name] += torch.stack((
                absolute.sum(), use.sum(), absolute.masked_fill(~masked, 0).sum(), masked.sum()
            ))
    result = {}
    for name, values in totals.items():
        total, count, selected, n = values.tolist()
        result[name] = dict(
            mae_degrees=total / count if count else None, labels=int(count),
            masked_mae_degrees=selected / n if n else None, masked_labels=int(n),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("geometry", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=("valid", "test"), default="valid")
    p.add_argument("--probe-steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.probe_steps < 1:
        p.error("positive probe budget required")
    model, ck = load_checkpoint_model(str(a.checkpoint), a.device)
    from fetch import sha256

    if ck["signature"]["pack"] != sha256(a.pack / "manifest.json"):
        raise ValueError("checkpoint belongs to a different cohort")
    model.requires_grad_(False)
    torch.manual_seed(a.seed)
    matched = "losses" in ck["signature"]
    if matched:
        if a.split != "valid" or sha256(a.geometry / "manifest.json") != ck["signature"]["geo"]:
            p.error("UniRef90 probes require the original held-out panel and matching geometry")
        train, data = heldout_probes(Corpus(a.pack, "valid", a.geometry), a.seed)
    else:
        train = Corpus(a.pack, "train", a.geometry)
        data = Corpus(a.pack, a.split, a.geometry)
    if train.context != model.preset.context:
        raise ValueError("checkpoint context differs from the evaluation pack")
    probe = Probe(
        model.preset.width, cs219=train.loss_version >= 4, context=train.context
    ).to(a.device)
    version = ck["signature"].get("loss_version", 1)
    probe_fit(model, probe, train, a.probe_steps, a.seed, a.device, version)
    baselines = {name: residue_baseline(a.pack, train, a.device, name) for name in probe.heads}
    panel = MaskedPanel(data, a.device, a.seed)
    calibration = None
    if version >= 5:
        calibration = DistanceCalibration(a.device, ck["signature"]["arm"] in GEOMETRY)
    results = list(
        score(model, probe, data, panel, panel.score(model), a.device, baselines, calibration)
    )
    if matched:
        for record in results:
            record["panel_row"] = int(data.rows[record["row"]])
    a.out.mkdir(parents=True, exist_ok=True)
    if calibration is not None:
        rows = list(calibration.rows())
        with (a.out / "distance_calibration.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    with (a.out / "proteins.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    contacts = [r["contact_precision"] for r in results if r["contact_precision"] is not None]
    summary = dict(
        split=a.split,
        mask_hash=panel.mask_hash,
        proteins=len(results),
        scored_contacts=len(contacts),
        masked_nll=sum(r["nll_sum"] for r in results) / sum(r["masked"] for r in results),
        macro_contact_precision=np.mean(contacts) if contacts else None,
        probe_steps=a.probe_steps,
        probe_distance_mode="full",
        seed=a.seed,
        pack=ck["signature"]["pack"],
        geom=sha256(a.geometry / "manifest.json"),
        train_position=ck["position"],
        training_stream=training_stream(ck["signature"]),
        arm=ck["signature"]["arm"],
        training_loss_version=ck["signature"].get("loss_version", 1),
        checkpoint_sha256=sha256(a.checkpoint),
    )
    for name in probe.heads:
        key = "3di" if name == "ss" else name
        labeled = [r for r in results if r[f"{name}_accuracy"] is not None]
        summary[f"scored_{key}"] = len(labeled)
        for suffix in ("", "_majority", "_aa_only"):
            values = [r[f"{name}{suffix}_accuracy"] for r in labeled]
            summary[f"macro_{key}{suffix}"] = float(np.mean(values)) if values else None
        summary[f"macro_{key}_gain_over_aa_only"] = (
            summary[f"macro_{key}"] - summary[f"macro_{key}_aa_only"] if labeled else None
        )
    if matched:
        summary.update(losses=ck["signature"]["losses"], probe_fit_rows=len(train.rows),
                       split="valid_score_half")
    if version in (8, PROFILE_VERSION) and ck["signature"]["arm"] == "joint":
        summary["native_profiles"] = profile_metrics(model, data, panel, a.device)
    if model.foldcomp_heads:
        summary["native_foldcomp"] = foldcomp_metrics(model, data, panel, a.device)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
