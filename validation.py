"""Fixed-mask sequence-only validation on the complete held-out split."""

import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F

from model import Preset
from objectives import corrupt

# Select the first completed optimizer step crossing each exposure fraction.
PERCENT = (0, 1, 2, *range(5, 101, 5))
SEED = 91


def training_stream(signature):
    """Fields shared by matched arms, preserving the original default report format."""
    fields = (
        "engram", "engram_width", "dropout", "optimizer", "muon_peak", "backend",
        "pack", "geo", "seed", "batch", "tokens", "compile", "compile_mode", "length_group", "peak_lr",
    )
    stream = {k: signature[k] for k in fields if k in signature}
    if "preset" in signature and Preset(**signature["preset"]) != Preset():
        stream["preset"] = signature["preset"]
    return stream


class MaskedPanel:
    def __init__(self, data, device, seed=SEED):
        self.batches = []
        self.counts = np.zeros(len(data.length), dtype=np.int64)
        digest = hashlib.sha256()
        for rows in data.batches(seed, 1, 4096, group_lengths=False):
            aa, good, _, _ = data.get(rows, False, False, "cpu")
            inputs = aa.clone()
            targets = torch.full_like(aa, -100)
            for i, row in enumerate(rows):
                width = int((data.length[row] + 7) // 8) * 8
                rng = torch.Generator(device="cpu").manual_seed(seed + int(row))
                ids, chosen = corrupt(aa[i : i + 1, :width], good[i : i + 1, :width], rng)
                inputs[i, :width] = ids[0]
                targets[i, :width] = aa[i, :width].masked_fill(~chosen[0], -100)
                self.counts[row] = int(chosen.sum())
            for value in (rows, inputs.numpy(), targets.numpy()):
                digest.update(value.tobytes())
            self.batches.append((rows, inputs.to(device), good.to(device), targets.to(device)))
        self.mask_hash = digest.hexdigest()

    @torch.inference_mode()
    def score(self, model):
        was_training = model.training
        model.eval()
        sums = np.empty(len(self.counts), dtype=np.float64)
        try:
            for rows, ids, valid, labels in self.batches:
                logits = model(ids, valid, return_hidden=False)["aa_logits"]
                errors = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
                sums[rows] = errors.sum(1, dtype=torch.float64).cpu().numpy()
        finally:
            model.train(was_training)
        if not np.isfinite(sums).all() or self.counts.sum() == 0:
            raise ValueError("invalid validation loss or empty validation mask")
        return sums


class ValidationCurve:
    def __init__(self, data, device, run, signature, restored_step):
        self.panel = MaskedPanel(data, device)
        self.path = run / "validation_curve.json"
        self.header = dict(
            protocol=1,
            split="valid",
            seed=SEED,
            signature=signature,
            mask_hash=self.panel.mask_hash,
            masked_by_protein=self.panel.counts.tolist(),
        )
        self.points = []
        if self.path.exists():
            previous = json.loads(self.path.read_text())
            self.points = previous.pop("points")
            if previous != self.header:
                raise ValueError("validation data or run configuration changed on resume")
            self.points = [p for p in self.points if p["step"] <= restored_step]
            self.write()

    def write(self):
        tmp = self.path.with_suffix(".part")
        tmp.write_text(json.dumps({**self.header, "points": self.points}, allow_nan=False))
        tmp.replace(self.path)

    def record(self, model, step, tokens, proteins):
        if self.points and self.points[-1]["step"] == step:
            return
        sums = self.panel.score(model)
        point = dict(
            step=step,
            tokens=tokens,
            proteins=proteins,
            masked_nll=float(sums.sum() / self.panel.counts.sum()),
            nll_by_protein=sums.tolist(),
        )
        self.points.append(point)
        self.write()
