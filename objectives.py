"""One AA-only forward with independent residue heads and symmetric distances."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from protocol import (
    GEOMETRY,
    GLOBAL_CAP_A,
    LOSS_VERSION,
    OPTIONAL,
    PRIMARY,
    PROFILE_K,
    PROFILE_VERSION,
    TOKEN_HEADS,
)

LONG_RANGE = 24
LOG_CAP = math.log1p(GLOBAL_CAP_A)


def corrupt(aa, valid, generator):
    selected = (torch.rand(aa.shape, generator=generator, device=aa.device) < 0.15) & valid
    # Guarantee a label even on a very short chain; leave batch shape static.
    selected[:, 0] |= ~selected.any(1)
    draw = torch.rand(aa.shape, generator=generator, device=aa.device)
    random_aa = torch.randint(20, aa.shape, generator=generator, device=aa.device)
    inputs = torch.where(selected & (draw < 0.8), 22, aa)
    inputs = torch.where(selected & (draw >= 0.8) & (draw < 0.9), random_aa, inputs)
    return inputs, selected


def pair_indices(length, count, generator):
    shape = (len(length), count)

    def rand():
        return torch.rand(shape, device=length.device, generator=generator)

    # Half short/medium (separation 6..23), half long (>=24), including far negatives.
    # Uniform draws of two endpoints in a shortened interval define the long proposals.
    n = length[:, None]
    sep = 6 + (rand() * 18).long()
    short_i = (rand() * (n - sep)).long()
    a, b = (rand() * (n - 24)).long(), (rand() * (n - 24)).long()
    short = torch.arange(count, device=n.device) < count // 2
    return torch.where(short, short_i, torch.minimum(a, b)), torch.where(
        short, short_i + sep, torch.maximum(a, b) + 24
    )


def sampled_predictions(model, hidden, xyz, valid, count, generator, *, legacy=False):
    length = valid.sum(1)
    if legacy:
        i, j = pair_indices(length, count, generator)
    else:
        # Draw two distinct positions uniformly, then sort to count unordered pairs.
        n = length[:, None]
        shape = (len(n), count)
        a = (torch.rand(shape, device=n.device, generator=generator) * n).long()
        b = (torch.rand(shape, device=n.device, generator=generator) * (n - 1)).long()
        b = torch.minimum(b + (b >= a), n - 1)
        i, j = torch.minimum(a, b), torch.maximum(a, b)
    row = torch.arange(len(i), device=i.device)[:, None]
    left, right = model.distance_left_head(hidden), model.distance_right_head(hidden)
    scores = (left[row, i] * right[row, j]).sum(-1) + (left[row, j] * right[row, i]).sum(-1)
    scores = (
        scores.float() / (2 * math.sqrt(model.pair_rank))
        + model.distance_relpos_bias(j - i).squeeze(-1).float()
    )
    ci, cj = xyz[row, i].float(), xyz[row, j].float()
    use = (j > i) & torch.isfinite(ci).all(-1) & torch.isfinite(cj).all(-1)
    target = torch.linalg.vector_norm(torch.nan_to_num(ci) - torch.nan_to_num(cj), dim=-1)
    return scores, target, use, j - i


def sampled_distance(model, hidden, xyz, valid, count, generator):
    scores, target, use, _ = sampled_predictions(
        model, hidden, xyz, valid, count, generator, legacy=True
    )
    errors, _ = pair_errors(scores, target, 1)
    return (errors * use).sum() / use.sum().clamp_min(1), use.sum()


def distance_scores(model, hidden, separation):
    left = model.distance_left_head(hidden)
    right = model.distance_right_head(hidden)
    directed = torch.bmm(left, right.transpose(1, 2)).float()
    symmetric = (directed + directed.transpose(1, 2)) / (2 * math.sqrt(model.pair_rank))
    return symmetric + model.distance_relpos_bias(separation).squeeze(-1).float()


def full_predictions(model, hidden, xyz, valid):
    confident = valid & torch.isfinite(xyz).all(-1)
    # Padded or unlabelled rows contribute zero under protein_mean.
    # A full slice avoids a device-to-host size query and two dense gathers.
    dense = getattr(model, "dense_pairs", False)
    rows = slice(None) if dense else torch.where(confident.sum(1) >= 2)[0]
    if not dense and rows.numel() == 0:
        empty = hidden.new_empty((0, 0, 0), dtype=torch.float32)
        return empty, empty, empty.bool(), rows
    confident = confident[rows]
    coords = torch.where(confident[..., None], xyz[rows].float(), 0.0)
    pos = torch.arange(coords.shape[1], device=coords.device)
    separation = (pos[:, None] - pos).abs()
    scores = distance_scores(model, hidden[rows], separation)
    with torch.autocast(coords.device.type, enabled=False):
        target = torch.cdist(coords, coords)
    use = (pos[:, None] < pos) & confident[:, :, None] & confident[:, None, :]
    return scores, target, use, separation


def distance_angstrom(scores):
    # One unbounded positive distance for both log losses. Avoid exp overflow
    # when early, untrained bilinear scores are large.
    # Set the head scale to 10 Å per unit of softplus output.
    return 10.0 * F.softplus(scores.float())


def pair_errors(scores, target, version, *, probe=False):
    """Return global and long-range squared errors in log(1 + distance)."""
    if version < 5:  # Historical heads predicted log-distance directly.
        error = (scores - target.clamp_max(64).log1p()).square()
        return error, error
    log_pred, log_true = distance_angstrom(scores).log1p(), target.log1p()
    log_error = (log_pred - log_true).square()
    if probe:
        # The independent evaluation probe retains its uncapped v5 objective.
        return log_error, log_error
    global_error = log_error
    if version >= 6:
        # Only the historical v6 objective clipped the prediction.
        global_pred = log_pred.clamp_max(LOG_CAP) if version == 6 else log_pred
        # min(log(1 + d), log(65)) = log(1 + min(d, 64)).
        global_error = (global_pred - log_true.clamp_max(LOG_CAP)).square()
    return global_error, log_error


def full_errors(model, hidden, xyz, valid, loss_version=LOSS_VERSION):
    """Full-map errors for the frozen-encoder probe and v1 training."""
    scores, target, use, separation = full_predictions(model, hidden, xyz, valid)
    errors, _ = pair_errors(scores, target, loss_version, probe=True)
    return errors, use, separation


def protein_mean(errors, eligible):
    # Each crop with one or more eligible pairs contributes one mean to the term.
    dims = tuple(range(1, errors.ndim))
    counts = eligible.sum(dims)
    means = errors.masked_fill(~eligible, 0).sum(dims) / counts.clamp_min(1)
    return means.sum() / (counts > 0).sum().clamp_min(1), counts.sum()


def full_distance(model, hidden, xyz, valid, loss_version=LOSS_VERSION):
    errors, use, _ = full_errors(model, hidden, xyz, valid, loss_version)
    return protein_mean(errors, use)


def profile_weight(depth, include):
    extra = (depth.float() - 1).clamp_min(0)
    return include * (extra / (extra + PROFILE_K))


def profile_kl(logits, target, depth, include):
    """Forward KL in nats, summed relative weights normalized within each task."""
    prob = target.float() / 255.0
    weight = profile_weight(depth, include)
    # Zero-mass rows are missing. F.kl_div uses xlogy, including at zero.
    kl = F.kl_div(logits.float().log_softmax(-1), prob, reduction="none").sum(-1)
    mass = weight.sum()
    # A single depth-two label has mass 0.2. Do not round its denominator up to 1.
    mean = (weight * kl).sum() / torch.where(mass > 0, mass, 1.0)
    return mean, mass, (weight > 0).sum()


def angle_loss(model, name, prediction, degrees, valid):
    """Average over defined angles. Invalid entries never enter nonlinear operations."""
    use = valid.unsqueeze(-1) & torch.isfinite(degrees)
    values = degrees.float().masked_fill(~use, 0)
    if name == "bond_angle":
        target = (values - model.bond_mean) / model.bond_std
        errors = (prediction.float() - target).square()
    else:
        radians = torch.deg2rad(values)
        target = torch.stack((radians.sin(), radians.cos()), dim=-1)
        # Chord loss is continuous at ±180 degrees and stable at zero prediction.
        errors = (prediction.float() - target).square().mean(-1)
    count = use.sum()
    return errors.masked_fill(~use, 0).sum() / count.clamp_min(1), count


def step_loss(
    model,
    batch,
    arm,
    seed,
    step,
    pairs,
    distance_mode="full",
    loss_version=LOSS_VERSION,
    shard=None,
    mlm_weight=None,
):
    if arm not in PRIMARY + OPTIONAL + ("3di",) or (arm in OPTIONAL and loss_version < 5):
        raise ValueError("arm incompatible with the requested loss version")
    geometry = arm in GEOMETRY
    use_cs219 = arm in ("joint", "tokens") and loss_version >= 4
    use_profiles = arm == "joint" and loss_version == PROFILE_VERSION
    angles = batch[6] if len(batch) > 6 else {}
    if set(angles) != set(getattr(model, "foldcomp_heads", ())):
        raise ValueError("Foldcomp targets must match the enabled prediction heads")
    if angles and loss_version < LOSS_VERSION:
        raise ValueError("Foldcomp heads require the current joint loss protocol")
    if use_profiles and (len(batch) < 6 or batch[5] is None):
        raise ValueError("missing aligned profile targets")
    profiles = batch[5] if use_profiles else None
    if use_cs219 and (len(batch) < 5 or batch[4] is None):
        raise ValueError("missing aligned CS219 targets")
    aa, valid, ss, xyz = batch[:4]
    if geometry and xyz is None:
        raise ValueError("missing coordinate track")
    if arm in TOKEN_HEADS and ss is None:
        raise ValueError("missing aligned 3Di targets")
    cs = batch[4] if use_cs219 else None
    gen = torch.Generator(device=aa.device).manual_seed(seed + step)
    inputs, selected = corrupt(aa, valid, gen)
    # Generate masks on the complete logical batch, then distribute whole proteins.
    if shard is not None:
        rank, world = shard
        start = len(aa) * rank // world
        stop = len(aa) * (rank + 1) // world
        rows = slice(start, stop) if stop > start else slice(0, 1)
        aa, valid, inputs, selected = (
            aa[rows],
            valid[rows],
            inputs[rows],
            selected[rows],
        )
        ss = ss[rows] if ss is not None else None
        cs = cs[rows] if cs is not None else None
        xyz = xyz[rows] if xyz is not None else None
        if use_profiles:
            profiles = tuple(t[rows] for t in profiles)
        angles = {name: track[rows] for name, track in angles.items()}
        if start == stop:
            angles = {name: torch.full_like(track, torch.nan) for name, track in angles.items()}
            if use_profiles:
                profiles = tuple(torch.zeros_like(t) for t in profiles)
            # Empty shards must take part in DDP with a finite, zero-weight forward.
            selected = torch.zeros_like(selected)
            if ss is not None:
                ss = torch.full_like(ss, -100)
            if cs is not None:
                cs = torch.full_like(cs, -100)
            if xyz is not None:
                xyz = torch.full_like(xyz, torch.nan)
    structural = arm in TOKEN_HEADS
    heads = {"3di"} if structural else set()
    if use_cs219:
        heads.add("cs219")
    if use_profiles:
        heads.add("profiles")
    heads.update(angles)
    output = model(
        inputs,
        valid,
        objectives=heads,
        return_hidden=geometry,
    )

    weights = {}

    def label_ce(logits, labels, include, name):
        target = labels.masked_fill(~include, -100)
        weights[name] = (target != -100).sum()
        total = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction="sum")
        return total / weights[name].clamp_min(1)

    losses = {"mlm": label_ce(output["aa_logits"], aa, selected, "mlm")}
    counts = {}
    if structural:
        structural_sites = valid if loss_version >= 3 else selected
        losses["3di"] = label_ce(output["three_di_logits"][..., :20], ss, structural_sites, "3di")
        counts["3di_labels"] = weights["3di"]
    if use_cs219:
        losses["cs219"] = label_ce(output["cs219_logits"], cs, valid, "cs219")
        counts["cs219_labels"] = weights["cs219"]
    if use_profiles:
        aa_prob, aa_depth, di_prob, di_depth = profiles
        # Dense supervision includes visible and conserved sites in both alphabets.
        for name, prob, depth, include in (
            ("aa_profile", aa_prob, aa_depth, valid),
            ("three_di_profile", di_prob, di_depth, valid),
        ):
            losses[name], weights[name], counts[name + "_labels"] = profile_kl(
                output[name], prob, depth, include
            )
            counts[name + "_weight"] = weights[name]
    for name in angles:
        losses[name], weights[name] = angle_loss(model, name, output[name], angles[name], valid)
        counts[name + "_labels"] = weights[name]
    if geometry:
        h = output["hidden"]
        if loss_version == 1:
            if distance_mode == "full":
                losses["distance"], counts["eligible_pairs"] = full_distance(
                    model, h, xyz, valid, 1
                )
            else:
                losses["distance"], counts["eligible_pairs"] = sampled_distance(
                    model, h, xyz, valid, pairs, gen
                )
        else:
            if distance_mode == "full":
                scores, target, use, separation = full_predictions(model, h, xyz, valid)
            else:
                scores, target, use, separation = sampled_predictions(
                    model, h, xyz, valid, pairs, gen
                )
            global_log, long_log = pair_errors(scores, target, loss_version)
            losses["distance_global"], counts["eligible_pairs"] = protein_mean(global_log, use)
            distant = use & (separation >= LONG_RANGE)
            losses["distance_long"], counts["eligible_long_pairs"] = protein_mean(long_log, distant)
            if shard is not None:
                weights["distance_global"] = use.flatten(1).any(1).sum()
                weights["distance_long"] = distant.flatten(1).any(1).sum()
    def combine(values):
        # The first term is always MLM. Missing labels have zero contribution.
        # Keep the original equal-weight reduction for legacy checkpoints.
        if mlm_weight is None or len(values) == 1:
            return values.mean()
        return mlm_weight * values[0] + (1 - mlm_weight) * values[1:].mean()

    if shard is not None:
        # DDP averages gradients across ranks. Normalize by global label counts
        # (or eligible protein counts for distance), even for a sparse tail batch.
        values = torch.stack(list(losses.values()))
        local = torch.stack(list(weights.values())).to(values.dtype)
        stats = torch.cat(
            (
                values.detach() * local,
                local,
                values.new_tensor([])
                if not counts
                else torch.stack(list(counts.values())).to(values.dtype),
            )
        )
        dist.all_reduce(stats)
        n = len(values)
        denom = stats[n : 2 * n]
        denom = torch.where(denom > 0, denom, 1.0)
        means = stats[:n] / denom
        loss = combine(values * local / denom) * shard[1]
        parts = dict(zip(losses, means))
        parts.update(zip(counts, stats[2 * n :]))
        return loss, {**parts, "total_loss": combine(means)}
    if loss_version == 1:
        loss = losses["mlm"] + 0.5 * losses.get("3di", 0) + 0.25 * losses.get("distance", 0)
    elif mlm_weight is not None:
        loss = combine(torch.stack(list(losses.values())))
    else:
        loss = sum(losses.values()) / len(losses)
    parts = {name: value.detach() for name, value in losses.items()}
    return loss, {**parts, **counts, "total_loss": loss.detach()}
