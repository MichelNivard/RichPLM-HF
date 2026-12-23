"""Variable-length, single-protein examples over contiguous memory-mapped tracks."""

import json
from pathlib import Path

import numpy as np
import torch

from fetch import sha256
from protocol import (
    DEFAULT_CONTEXT,
    check_model_settings,
    context_buckets,
    CS219_STATES,
    FOLDCOMP_WIDTHS,
    foldcomp_heads,
    LENGTH_GROUP,
    PROFILE_NAMES,
    pack_loss_version,
)


class Corpus:
    context = DEFAULT_CONTEXT

    def __init__(self, path, split, geometry=None):
        path = Path(path)
        root = path / split
        self.off = np.memmap(root / "offsets.bin", mode="r", dtype="<i8")
        self.length = np.diff(self.off).astype(np.int32)
        self.aa = np.memmap(root / "aa.bin", mode="r", dtype=np.uint8)
        self.ss = np.memmap(root / "ss.bin", mode="r", dtype=np.uint8)
        manifest = json.loads((path / "manifest.json").read_text())
        settings = check_model_settings(manifest)
        self.model_size = settings["model_size"]
        self.context = settings["max_length"]
        if np.any(self.length > self.context) or np.any(self.length <= 0):
            raise ValueError("packed sequence length outside declared context")
        self.loss_version = pack_loss_version(manifest)
        self.track_root = root
        self.profile_info = manifest.get("profiles", {}).get("coverage", {}).get(split)
        self.profiles = {}
        self.foldcomp_info = manifest.get("foldcomp", {})
        self.foldcomp_tracks = {}
        self.native_angles = self.foldcomp_info.get("encoding") == "native-v1"
        if self.loss_version >= 4:
            self.cs = np.memmap(root / "cs219.bin", mode="r", dtype=np.uint8)
            if len(self.cs) != len(self.aa):
                raise ValueError("incomplete CS219 track")
        if len(self.aa) != self.off[-1] or len(self.ss) != len(self.aa):
            raise ValueError("incomplete residue tracks")
        self.ptr = None
        if geometry:
            g = Path(geometry)
            if json.loads((g / "manifest.json").read_text())["pack_sha256"] != sha256(
                path / "manifest.json"
            ):
                raise ValueError("geometry was prepared for another cohort")
            self.ptr = np.memmap(g / (split + ".ptr"), mode="r", dtype="<i8")
            self.xyz = np.memmap(g / (split + ".xyz"), mode="r", dtype="<f2").reshape(-1, 3)
            if len(self.ptr) != len(self.length):
                raise ValueError("incomplete geometry index")

    def batches(self, seed, epoch, padded_tokens, geom_only=False, *, group_lengths=True):
        """Group full batches by length while keeping the planner's batch counts.

        Validation disables grouping to reproduce its original fixed-mask panel.
        """
        rng = np.random.default_rng([seed, epoch])
        # For the full release, random accesses across a terabyte of shared
        # storage per minibatch would swamp the filesystem. Shuffle blocks
        # and then length-bucket within each one. The order is deterministic
        # across arms and can be reconstructed at any checkpoint.
        block = 262_144 if getattr(self, "native_angles", False) else max(len(self.length), 1)
        order = np.arange(0, len(self.length), block)
        if len(order) > 1:
            rng.shuffle(order)
        for i, start in enumerate(order):
            yield from self._block_batches(
                rng, int(start), block, padded_tokens, geom_only, group_lengths, epoch == 0 and i == 0
            )

    def _block_batches(self, rng, start, block, padded_tokens, geom_only, group_lengths, first):
        cuts = context_buckets(self.context)
        length = self.length[start : start + block]
        starts, pools, sizes = [], [], []
        low = 0
        for hi in cuts:
            eligible = (length > low) & (length <= hi)
            if geom_only:
                eligible &= self.ptr[start : start + block] >= 0
            pool = np.flatnonzero(eligible).astype(np.int32) + start
            rng.shuffle(pool)
            size = max(1, padded_tokens // hi)
            # Reserve a random partial batch before sorting. Otherwise the tail,
            # which gets a whole optimizer step, would always contain the longest
            # proteins. Stable sorting retains the shuffle within each band.
            full = len(pool) - len(pool) % size
            if group_lengths and full > size:
                rows = pool[:full]
                band = (self.length[rows] - 1) // LENGTH_GROUP
                rows[:] = rows[np.argsort(band, kind="stable")]
            pools.append(pool)
            sizes.append(size)
            starts.append(np.arange(0, len(pool), size, dtype=np.int32))
            low = hi
        bins = np.repeat(np.arange(len(cuts)), [len(x) for x in starts])
        offsets = np.concatenate(starts)
        order = rng.permutation(len(bins))

        def rows_at(k):
            b, j = bins[k], offsets[k]
            return pools[b][j : j + sizes[b]]

        if first and self.ptr is not None and not geom_only:
            for i, k in enumerate(order):
                if (self.ptr[rows_at(k)] >= 0).any():
                    order[0], order[i] = order[i], order[0]
                    break
        for k in order:
            yield rows_at(k)

    def profile_targets(self, rows, width, device):
        """Read on explicit request, including evaluation of older profile checkpoints."""
        if self.profile_info is None:
            raise ValueError("pack does not contain profiles")
        pos = np.arange(width)
        valid = pos < self.length[rows, None]
        result = []
        for name in PROFILE_NAMES:
            if name not in self.profiles:
                stem = self.track_root / (name + "_profile")
                n = self.profile_info[name]["stored"]
                ptr = np.memmap(stem.with_suffix(".ptr"), mode="r", dtype="<i8")
                if (
                    len(ptr) != len(self.length)
                    or stem.with_suffix(".u8").stat().st_size != n * 20
                    or stem.with_suffix(".i32").stat().st_size != n * 4
                ):
                    raise ValueError(f"incomplete {name} profile track")
                prob = (
                    np.memmap(stem.with_suffix(".u8"), mode="r", dtype="u1").reshape(-1, 20)
                    if n
                    else np.zeros((1, 20), "u1")
                )
                depth = (
                    np.memmap(stem.with_suffix(".i32"), mode="r", dtype="<i4")
                    if n
                    else np.zeros(1, "<i4")
                )
                self.profiles[name] = ptr, prob, depth
            ptr, prob, depth = self.profiles[name]
            base = ptr[rows, None]
            use = valid & (base >= 0)
            idx = np.where(use, base + pos, 0)
            p, d = prob[idx], depth[idx]
            p[~use] = 0
            d[~use] = 0
            result.extend((torch.from_numpy(p).to(device), torch.from_numpy(d).to(device)))
        return tuple(result)

    def foldcomp_targets(self, rows, width, device, names):
        """Read only enabled degree tracks. Invalid slots, termini and padding are NaN."""
        pos = np.arange(width)
        valid = pos < self.length[rows, None]
        idx = np.where(valid, self.off[rows, None] + pos, 0)
        targets = {}
        if self.native_angles:
            from uniref90 import CODES, read_angles

            if not self.foldcomp_tracks:
                self.foldcomp_tracks["codes"] = np.memmap(
                    self.track_root / "codes.bin", dtype=CODES, mode="r", shape=(len(self.aa),)
                )
                self.foldcomp_tracks["scales"] = np.memmap(
                    self.track_root / "scales.bin", dtype="<f4", mode="r", shape=(len(self.length), 2, 7)
                )
            codes = self.foldcomp_tracks["codes"][idx]
            scale = self.foldcomp_tracks["scales"][rows]
            for name in foldcomp_heads(names):
                values = read_angles(codes, scale, name)
                values[~valid] = np.nan
                targets[name] = torch.from_numpy(values).to(device)
            return targets
        for name in foldcomp_heads(names):
            if name not in self.foldcomp_info.get("groups", ()):
                raise ValueError(f"pack lacks {name}. Prepare it with foldcomp_pack.py")
            if name not in self.foldcomp_tracks:
                path = self.track_root / (name + ".f32")
                channels = FOLDCOMP_WIDTHS[name]
                if not path.is_file() or path.stat().st_size != len(self.aa) * channels * 4:
                    raise ValueError(f"incomplete {name} track")
                self.foldcomp_tracks[name] = np.memmap(
                    path, mode="r", dtype="<f4", shape=(len(self.aa), channels)
                )
            values = self.foldcomp_tracks[name][idx]
            values[~valid] = np.nan
            targets[name] = torch.from_numpy(values).to(device)
        return targets

    def get(
        self, rows, want_ss, want_xyz, device, *,
        want_cs219=False, want_profiles=False, want_foldcomp=(),
    ):
        length = self.length[rows]
        pos = np.arange((length.max() + 7) // 8 * 8, dtype=np.int64)
        valid = pos < length[:, None]
        idx = self.off[rows, None] + np.minimum(pos, length[:, None] - 1)

        def tensor(arr):
            return torch.from_numpy(arr).to(device)

        def labels(track, states):
            ids = track[idx].astype(np.int64)
            ids[~valid | (ids >= states)] = -100
            return tensor(ids)

        aa = tensor(np.where(valid, self.aa[idx], 21).astype(np.int64))
        ss = labels(self.ss, 20) if want_ss else None
        cs = labels(self.cs, CS219_STATES) if want_cs219 else None
        xyz = None
        if want_xyz:
            ptr = self.ptr[rows, None]
            idx = np.where(valid & (ptr >= 0), ptr + pos, 0)
            xyz = tensor(np.where((valid & (ptr >= 0))[:, :, None], self.xyz[idx], np.nan))
        batch = aa, tensor(valid), ss, xyz
        profiles = self.profile_targets(rows, len(pos), device) if want_profiles else None
        if want_foldcomp:
            angles = self.foldcomp_targets(rows, len(pos), device, want_foldcomp)
            return (*batch, cs, profiles, angles)
        if want_profiles:
            return (*batch, cs, profiles)
        return (*batch, cs) if want_cs219 else batch
