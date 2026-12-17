"""One exact 1M + 4M pass on H200 using FP8 projections and MLM supervision.

Use launch_fp8.py to submit. Only the native state dict is exported, so regular
validation and inference do not require GPU quantization libraries.
"""

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download

from batches import Corpus
from compare_fp8 import compare
from fetch import sha256
from fp8_model import fp8_view
from hf_train import read, upload
from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import DEFAULT_PADDED_TOKENS, LENGTH_GROUP, PROFILE_VERSION
from validation import PERCENT, ValidationCurve

PINS = {
    "original": (
        "MichelNivard/RichPLM-Pilot-1M-v8",
        "7fe7b149240c2e084c209ec093073b9727cf7b7b",
    ),
    "extension": (
        "MichelNivard/RichPLM-Pilot-5M-v8",
        "3fe7fabdcc9c63b800ca2030beb71507c6d3dfc9",
    ),
}
BATCH = DEFAULT_PADDED_TOKENS
SEED = 7
ENDS = ((0, 0), (185117567, 1000000), (925208106, 5000000))
TRACKS = ["pack/manifest.json", "pack/geometry/train.ptr"] + [
    f"pack/{split}/{track}.bin"
    for split in ("train", "valid")
    for track in ("aa", "offsets", "cs219", "ss")
]


def get(repo, rev, folder, files):
    for attempt in range(3):
        try:
            snapshot_download(
                repo,
                revision=rev,
                local_dir=folder,
                allow_patterns=files,
                max_workers=5,
            )
            return
        except Exception as exc:
            if attempt == 2:
                raise
            print("Retrying transfer", type(exc).__name__, flush=True)
            time.sleep(4 * (attempt + 1))


def datasets(root):
    result = []
    for i, (stage, (repo, rev)) in enumerate(PINS.items()):
        path = root / stage
        get(
            repo,
            rev,
            path,
            ["prepared/" + n for n in TRACKS]
            + ["prepared/inventory.json", "runs/mlm/validation_curve.json"],
        )
        inv = read(path / "prepared/inventory.json")
        for name in TRACKS:
            f = path / "prepared" / name
            if (
                f.stat().st_size != inv[name]["bytes"]
                or sha256(f) != inv[name]["sha256"]
            ):
                raise ValueError("Input checksum mismatch: " + name)
        pack = path / "prepared/pack"
        data = Corpus(pack, "train")
        # Use the same first-batch permutation rule. No coordinates or
        # profiles are read by the training loop.
        data.ptr = np.memmap(pack / "geometry/train.ptr", mode="r", dtype="<i8")
        expected = tuple(b - a for a, b in zip(ENDS[i], ENDS[i + 1]))
        if (int(data.length.sum()), len(data.length)) != expected or len(
            data.ptr
        ) != len(data.length):
            raise ValueError("Wrong exposure")
        result.append(
            (
                data,
                Corpus(pack, "valid"),
                read(path / "runs/mlm/validation_curve.json"),
                inv["pack/manifest.json"]["sha256"],
            )
        )
        print("VERIFIED", stage, expected, flush=True)
    return result


def learning_rate(fraction, stage):
    if fraction < 0.03:
        ratio = fraction / 0.03
        if stage:
            ratio = 0.1 + 0.9 * ratio
    else:
        ratio = 0.1 + 0.45 * (1 + math.cos(math.pi * (fraction - 0.03) / 0.97))
    return 3e-4 * ratio


def atomic_save(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_progress(folder, repo):
    # The shared checkpoint helper publishes to runs/, while these are two
    # sequential stages of one model. Stage them explicitly in fp8/.
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory(dir=folder.parent) as td:
        tmp = Path(td)
        os.link(folder / "latest.pt", tmp / "latest.pt")
        for name in ("validation_curve.json", "steps.jsonl", "operators.json"):
            if (folder / name).is_file():
                shutil.copyfile(folder / name, tmp / name)
        upload(repo, tmp, "fp8/" + folder.name, "Save FP8 recovery checkpoint")


def probe_record(prof, folder):
    events = {ev.key: ev.count for ev in prof.key_averages() if "scaled" in ev.key}
    count = events.get("aten::_scaled_mm", 0)
    print("OBSERVED_KERNELS", json.dumps(events), flush=True)
    if count < 4 * Preset().layers:
        raise RuntimeError("Expected hardware FP8 matrix multiplies")
    (folder / "operators.json").write_text(json.dumps(events, indent=2))


def train_stage(i, payload, root, repo, deadline, model, view, opt, device, offset):
    data, valid, reference, fingerprint = payload
    name = ("first", "second")[i]
    directory = root / "fp8" / name
    directory.mkdir(exist_ok=True, parents=True)
    latest = directory / "latest.pt"
    final = directory / "final.pt"
    log = directory / "steps.jsonl"
    rows = list(data.batches(SEED, 0, BATCH))
    start_tokens, start_proteins = ENDS[i]
    total = ENDS[i + 1][0] - start_tokens
    cumulative = np.cumsum([0] + [int(data.length[r].sum()) for r in rows])
    proteins = np.cumsum([start_proteins] + [len(r) for r in rows])
    if (cumulative[-1] + start_tokens, proteins[-1]) != ENDS[i + 1]:
        raise ValueError("Unexpected batch totals")
    marks = set(
        cumulative.searchsorted([(total * p + 99) // 100 for p in PERCENT]).tolist()
    )
    if len(marks) != len(PERCENT):
        raise ValueError("Duplicate validation steps")
    signature = dict(
        arm="mlm",
        precision="fp8",
        recipe="dynamic-tensorwise",
        batch=BATCH,
        seed=SEED,
        loss_version=PROFILE_VERSION,
        preset=Preset().to_dict(),
        pack=fingerprint,
        group_length=LENGTH_GROUP,
        stage=name,
        tokens=ENDS[i + 1][0],
        source=PINS[tuple(PINS)[i]][1],
        schedule="warmup-then-3pct-rewarm-cosine",
        parent_step=offset,
    )

    def position(j):
        return (offset + j, start_tokens + int(cumulative[j]), 0, j, int(proteins[j]))

    cursor = 0
    elapsed = 0.0
    if latest.is_file():
        ck = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
        cursor = ck["position"][3]
        if ck["signature"] != signature or tuple(ck["position"]) != position(cursor):
            raise ValueError("Inconsistent checkpoint")
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        elapsed = ck["elapsed_s"]
        del ck
        if log.exists():
            log.write_text(
                "".join(
                    s + "\n"
                    for s in log.read_text().splitlines()
                    if json.loads(s)["step"] <= offset + cursor
                )
            )
    curve = ValidationCurve(valid, device, directory, signature, offset + cursor)
    if any(
        curve.header[k] != reference[k]
        for k in ("protocol", "seed", "split", "mask_hash", "masked_by_protein")
    ):
        raise ValueError("Validation mask mismatch")

    def measure(j):
        step, t, _, _, n = position(j)
        curve.record(model, step, t, n)
        print(
            "VALIDATION", name, step, n, t, curve.points[-1]["masked_nll"], flush=True
        )

    if cursor == 0:
        measure(0)
        prev = (
            read(root / "fp8/first/validation_curve.json")["points"][-1]
            if i
            else reference["points"][0]
        )
        if abs(curve.points[0]["masked_nll"] - prev["masked_nll"]) > 1e-4:
            raise ValueError("Unexpected initial validation score")
    if len(curve.points) != sum(m <= cursor for m in marks):
        raise ValueError("Incomplete validation history")
    begin = time.monotonic()

    def save(j):
        base = dict(
            model_state_dict=model.state_dict(),
            architecture=Preset().to_dict(),
            step=offset + j,
            signature=signature,
            position=position(j),
        )
        atomic_save(
            dict(
                **base,
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                elapsed_s=elapsed + time.monotonic() - begin,
            ),
            latest,
        )
        if j == len(rows):
            atomic_save(base, final)

    print("TRAIN", name, len(rows), BATCH, flush=True)
    mark = last = begin
    prev_cursor = cursor
    pending = None
    with ThreadPoolExecutor(1) as pool:
        for j in range(cursor + 1, len(rows) + 1):
            batch = data.get(rows[j - 1], False, False, device)
            # Ensure a 16-aligned GEMM for a partial bucket's last batch.
            if batch[0].numel() % 16:
                aa, valid_mask, _, _ = batch
                batch = (
                    torch.nn.functional.pad(aa, (0, 8), value=21),
                    torch.nn.functional.pad(valid_mask, (0, 8), value=False),
                    None,
                    None,
                )
            step, tokens, _, _, n = position(j)
            lr = learning_rate(cumulative[j] / total, i)
            opt.param_groups[0]["lr"] = float(lr)
            opt.zero_grad(set_to_none=True)

            def forward_backward():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, parts = step_loss(
                        view,
                        batch,
                        "mlm",
                        SEED,
                        step - 1,
                        256,
                        loss_version=PROFILE_VERSION,
                    )
                loss.backward()
                return parts

            if j == 1:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as prof:
                    parts = forward_backward()
                probe_record(prof, directory)
            else:
                parts = forward_backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if j in marks:
                measure(j)
            stop = time.time() >= deadline - 180
            if j % 50 == 0 or j == 1 or j == len(rows) or stop:
                torch.cuda.synchronize()
                now = time.monotonic()
                row = dict(
                    step=step,
                    cursor=j,
                    tokens=tokens,
                    proteins=n,
                    lr=float(lr),
                    tokens_s=float(
                        (cumulative[j] - cumulative[prev_cursor]) / (now - mark)
                    ),
                    elapsed_s=elapsed + now - begin,
                    peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    **{k: float(v) for k, v in parts.items()},
                )
                line = json.dumps(row, allow_nan=False)
                print(line, flush=True)
                with log.open("a") as f:
                    f.write(line + "\n")
                mark = now
                prev_cursor = j
            if j % 500 == 0 or stop or j == len(rows):
                save(j)
                if time.monotonic() - last > 900 and j < len(rows) and not stop:
                    if pending:
                        pending.result()
                    pending = pool.submit(save_progress, directory, repo)
                    last = time.monotonic()
            if stop:
                break
        if pending:
            pending.result()
    if cursor == len(rows) and not final.exists():
        save(cursor)
    upload(repo, directory, "fp8/" + name, "Record " + name + " FP8 pilot stage")
    if not final.exists() or len(curve.points) != len(PERCENT):
        raise TimeoutError("Resume from the saved state")
    return offset + len(rows)


def main():
    import torchao

    env = os.environ
    root = Path("/work")
    deadline = int(env["RICHPLM_START_EPOCH"]) + 60 * int(env["TIME_LIMIT_MIN"])
    repo = env["OUTPUT_REPO"]
    info = HfApi().model_info(repo)
    if info.private != (env["PUBLIC_OUTPUT"] == "0") or repo in [
        r[0] for r in PINS.values()
    ]:
        raise ValueError("Unexpected output repository")
    if (
        torch.cuda.device_count() != 1
        or "H200" not in torch.cuda.get_device_name(0)
        or torch.cuda.get_device_capability()[0] != 9
    ):
        raise ValueError("One H200 is required")
    if BATCH != 98304:
        raise ValueError("Unexpected pilot batch")
    print(
        "ENV",
        torch.cuda.get_device_name(0),
        torch.__version__,
        torchao.__version__,
        flush=True,
    )
    if env.get("RESUME_REV"):
        get(repo, env["RESUME_REV"], root, ["fp8/*"])
    payloads = datasets(root)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = ProteinTransformer(Preset(), cs219=True, profiles=True).to(device)
    view = fp8_view(model).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, fused=True)
    offset = 0
    for i, dataset in enumerate(payloads):
        offset = train_stage(
            i, dataset, root, repo, deadline, model, view, opt, device, offset
        )
    if offset != 11222:
        raise ValueError("Different optimizer update count")
    report = compare(root)
    run = dict(
        sources=PINS,
        torch=str(torch.__version__),
        torchao=str(torchao.__version__),
        gpu=torch.cuda.get_device_name(0),
        batch=BATCH,
        steps=offset,
        seed=SEED,
        loss="mlm",
        code_revision=env["CODE_REV"],
        code_sha256=env["CODE_SHA"],
        projection_precision="dynamic FP8 E4M3 / E5M2",
        autocast="BF16",
        validation="native master model",
        training_seconds=sum(
            json.loads((root / "fp8" / s / "steps.jsonl").read_text().splitlines()[-1])[
                "elapsed_s"
            ]
            for s in ("first", "second")
        ),
    )
    (root / "comparison/run.json").write_text(json.dumps(run, indent=2))
    upload(
        repo,
        root / "comparison",
        "comparison",
        "Compare A100 and H200 masked prediction",
    )
    print("FP8_COMPLETE", json.dumps(report["final"]), flush=True)


if __name__ == "__main__":
    main()
