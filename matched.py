"""One arm of the 147,456-token H200 precision comparison. Run via launch_matched.py."""

import contextlib
import hashlib
import importlib.metadata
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
from fetch import sha256
from fp8_model import MLMView
from hf_train import read, upload
from model import Preset, ProteinTransformer
from objectives import step_loss
from protocol import LENGTH_GROUP, PROFILE_VERSION
from te_bench import build, fp8_count, sync_base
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
BATCH = 147456
RECIPES = {"fp8": "te_slim", "bf16": "bf16_compiled"}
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


def digest(weights):
    h = hashlib.sha256()
    for k, t in weights.items():
        h.update(k.encode())
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def save_progress(folder, repo, arm):
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory(dir=folder.parent) as td:
        tmp = Path(td)
        os.link(folder / "latest.pt", tmp / "latest.pt")
        for name in ("validation_curve.json", "steps.jsonl"):
            shutil.copyfile(folder / name, tmp / name)
        upload(repo, tmp, arm + "/" + folder.name, "Save " + arm + " recovery state")


def train_stage(
    i,
    payload,
    root,
    repo,
    deadline,
    model,
    view,
    opt,
    device,
    offset,
    arm,
    ctx,
    init_hash,
):
    data, valid, reference, fingerprint = payload
    name = ("first", "second")[i]
    directory = root / arm / name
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
    batch_digest = hashlib.sha256()
    for r in rows:
        batch_digest.update(len(r).to_bytes(8, "little"))
        batch_digest.update(r.tobytes())
    signature = dict(
        batch_hash=batch_digest.hexdigest(),
        init_hash=init_hash,
        arm="mlm",
        precision=arm,
        recipe=RECIPES[arm],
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
        if arm == "fp8":
            view.load_state_dict(ck["te_state"])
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
        if arm == "fp8":
            sync_base(view, model)
        curve.record(model, step, t, n)
        print(
            "VALIDATION", name, step, n, t, curve.points[-1]["masked_nll"], flush=True
        )

    if cursor == 0:
        measure(0)
        prev = (
            read(root / arm / "first/validation_curve.json")["points"][-1]
            if i
            else reference["points"][0]
        )
        if abs(curve.points[0]["masked_nll"] - prev["masked_nll"]) > 1e-4:
            raise ValueError("Unexpected initial validation score")
    if len(curve.points) != sum(m <= cursor for m in marks):
        raise ValueError("Incomplete validation history")
    begin = time.monotonic()

    def save(j):
        if arm == "fp8":
            sync_base(view, model)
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
                te_state=view.state_dict() if arm == "fp8" else None,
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
                with torch.autocast("cuda", dtype=torch.bfloat16), ctx():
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

            parts = forward_backward()
            if j == cursor + 1:
                if arm == "fp8" and fp8_count(view) != 4 * Preset().layers:
                    raise ValueError("TE FP8 inactive")
                if arm == "bf16":
                    from torch._dynamo.utils import counters

                    graphs = int(counters["stats"]["unique_graphs"])
                    if graphs < 1:
                        raise ValueError("No compiled graph")
                    print("COMPILED_GRAPHS", graphs, flush=True)
                else:
                    print("ACTIVE_FP8_PROJECTIONS", fp8_count(view), flush=True)
            torch.nn.utils.clip_grad_norm_(
                view.parameters(), 1.0, error_if_nonfinite=True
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
                    pending = pool.submit(save_progress, directory, repo, arm)
                    last = time.monotonic()
            if stop:
                break
        if pending:
            pending.result()
    if cursor == len(rows) and not final.exists():
        save(cursor)
    upload(
        repo, directory, arm + "/" + name, "Record " + name + " " + arm + " pilot stage"
    )
    if not final.exists() or len(curve.points) != len(PERCENT):
        raise TimeoutError("Resume from the saved state")
    return offset + len(rows)


def main():
    env = os.environ
    arm = env["PRECISION_ARM"]
    print("RECIPE", RECIPES[arm], flush=True)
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
    if env.get("RESUME_REV"):
        get(repo, env["RESUME_REV"], root, [arm + "/*"])
    payloads = datasets(root)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model = ProteinTransformer(Preset(), cs219=True, profiles=True).to(device)
    init_hash = digest(model.state_dict())
    if arm == "fp8":
        view, ctx = build(model, RECIPES[arm])
        sync_base(view, model)
        if digest(model.state_dict()) != init_hash:
            raise ValueError("Changed initial weights")
    else:
        view = MLMView(model, lambda m: m)
        ctx = contextlib.nullcontext
        for block in view.layers:
            block.compile(dynamic=True)
    view.train()
    opt = torch.optim.AdamW(view.parameters(), lr=3e-4, weight_decay=0.01, fused=True)
    torch.manual_seed(SEED)
    offset = 0
    for i, payload in enumerate(payloads):
        offset = train_stage(
            i,
            payload,
            root,
            repo,
            deadline,
            model,
            view,
            opt,
            device,
            offset,
            arm,
            ctx,
            init_hash,
        )
    meta = dict(
        sources=PINS,
        torch=str(torch.__version__),
        te=importlib.metadata.version("transformer-engine"),
        gpu=torch.cuda.get_device_name(0),
        batch=BATCH,
        steps=offset,
        seed=SEED,
        loss="mlm",
        code_revision=env["CODE_REV"],
        code_sha256=env["CODE_SHA"],
        recipe=RECIPES[arm],
        validation="native master model",
        init_hash=init_hash,
        training_seconds=sum(
            json.loads((root / arm / s / "steps.jsonl").read_text().splitlines()[-1])[
                "elapsed_s"
            ]
            for s in ("first", "second")
        ),
    )
    folder = root / arm / "metadata"
    folder.mkdir(exist_ok=True)
    (folder / "run.json").write_text(json.dumps(meta, indent=2))
    upload(repo, folder, arm + "/metadata", "Record " + arm + " training metadata")
    print("COMPLETE", arm, offset, ENDS[-1], flush=True)


if __name__ == "__main__":
    main()
