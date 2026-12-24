"""One private H200 job. Rebuild the same bounded UniRef90 pack on each resume."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from fetch import sha256
from hf_train import HERE, SAVE_MARGIN, checkpoint, read, run, upload
from protocol import DEFAULT_MODEL_SIZE, RUN_CONTEXT, model_batch, model_peak_lr, speedrun_settings

VALID = 5_000
BACKEND = "mixed"


def train(repo, pack, folder, count, deadline, size=DEFAULT_MODEL_SIZE):
    minutes = (deadline - time.time() - SAVE_MARGIN) / 60
    if minutes <= 0:
        raise RuntimeError("Checkpoint upload reserve reached. Use --resume")
    cmd = [
        sys.executable, "-u", str(HERE / "train.py"), str(pack), str(folder),
        "--losses", str(count), "--model-size", size, "--backend", BACKEND,
        "--padded-tokens", str(model_batch(size)), "--minutes", str(minutes),
        "--save-every", "250", "--log-every", "25",
    ]
    print("TRAIN", count, "losses", round(minutes, 1), "min until reserve", flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        child = subprocess.Popen(cmd)
        last = time.monotonic()
        task = None
        try:
            while child.poll() is None:
                time.sleep(3)
                if (time.monotonic() - last >= 600 and (folder / "latest.pt").is_file()
                        and (task is None or task.done())):
                    if task:
                        task.result()
                    task = pool.submit(checkpoint, repo, folder)
                    last = time.monotonic()
            if task:
                task.result()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
    if folder.is_dir():
        upload(repo, folder, "runs/" + folder.name, f"Save {count}-loss UniRef90 run")
    if child.returncode:
        raise RuntimeError(f"Trainer exited with code {child.returncode}")
    if not (folder / "final.pt").exists():
        raise RuntimeError("Partial progress saved. Use --resume")


def verify(folder, plan, count):
    import torch

    from model import Preset, checkpoint_engram_width

    ck = torch.load(folder / "final.pt", map_location="cpu", mmap=True, weights_only=True)
    step, tokens, epoch, cursor, rows = ck["position"]
    curve = read(folder / "validation_curve.json")
    point = curve["points"][-1]
    sig = ck["signature"]
    recipe = plan["recipe"]
    preset = Preset.for_size(plan["size"], plan["context"]).to_dict()
    if (
        (epoch, cursor, tokens, rows) != (0, step, plan["tokens"], plan["rows"])
        or sig != curve["signature"]
        or ck["architecture"] != preset or sig["preset"] != preset
        or (plan["size"] != DEFAULT_MODEL_SIZE and sig.get("peak_lr") != plan["peak_lr"])
        or any(sig.get(key) != value for key, value in recipe.items())
        or checkpoint_engram_width(ck["model_state_dict"], sig) != recipe["engram_width"]
        or sig["losses"] != count
        or sig["batch"] != plan["batch"]
        or sig["pack"] != plan["pack"]
        or sig["geo"] != plan["geo"]
        or (point["step"], point["tokens"], point["proteins"]) != (step, tokens, rows)
    ):
        raise ValueError(f"Incomplete or mismatched {count}-loss run")
    return dict(steps=step, mask_hash=curve["mask_hash"], masked_nll=point["masked_nll"])


def main(root=Path("/work")):
    from huggingface_hub import HfApi, snapshot_download

    env = os.environ
    deadline = float(env["RICHPLM_START_EPOCH"]) + 60 * int(env["TIME_LIMIT_MIN"])
    repo = env["OUTPUT_REPO"]
    if not HfApi().model_info(repo).private:
        raise ValueError("A private output repository is required")
    counts = [int(x) for x in env["LOSS_COUNTS"].split()]
    rows = int(env["TRAIN_ROWS"])
    size = env.get("MODEL_SIZE", DEFAULT_MODEL_SIZE)
    context = RUN_CONTEXT[size]
    pack, runs = root / "pack", root / "runs"
    runs.mkdir(exist_ok=True)
    if env.get("RESUME_REV"):
        snapshot_download(repo_id=repo, revision=env["RESUME_REV"], local_dir=root,
                          allow_patterns="runs/*", max_workers=4)
    run("uniref90.py", pack, "--limit", rows + VALID, "--valid", VALID, "--context", context)
    manifest = read(pack / "manifest.json")
    if (manifest["max_length"] != context or manifest["splits"]["train"]["proteins"] != rows
            or manifest["splits"]["valid"]["proteins"] != VALID):
        raise ValueError("Unexpected UniRef90 split sizes")
    plan = dict(
        code=env["CODE_REV"], counts=counts, rows=rows, size=size, context=context,
        batch=model_batch(size), peak_lr=model_peak_lr(size), recipe=speedrun_settings(size, BACKEND),
        tokens=manifest["splits"]["train"]["tokens"],
        pack=sha256(pack / "manifest.json"), geo=sha256(pack / "geometry/manifest.json"),
    )
    path = runs / "plan.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("Resume pack or plan changed")
    else:
        if any(runs.iterdir()):
            raise ValueError("Run artifacts present without a plan")
        path.write_text(json.dumps(plan, indent=2))
        shutil.copyfile(pack / "manifest.json", runs / "manifest.json")
        shutil.copyfile(pack / "geometry/manifest.json", runs / "geometry.json")
        upload(repo, runs, "runs", "Freeze matched UniRef90 pack and training plan")

    results = {}
    for count in counts:
        folder = runs / str(count)
        if not (folder / "final.pt").is_file():
            train(repo, pack, folder, count, deadline, size)
        results[count] = verify(folder, plan, count)
    if len({(r["steps"], r["mask_hash"]) for r in results.values()}) != 1:
        raise ValueError("Validation panels or training steps differ between arms")
    summary = json.dumps(dict(plan=plan, results=results), indent=2)
    print(summary, flush=True)
    HfApi().upload_file(repo_id=repo, path_or_fileobj=summary.encode(),
                        path_in_repo="runs/summary.json",
                        commit_message="Compare fixed-mask MLM losses across UniRef90 arms")


if __name__ == "__main__":
    main()
