"""Archive an explicit source list on a private Hub model and submit a pinned HF Job."""

from pathlib import Path
import hashlib
import tempfile
import tarfile
from huggingface_hub import HfApi, get_token
from protocol import DEFAULT_MODEL_SIZE, RUN_CONTEXT

PRICES = {"cpu-xl": 16667, "rtx-pro-6000": 45833, "a100-large": 41667, "l40sx1": 30000, "h200": 83333}
SOURCE = Path(__file__).resolve().parent
BASE = "batches benchmarks budget cohort fetch geometry model objectives pack parallel profiles protocol screen sweep train uniref validation hf_pool hf_holdout hf_prepare".split()
BOOTSTRAP = """set -eu
export RICHPLM_START_EPOCH=$(date +%s)
mkdir -p /work/project
cd /work/project
python -u - <<'PYDISK'
import os,shutil
free = shutil.disk_usage("/work").free
print("AVAILABLE_DISK_GB", round(free/1e9,2), flush=True)
if free < int(os.environ["DISK_GB"])*10**9:
    raise SystemExit("Insufficient temporary storage")
PYDISK
python -m pip install -q --disable-pip-version-check --retries 5 huggingface_hub==2.7.0
python -u - <<'PYSTAGE'
import os,tarfile,hashlib
from huggingface_hub import hf_hub_download
p=hf_hub_download(os.environ["OUTPUT_REPO"],"source/"+os.environ["PHASE"]+".tar.gz",revision=os.environ["CODE_REV"])
with open(p,"rb") as f:
    if hashlib.sha256(f.read()).hexdigest()!=os.environ["CODE_SHA"]:
        raise SystemExit("Source checksum mismatch")
with tarfile.open(p) as t:
    t.extractall(".",filter="data")
PYSTAGE
exec bash "hf_$PHASE.sh"
"""


def stage(repo, phase, *, mmseqs=None, catalog=None):
    api = HfApi()
    info = api.model_info(repo)
    if not info.private or api.whoami()["name"] != repo.split("/")[0]:
        raise ValueError("Use a private, personal output repo")
    files = {x + ".py": SOURCE / (x + ".py") for x in BASE}
    files["hf_" + phase + ".sh"] = SOURCE / ("hf_" + phase + ".sh")
    if phase == "cpu":
        files.update(
            {
                "tools/mmseqs": Path(mmseqs).resolve(),
                "catalog/manifest.json": Path(catalog) / "manifest.json",
                "catalog/holdout.fasta": Path(catalog) / "holdout.fasta",
            }
        )
    elif phase == "gpu":
        for n in ("hf_calibrate.py", "hf_train.py", "hf_compare.py", "attention_audit.py"):
            files[n] = SOURCE / n
    elif phase == "u90":
        files["hf_u90.sh"] = SOURCE / "hf90.sh"
        for n in ("uniref90.py", "hf90.py", "hf_train.py", "muon.py", "packed.py"):
            files[n] = SOURCE / n
    else:
        raise ValueError(phase)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / (phase + ".tar.gz")
        with tarfile.open(dest, "w:gz") as t:
            for name, path in sorted(files.items()):
                if not path.is_file():
                    raise FileNotFoundError(path)
                t.add(path, arcname=name, recursive=False)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        rev = api.upload_file(
            path_or_fileobj=dest,
            path_in_repo="source/" + dest.name,
            repo_id=repo,
            parent_commit=info.sha,
            commit_message="Pin " + phase.upper() + " runner and inputs",
        )
        print("Source revision", rev.oid, digest, flush=True)
        return rev.oid, digest


def check_price(hw, flavor):
    if hw.unit_label != "minute" or not 0 < hw.unit_cost_micro_usd <= PRICES[flavor]:
        raise ValueError("Review changed hardware pricing")


def submit(
    repo,
    phase,
    rev,
    digest,
    minutes,
    *,
    pack_rev=None,
    resume_rev=None,
    gpu_flavor="rtx-pro-6000",
    profiles=False,
    rows=None,
    counts=None,
    size=DEFAULT_MODEL_SIZE,
):
    api = HfApi()
    ns = repo.split("/")[0]
    if api.whoami()["name"] != ns or not api.model_info(repo).private:
        raise ValueError("Check your account and output visibility")
    gpu = phase in ("gpu", "u90")
    if phase not in ("cpu", "gpu", "u90") or minutes < 1 or minutes > (478 if gpu else 115):
        raise ValueError("Time limit out of range")
    if gpu_flavor not in PRICES or gpu_flavor == "cpu-xl":
        raise ValueError("Unsupported GPU")
    flavor = gpu_flavor if gpu else "cpu-xl"
    hw = next(h for h in api.list_jobs_hardware() if h.name == flavor)
    check_price(hw, flavor)
    if api.get_credits().balance_usd < (minutes + 2) * hw.unit_cost_usd:
        raise ValueError("Insufficient available credits")
    env = dict(
        OUTPUT_REPO=repo,
        CODE_REV=rev,
        CODE_SHA=digest,
        PHASE=phase,
        HF_HOME="/work/hf",
        HF_HUB_DOWNLOAD_TIMEOUT="240",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        OMP_NUM_THREADS="2" if gpu else "14",
        OPENBLAS_NUM_THREADS="1",
        DISK_GB="45" if gpu else "110",
        PYTHONUNBUFFERED="1",
        TIME_LIMIT_MIN=str(minutes),
    )
    if phase == "u90":
        if flavor != "h200" or not rows or not counts:
            raise ValueError("Expected H200, a training count and loss selection")
        if size not in RUN_CONTEXT:
            raise ValueError("Unsupported UniRef90 size")
        env.update(MODEL_SIZE=size, TRAIN_ROWS=str(rows), LOSS_COUNTS=" ".join(map(str, counts)),
                   RESUME_REV=resume_rev or "")
    elif gpu:
        if profiles:
            raise ValueError("GPU runs inherit profile settings from the prepared pack")
        if not pack_rev:
            raise ValueError("Provide the prepared data revision")
        env.update(PACK_REV=pack_rev, RESUME_REV=resume_rev or "")
    else:
        env["RICHPLM_PROFILES"] = "1" if profiles else "0"
    image = (
        "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"
        if gpu
        else "python:3.12-bookworm"
    )
    bootstrap = BOOTSTRAP
    if flavor == "h200":
        image = "nvcr.io/nvidia/pytorch:25.06-py3"
        bootstrap = "unset PIP_CONSTRAINT\n" + bootstrap
        env["TORCHINDUCTOR_COMPILE_THREADS"] = "4"
    job = api.run_job(
        image=image,
        command=["bash", "-ec", bootstrap],
        flavor=flavor,
        env=env,
        secrets={"HF_TOKEN": get_token()},
        timeout=str(minutes) + "m",
        scheduling_timeout="6h" if gpu else "30m",
        attempts=1,
        name="richplm-uniref90" if phase == "u90" else "richplm-1m-" + phase,
        namespace=ns,
    )
    print("Job", job.url, job.status.stage, flush=True)
    return job
