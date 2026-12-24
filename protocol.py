"""Shared model, context and loss settings for CPU preparation and training."""

from typing import NamedTuple


# v1: legacy distance loss. v2: equal-weight distances, masked 3Di.
# v3: equal-weight distances, 3Di at every labeled residue.
# v4: add independent dense CS219 supervision to the joint arm.
# v9 and v10 share two squared log-distance errors. Only the global target
# is capped at 64 Å. The long-range target and both predictions are uncapped.
LOSS_VERSION = 9  # Five joint terms without companion profiles.
PROFILE_VERSION = 10  # Seven joint terms with both profile KL losses.
CURRENT_VERSIONS = (LOSS_VERSION, PROFILE_VERSION)
PROFILE_NAMES = ("aa", "three_di")
PROFILE_K = 4.0
GLOBAL_CAP_A = 64.0
CS219_STATES = 219
BUCKETS = (64, 128, 192, 256, 384, 512)
CONTEXTS = (512, 768, 1024)
DEFAULT_CONTEXT = 512
DEFAULT_MODEL_SIZE = "100m"
LENGTH_GROUP = 16
DEFAULT_PADDED_TOKENS = 98_304
H200_PADDED_TOKENS = 147_456
# The two historical arm names are internal. The public experiment selects
# the number of objectives, including separate global and long-range terms.
LOSS_COUNTS = (1, 5, 8)
RUN_CONTEXT = {"100m": 512, "400m": 768, "600m": 1024, "1b": 1024}
PRIMARY = ("mlm", "joint")
OPTIONAL = ("distance", "tokens")
GEOMETRY = ("joint", "distance")
TOKEN_HEADS = ("joint", "tokens", "3di")
FOLDCOMP_WIDTHS = {"backbone_torsion": 3, "bond_angle": 3, "sidechain_torsion": 11}


def loss_recipe(count):
    """Return the encoder arm, optional angle targets and fixed MLM coefficient."""
    if count not in LOSS_COUNTS:
        raise ValueError(f"choose from {LOSS_COUNTS}")
    return (
        "mlm" if count == 1 else "joint",
        tuple(FOLDCOMP_WIDTHS) if count == 8 else (),
        1.0 if count == 1 else 0.2,
    )


def foldcomp_heads(names):
    """Use a stable order for initialization, DDP reductions and resuming runs."""
    names = tuple(names)
    if len(set(names)) != len(names) or set(names).difference(FOLDCOMP_WIDTHS):
        raise ValueError(f"expected distinct Foldcomp heads drawn from {tuple(FOLDCOMP_WIDTHS)}")
    return tuple(name for name in FOLDCOMP_WIDTHS if name in names)


class ModelSpec(NamedTuple):
    layers: int
    width: int
    padded_tokens: int
    peak_lr: float = 3e-4
    engram_width: int = 64
    muon_peak: float = 0.012


# Keep the size registry usable on prep nodes without importing PyTorch.
MODEL_SPECS = {
    "100m": ModelSpec(16, 768, DEFAULT_PADDED_TOKENS),
    "200m": ModelSpec(16, 1024, 49_152),
    "400m": ModelSpec(32, 1024, 46_080),
    "600m": ModelSpec(32, 1280, 36_864, peak_lr=2.4e-4, engram_width=128),
    "1b": ModelSpec(36, 1536, 23_040, peak_lr=8e-5, engram_width=128, muon_peak=0.004),
}

# The original --arm workflow has its own frozen packs and AdamW-only schedules.
LEGACY_BATCH = {"400m": 30_720, "600m": 24_576, "1b": 15_360}
LEGACY_LR = {"600m": 3e-4, "1b": 1e-4}


def speedrun_settings(size, backend):
    """Common to all matched loss counts, calibration and resume."""
    spec = MODEL_SPECS[size]
    return dict(engram=True, engram_width=spec.engram_width, dropout=0.0,
                optimizer="muon-grouped-adamw-v1", muon_peak=spec.muon_peak,
                backend=backend)


def model_batch(size, *, legacy=False):
    default = MODEL_SPECS[size].padded_tokens
    return LEGACY_BATCH.get(size, default) if legacy else default


def model_peak_lr(size, *, legacy=False):
    default = MODEL_SPECS[size].peak_lr
    return LEGACY_LR.get(size, default) if legacy else default


def context_buckets(context):
    if type(context) is not int or context not in CONTEXTS:
        raise ValueError(f"unsupported context {context!r}, choose from {CONTEXTS}")
    return BUCKETS + tuple(range(DEFAULT_CONTEXT + 128, context + 1, 128))


def pack_context(manifest):
    context = manifest.get("max_length", DEFAULT_CONTEXT)
    context_buckets(context)
    return context


def pack_model_size(manifest):
    size = manifest.get("model_size", DEFAULT_MODEL_SIZE)
    if size not in MODEL_SPECS:
        raise ValueError(f"unsupported model size {size!r}")
    return size


def model_settings(manifest):
    """Missing fields describe a historical 100m, 512-position run."""
    size = pack_model_size(manifest)
    context = pack_context(manifest)
    lr = model_peak_lr(size, legacy=manifest.get("selection", {}).get("kind") != "uniref90")
    if manifest.get("peak_lr", lr) != lr:
        raise ValueError("peak learning rate does not match model size")
    return dict(model_size=size, max_length=context, peak_lr=lr)


def check_model_settings(manifest):
    """Reject incompatible production configurations before reserving GPUs."""
    settings = model_settings(manifest)
    selection = manifest.get("selection", {})
    if selection.get("kind") == "production" or (
        selection.get("kind") == "calibration" and "settings" in selection
    ):
        if model_settings(selection["settings"]) != settings:
            raise ValueError("model size, context or learning rate differ from calibration")
    return settings


def is_h200(gpu: str) -> bool:
    return "H200" in gpu.upper()


def compile_mode(gpu: str, compiled: bool) -> str:
    """Hopper trials compile repeated blocks with dynamic batch shapes."""
    if not compiled:
        return "eager"
    return "blocks" if is_h200(gpu) or "H100" in gpu.upper() else "encoder"


def pack_loss_version(manifest):
    """Choose five losses unless preparation or a frozen plan selected seven."""
    if "cs219_states" not in manifest:
        # Early ProstT5 packs have no evolutionary track.
        return 3
    if manifest["cs219_states"] != CS219_STATES:
        raise ValueError("unexpected CS219 alphabet")
    selection = manifest.get("selection", {})
    frozen = selection.get("settings", {}).get("loss_version")
    # Older packs can contain PSSMs even when we want a fresh five-loss run.
    # Honour an existing production recipe without inferring one from files.
    version = manifest.get("joint_loss_version", LOSS_VERSION)
    if selection.get("kind") == "production" and frozen in CURRENT_VERSIONS:
        if "joint_loss_version" in manifest and frozen != version:
            raise ValueError("joint loss version conflicts with the frozen plan")
        version = frozen
    if version not in CURRENT_VERSIONS:
        raise ValueError("unsupported joint loss version")
    if version == PROFILE_VERSION and not manifest.get("profiles"):
        raise ValueError("seven losses require the AA and 3Di profiles")
    return version


def residue_histogram(aa, labels, states=20):
    """Count AA/target co-occurrences, omitting undefined labels."""
    import numpy as np

    labeled = labels < states
    pairs = aa[labeled].astype(np.int32) * states + labels[labeled]
    return np.bincount(pairs, minlength=20 * states).reshape(20, states)
