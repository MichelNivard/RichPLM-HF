"""Loss protocol shared by the CPU cohort planner and the trainer."""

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
LENGTH_GROUP = 16
DEFAULT_PADDED_TOKENS = 98_304
H200_PADDED_TOKENS = 147_456
PRIMARY = ("mlm", "joint")
OPTIONAL = ("distance", "tokens")
GEOMETRY = ("joint", "distance")
TOKEN_HEADS = ("joint", "tokens", "3di")
FOLDCOMP_WIDTHS = {"backbone_torsion": 3, "bond_angle": 3, "sidechain_torsion": 11}


def foldcomp_heads(names):
    """Use a stable order for initialization, DDP reductions and resuming runs."""
    names = tuple(names)
    if len(set(names)) != len(names) or set(names).difference(FOLDCOMP_WIDTHS):
        raise ValueError(f"expected distinct Foldcomp heads drawn from {tuple(FOLDCOMP_WIDTHS)}")
    return tuple(name for name in FOLDCOMP_WIDTHS if name in names)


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
