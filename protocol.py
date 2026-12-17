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
PRIMARY = ("mlm", "joint")
OPTIONAL = ("distance", "tokens")
GEOMETRY = ("joint", "distance")
TOKEN_HEADS = ("joint", "tokens", "3di")


def pack_loss_version(manifest):
    """Earlier ProstT5 packs have no evolutionary track."""
    if "cs219_states" not in manifest:
        return 3
    if manifest["cs219_states"] != CS219_STATES:
        raise ValueError("unexpected CS219 alphabet")
    return PROFILE_VERSION if "profiles" in manifest else LOSS_VERSION


def residue_histogram(aa, labels, states=20):
    """Count AA/target co-occurrences, omitting undefined labels."""
    import numpy as np

    labeled = labels < states
    pairs = aa[labeled].astype(np.int32) * states + labels[labeled]
    return np.bincount(pairs, minlength=20 * states).reshape(20, states)
