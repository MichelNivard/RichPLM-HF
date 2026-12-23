"""One-node data parallelism over whole proteins in a shared optimizer batch."""

import torch
import torch.distributed as dist
from objectives import LOSS_VERSION, step_loss


class ShardedObjective(torch.nn.Module):
    def __init__(self, encoder, args, rank, world, loss_version=LOSS_VERSION):
        super().__init__()
        self.encoder = encoder
        self.arm = args.arm
        self.mlm_weight = getattr(args, "mlm_weight", None)
        self.seed = args.seed
        self.pairs = args.pairs
        self.loss_version = loss_version
        self.shard = rank, world

    def forward(self, batch, step):
        return step_loss(
            self.encoder,
            batch,
            self.arm,
            self.seed,
            step,
            self.pairs,
            loss_version=self.loss_version,
            shard=self.shard,
            mlm_weight=self.mlm_weight,
        )


def rank_rng(device):
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def checkpoint_rng(device, world):
    local = rank_rng(device)
    states = [None] * world if dist.get_rank() == 0 else None
    dist.gather_object(local, states, dst=0)
    return states
