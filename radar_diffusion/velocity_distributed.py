"""Distributed launch, exact global batches, and rank-zero filesystem actions."""
import math
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler

from .train import _init_distributed, resolve_device


def init_runtime(args):
    info = _init_distributed(args)
    if info is None:
        return dict(device=resolve_device(args.device), rank=0, world_size=1,
                    local_rank=0, distributed=False)
    return dict(info, distributed=True)


def close_runtime():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def rank0_call(fn, runtime):
    """Propagate rank-zero results/errors, including output collision checks."""
    if not runtime['distributed']:
        return fn()
    result = [None]
    if runtime['rank'] == 0:
        try:
            result[0] = (True, fn())
        except Exception as exc:
            result[0] = (False, f'{type(exc).__name__}: {exc}')
    dist.broadcast_object_list(result, src=0)
    ok, value = result[0]
    if not ok:
        raise RuntimeError(f'Rank-zero action failed: {value}')
    return value


def sum_totals(totals, device, runtime):
    if runtime and runtime['distributed']:
        keys = list(totals)
        values = torch.tensor([totals[k] for k in keys], dtype=torch.float64, device=device)
        dist.all_reduce(values)
        totals = {k: (int(v) if isinstance(totals[k], int) else v)
                  for k, v in zip(keys, values.cpu().tolist())}
    return totals


class PaddedMixedDataset(Dataset):
    """The sentinel supplies a forward graph but never contributes loss/metrics."""
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset) + 1

    def __getitem__(self, index):
        valid = index != len(self.dataset)
        item = dict(self.dataset[index if valid else 0])
        item['sample_valid'] = valid
        return item


class ExactGlobalBatchSampler(Sampler):
    """One shared shuffle; partition each global batch without duplicate losses.

    A small final batch gives idle ranks one masked sentinel, so every rank
    participates in exactly the same number of forward/backward collectives.
    """
    def __init__(self, size, global_batch_size, rank, world_size, seed):
        if size < 1 or global_batch_size < world_size or global_batch_size % world_size:
            raise ValueError('Global --batch-size must be >= and divisible by world size')
        self.size, self.global_batch_size = size, global_batch_size
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.epoch = 0

    def __len__(self):
        return math.ceil(self.size / self.global_batch_size)

    def __iter__(self):
        indices = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist()
        local = self.global_batch_size // self.world_size
        for start in range(0, self.size, self.global_batch_size):
            block = indices[start:start + self.global_batch_size]
            own = block[self.rank * local:(self.rank + 1) * local]
            yield own or [self.size]
