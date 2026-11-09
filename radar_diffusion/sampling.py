"""Full training-set permutations with a checkpointable consumed-batch cursor."""
from __future__ import annotations

import math

import torch
from torch.utils.data import Sampler


class FullEpochBatchSampler(Sampler[list[int]]):
    """Globally mix all training sequences, visiting each sample once per epoch.

    ``samples`` is the entire dataset length, not one sequence's window count.
    Shuffle whole sample indices before batching; a sample's temporal context
    and paired target are kept intact. Single-process mode retains the final
    short batch. Distributed mode splits each global batch of
    ``batch_size * world_size`` samples into one contiguous shard per rank and
    drops the final incomplete global batch, so every rank executes the same
    number of optimizer steps.

    Iterating only dispatches indices. The trainer calls ``advance`` after a
    successful optimizer step, so worker prefetch cannot advance saved progress.
    """

    def __init__(self, samples: int, batch_size: int, seed: int = 0, *,
                 rank: int = 0, world_size: int = 1, distributed: bool = False):
        if samples < 1 or batch_size < 1:
            raise ValueError('samples and batch_size must be positive')
        if world_size < 1:
            raise ValueError('world_size must be positive')
        if not 0 <= rank < world_size:
            raise ValueError('rank must be in [0, world_size)')
        self.samples = int(samples)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.distributed = bool(distributed)
        self.epoch = 0  # Number of fully consumed epochs.
        self.batch_in_epoch = 0
        self.global_batch_size = self.batch_size * self.world_size
        if self.distributed:
            self._batches_per_epoch = self.samples // self.global_batch_size
            if self._batches_per_epoch < 1:
                raise ValueError('global batch size exceeds the training sample count')
            self.covered_samples = self._batches_per_epoch * self.global_batch_size
            self.dropped_samples = self.samples - self.covered_samples
        else:
            self._batches_per_epoch = math.ceil(self.samples / self.batch_size)
            self.covered_samples = self.samples
            self.dropped_samples = 0

    @property
    def batches_per_epoch(self):
        return self._batches_per_epoch

    def __len__(self):
        return self.batches_per_epoch - self.batch_in_epoch

    def __iter__(self):
        epoch, first_batch = self.epoch, self.batch_in_epoch
        generator = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.randperm(self.samples, generator=generator).tolist()
        for batch in range(first_batch, self.batches_per_epoch):
            if self.distributed:
                start = batch * self.global_batch_size + self.rank * self.batch_size
            else:
                start = batch * self.batch_size
            yield order[start:start + self.batch_size]

    def advance(self):
        self.batch_in_epoch += 1
        if self.batch_in_epoch == self.batches_per_epoch:
            self.epoch += 1
            self.batch_in_epoch = 0

    def state_dict(self):
        return dict(type='shuffle_without_replacement_v1', samples=self.samples,
                    batch_size=self.batch_size, seed=self.seed, epoch=self.epoch,
                    batch_in_epoch=self.batch_in_epoch, rank=self.rank,
                    world_size=self.world_size, distributed=self.distributed)

    def load_state_dict(self, state):
        if state.get('type') != 'shuffle_without_replacement_v1':
            raise ValueError('Unsupported training sampler state')
        if int(state['samples']) != self.samples:
            raise ValueError('Resume training sample count differs')
        if int(state.get('world_size', 1)) != self.world_size:
            raise ValueError('Resume world size differs from checkpoint')
        if bool(state.get('distributed', False)) != self.distributed:
            raise ValueError('Resume distributed mode differs from checkpoint')
        epoch, cursor = int(state['epoch']), int(state['batch_in_epoch'])
        if int(state['batch_size']) != self.batch_size and cursor:
            raise ValueError('Keep the checkpoint batch-size when resuming within an epoch')
        if epoch < 0 or not 0 <= cursor < self.batches_per_epoch:
            raise ValueError('Invalid training sampler epoch/cursor')
        self.seed, self.epoch, self.batch_in_epoch = int(state['seed']), epoch, cursor
