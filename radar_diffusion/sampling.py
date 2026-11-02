"""Full training-set permutations with a checkpointable consumed-batch cursor."""
from __future__ import annotations

import math

import torch
from torch.utils.data import Sampler


class FullEpochBatchSampler(Sampler[list[int]]):
    """Globally mix all training sequences, visiting each sample once per epoch.

    ``samples`` is the entire dataset length, not one sequence's window count.
    Shuffle whole sample indices before batching; a sample's temporal context
    and paired target are kept intact. Retain the final short batch.

    Iterating only dispatches indices. The trainer calls ``advance`` after a
    successful optimizer step, so worker prefetch cannot advance saved progress.
    """

    def __init__(self, samples: int, batch_size: int, seed: int = 0):
        if samples < 1 or batch_size < 1:
            raise ValueError('samples and batch_size must be positive')
        self.samples = int(samples)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0  # Number of fully consumed epochs.
        self.batch_in_epoch = 0

    @property
    def batches_per_epoch(self):
        return math.ceil(self.samples / self.batch_size)

    def __len__(self):
        return self.batches_per_epoch - self.batch_in_epoch

    def __iter__(self):
        epoch, first_batch = self.epoch, self.batch_in_epoch
        generator = torch.Generator().manual_seed(self.seed + epoch)
        order = torch.randperm(self.samples, generator=generator).tolist()
        for batch in range(first_batch, self.batches_per_epoch):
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
                    batch_in_epoch=self.batch_in_epoch)

    def load_state_dict(self, state):
        if state.get('type') != 'shuffle_without_replacement_v1':
            raise ValueError('Unsupported training sampler state')
        if int(state['samples']) != self.samples:
            raise ValueError('Resume training sample count differs')
        epoch, cursor = int(state['epoch']), int(state['batch_in_epoch'])
        if int(state['batch_size']) != self.batch_size and cursor:
            raise ValueError('Keep the checkpoint batch-size when resuming within an epoch')
        if epoch < 0 or not 0 <= cursor < self.batches_per_epoch:
            raise ValueError('Invalid training sampler epoch/cursor')
        self.seed, self.epoch, self.batch_in_epoch = int(state['seed']), epoch, cursor
