"""Rank-sharded sampling and two-process DDP plumbing."""
from __future__ import annotations

import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from radar_diffusion.sampling import FullEpochBatchSampler
from radar_diffusion.train import _DDPTrainingModule


def _collect(sampler):
    return [batch for batch in sampler]


def test_rank_batches_cover_each_global_batch_once():
    samples, batch_size, world_size = 40, 4, 2
    samplers = [
        FullEpochBatchSampler(samples, batch_size, seed=7, rank=rank,
                              world_size=world_size, distributed=True)
        for rank in range(world_size)
    ]
    for sampler in samplers:
        assert sampler.global_batch_size == 8
        assert sampler.batches_per_epoch == 5
        assert sampler.dropped_samples == 0
        assert all(len(batch) == batch_size for batch in _collect(sampler))
    seen = [index for sampler in samplers
            for batch in _collect(sampler) for index in batch]
    assert len(seen) == samples
    assert sorted(seen) == list(range(samples))


def test_distributed_sampler_drops_only_the_incomplete_global_batch():
    samples, batch_size, world_size = 43, 4, 2
    samplers = [
        FullEpochBatchSampler(samples, batch_size, seed=7, rank=rank,
                              world_size=world_size, distributed=True)
        for rank in range(world_size)
    ]
    assert samplers[0].batches_per_epoch == 5
    assert samplers[0].covered_samples == 40
    assert samplers[0].dropped_samples == 3
    seen = [index for sampler in samplers
            for batch in _collect(sampler) for index in batch]
    assert len(seen) == 40
    assert len(set(seen)) == 40
    assert len(set(range(samples)) - set(seen)) == 3


def test_distributed_sampler_resume_keeps_world_size_and_cursor():
    sampler = FullEpochBatchSampler(40, 4, seed=7, rank=0, world_size=2, distributed=True)
    next(iter(sampler))
    sampler.advance()
    state = sampler.state_dict()
    resumed = FullEpochBatchSampler(40, 4, seed=7, rank=1, world_size=2, distributed=True)
    resumed.load_state_dict(state)
    assert resumed.epoch == 0
    assert resumed.batch_in_epoch == 1
    assert len(resumed) == sampler.batches_per_epoch - 1
    with pytest.raises(ValueError, match='world size'):
        FullEpochBatchSampler(40, 4, seed=7, rank=0, world_size=1).load_state_dict(state)
    with pytest.raises(ValueError, match='global batch size'):
        FullEpochBatchSampler(3, 4, seed=7, rank=0, world_size=2, distributed=True)


class _ToyLossModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3, bias=False)

    def loss(self, features, points, mask, counts, *, generator=None):
        del mask, counts, generator
        return {"loss": (self.linear(features) - points).square().mean()}


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _ddp_worker(rank, world_size, port, queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = _ToyLossModel()
        wrapped = DistributedDataParallel(_DDPTrainingModule(model))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        features = torch.full((4, 3), float(rank + 1))
        points = torch.zeros(4, 3)
        mask = torch.ones(4, dtype=torch.bool)
        counts = torch.full((4,), 4, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = wrapped(features, points, mask, counts)
        loss.backward()
        optimizer.step()
        gathered = [torch.zeros_like(model.linear.weight) for _ in range(world_size)]
        dist.all_gather(gathered, model.linear.weight.detach())
        if rank == 0:
            queue.put([tensor.tolist() for tensor in gathered])
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="run the gloo smoke test on Linux")
def test_two_process_ddp_updates_are_synchronized():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo is unavailable")
    import torch.multiprocessing as mp
    context = mp.get_context("spawn")
    queue = context.Queue()
    mp.spawn(_ddp_worker, args=(2, _free_port(), queue), nprocs=2, join=True)
    gathered = queue.get(timeout=10)
    torch.testing.assert_close(
        torch.tensor(gathered[0]), torch.tensor(gathered[1]), atol=1e-7, rtol=1e-6
    )
