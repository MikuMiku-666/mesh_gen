"""CPU/Gloo regressions for exact mixed-velocity global batches and DDP.

These tests use synthetic points only; run them on the server with pytest.
"""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import copy
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Subset

from radar_diffusion.train_velocity_mixed import _VelocityForward, run_mixed_epoch
from radar_diffusion.velocity import VelocityBranch, VelocityConfig
from radar_diffusion.velocity_distributed import ExactGlobalBatchSampler, PaddedMixedDataset, rank0_call
from radar_diffusion.velocity_generated import collate_mixed_velocity


class _Points(Dataset):
    def __init__(self, size=5, inactive=()):
        self.size, self.inactive = size, set(inactive)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        n = 0 if index in self.inactive else 1 + index % 2
        points = torch.zeros(n, 3)
        if n:
            points[:, 0] = torch.arange(n) * .02 + .01
        features = torch.zeros(1, 173)
        features[0, 0] = index * .1
        surface = torch.zeros(2, 22)
        surface[:, 15:18] = torch.tensor([0., 0., -2.])
        surface[:, 18] = .1
        return dict(sequence=f's{index}', frame_index=index, features=features,
                    points=points, counts=torch.tensor(n), center=torch.zeros(3),
                    velocity=torch.full((n,), .1 + index * .05), surface_features=surface,
                    generated_points=points + .005)


class _Conditioner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(12, dtype=torch.float32) * .01)

    def _prepare_condition(self, features, **kwargs):
        global_feature = self.weight[None] + features[:, 0, :1] * .02
        return SimpleNamespace(global_feature=global_feature,
                               geometry_tokens=global_feature[:, None])


def _args():
    return SimpleNamespace(no_progress=True, knn_k=4, knn_radius_m=.2,
                           knn_sigma_m=.1, gt_weight=.5)


def test_exact_global_sampler_covers_tail_once_and_rotates_shuffle():
    samplers = [ExactGlobalBatchSampler(5, 4, rank, 2, 19) for rank in range(2)]
    batches = [list(sampler) for sampler in samplers]
    assert [len(row) for row in batches] == [2, 2]
    assert batches[1][-1] == [5]  # The fifth valid example belongs to rank zero.
    real = [index for rank in batches for block in rank for index in block if index != 5]
    assert sorted(real) == list(range(5))
    assert len(real) == len(set(real))
    combined = [a + [i for i in b if i != 5] for a, b in zip(*batches)]
    assert combined == list(ExactGlobalBatchSampler(5, 4, 0, 1, 19))
    samplers[0].epoch = 1
    expected_order = torch.randperm(5, generator=torch.Generator().manual_seed(20)).tolist()
    assert list(samplers[0]) == [expected_order[:2], expected_order[4:]]
    with pytest.raises(ValueError, match='Global'):
        ExactGlobalBatchSampler(5, 3, 0, 2, 19)


def test_dummy_items_have_no_gt_or_generated_supervision():
    dataset = PaddedMixedDataset(_Points())
    batch = collate_mixed_velocity([dataset[0], dataset[5]])
    assert batch['sample_valid'].tolist() == [True, False]
    assert batch['mask'][0].any() and batch['generated_mask'][0].any()
    assert not batch['mask'][1].any() and not batch['generated_mask'][1].any()


def _ddp_worker(rank, init_file, output):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=Path(init_file).resolve().as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        runtime = dict(rank=rank, world_size=2, local_rank=rank, device=torch.device('cpu'), distributed=True)
        # All valid examples in rank one's first batch have no labels. Rank one
        # also receives a dummy in the final batch: it must still reduce gradients.
        first_rank_one = list(ExactGlobalBatchSampler(5, 4, 1, 2, 19))[0]
        dataset = _Points(inactive=first_rank_one)
        base = _Conditioner().requires_grad_(False)
        torch.manual_seed(123)
        branch = VelocityBranch(VelocityConfig(12, 1., heads=3, components=1))
        serial = copy.deepcopy(branch)
        ddp = DistributedDataParallel(_VelocityForward(branch))
        sampler = ExactGlobalBatchSampler(len(dataset), 4, rank, 2, 19)
        loader = DataLoader(PaddedMixedDataset(dataset), batch_sampler=sampler,
                            collate_fn=collate_mixed_velocity)
        optimizer = torch.optim.SGD(branch.parameters(), lr=.02, momentum=.9)
        result = run_mixed_epoch(base, branch, loader, torch.device('cpu'), _args(), optimizer,
                                 train_module=ddp, runtime=runtime)
        assert base.weight.grad is None
        assert result['frames'] == 5 and result['active_frames'] == 3
        # Independently compute the same shuffled global batches on one process.
        serial_loader = DataLoader(dataset,
            batch_sampler=ExactGlobalBatchSampler(len(dataset), 4, 0, 1, 19),
            collate_fn=collate_mixed_velocity)
        serial_optimizer = torch.optim.SGD(serial.parameters(), lr=.02, momentum=.9)
        expected = run_mixed_epoch(base, serial, serial_loader, torch.device('cpu'), _args(), serial_optimizer)
        for name, value in branch.state_dict().items():
            torch.testing.assert_close(value, serial.state_dict()[name], atol=2e-6, rtol=2e-5)
        for name in ('frames', 'active_frames', 'gt_points', 'generated_points', 'supported_generated_points'):
            assert result[name] == expected[name]
        assert result['mixed_frame_nll'] == pytest.approx(expected['mixed_frame_nll'], abs=2e-6, rel=2e-5)
        # Uneven validation shards (3 versus 2 records) must not hang, pad or
        # duplicate observations, and all ranks receive the same global report.
        val_loader = DataLoader(Subset(dataset, list(range(rank, len(dataset), 2))),
                                batch_size=2, collate_fn=collate_mixed_velocity)
        validation = run_mixed_epoch(base, branch, val_loader, torch.device('cpu'), _args(), runtime=runtime)
        serial_validation = run_mixed_epoch(base, serial,
            DataLoader(dataset, batch_size=2, collate_fn=collate_mixed_velocity), torch.device('cpu'), _args())
        assert validation['frames'] == 5
        for name in ('mixed_frame_nll', 'gt_nll_per_point', 'gt_mae', 'generated_frame_nll',
                     'generated_expected_mae', 'generated_supervision_coverage', 'nearest_distance_mean_m'):
            assert validation[name] == pytest.approx(serial_validation[name], abs=2e-6, rel=2e-5)
        # Output directory errors are reported to both ranks rather than leaving
        # one rank waiting for a barrier after rank zero raises.
        def fail():
            raise FileExistsError('test collision')
        with pytest.raises(RuntimeError, match='test collision'):
            rank0_call(fail, runtime)
        assert rank0_call(lambda: {'epoch': 1}, runtime) == {'epoch': 1}
        torch.save(dict(state=branch.state_dict(), report=result, validation=validation),
                   Path(output) / f'rank{rank}.pt')
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Requires Gloo')
def test_gloo_two_rank_updates_match_single_global_batch_with_empty_rank_and_tail(tmp_path):
    context = mp.spawn(_ddp_worker, args=(str(tmp_path / 'gloo_init'), str(tmp_path)),
                       nprocs=2, join=False)
    deadline = time.monotonic() + 90
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail('Two-rank mixed velocity regression timed out')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
    assert (tmp_path / 'rank0.pt').is_file()
    assert (tmp_path / 'rank1.pt').is_file()
