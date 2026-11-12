"""Asset-free regressions for sequence ownership and interrupted pool recovery."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from radar_diffusion.velocity import file_digest
from tools.export_v6_synthetic import atomic_json
from tools.prepare_velocity_generated import (assign_shards, finalize_pool, identity_digest,
    initialize_pool, plan_shards, recover_shards, validate_shard)


def tasks():
    return [dict(key=f'train/{name}', split='train', sequence=name, indices=list(range(size)))
            for name, size in [('a', 9), ('b', 8), ('c', 2), ('d', 1)]]


def test_sequence_assignment_is_exclusive_balanced_and_deterministic():
    jobs = tasks()
    owners = assign_shards(jobs, 2)
    assert set(owners) == {task['key'] for task in jobs}
    assert set(owners.values()) == {0, 1}
    loads = [sum(len(task['indices']) for task in jobs if owners[task['key']] == rank)
             for rank in range(2)]
    assert loads == [10, 10]
    assert assign_shards(list(reversed(jobs)), 2) == owners
    assert set(assign_shards(jobs, 1).values()) == {0}
    with pytest.raises(ValueError, match='positive'):
        assign_shards(jobs, 0)


def test_planning_preserves_all_reference_indices_in_each_split():
    class Reference:
        names = ['a', 'b']
        cumulative = [3, 7]

        def __len__(self):
            return 7

    args = SimpleNamespace(max_train_conditions=0, max_val_conditions=0, cohort_seed=3)
    planned = plan_shards(args, dict(train=Reference(), val=Reference()))
    assert [task['key'] for task in planned] == ['train/a', 'train/b', 'val/a', 'val/b']
    for split in ('train', 'val'):
        selected = [index for task in planned if task['split'] == split for index in task['indices']]
        assert selected == list(range(7))


def create_record(root, task, draws=2):
    path = root / 'shards' / task['split'] / f"{task['sequence']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(task['indices'])
    frame_ids = list(range(7, 7 + n))
    np.savez(path, points=np.zeros((n * draws, 3), dtype=np.float32),
             offsets=np.arange(n * draws + 1), frame_ids=np.asarray(frame_ids))
    return dict(file=path.relative_to(root).as_posix(), split=task['split'], sequence=task['sequence'],
                indices=task['indices'], frame_ids=frame_ids, sha256=file_digest(path), points=n * draws)


def write_completed(root, identity, task, record):
    atomic_json(root / 'completed' / task['split'] / f"{task['sequence']}.json",
                dict(identity_sha256=identity_digest(identity), record=record))


def test_incomplete_pool_never_publishes_complete_and_old_progress_is_ignored(tmp_path):
    root = tmp_path / 'pool'
    args = SimpleNamespace(output=root, draws=2, resume=True)
    jobs = tasks()[:2]
    identity = dict(draws=2, seed=3)
    state = initialize_pool(args, identity, jobs)
    assert not json.loads((root / 'index.json').read_text())['complete']
    record = create_record(root, jobs[0])
    write_completed(root, identity, jobs[0], record)
    # A former rank's progress list is informational, never evidence of completion.
    atomic_json(root / 'progress' / 'rank_1.json', dict(identity_sha256='old',
                completed_this_run=[jobs[1]['key']]))
    with pytest.raises(ValueError, match='incomplete'):
        finalize_pool(args, state, jobs)
    published = json.loads((root / 'index.json').read_text())
    assert not published['complete'] and published['shards'] == {}
    recovered = initialize_pool(args, identity, jobs)
    assert set(recovered['shards']) == {jobs[0]['key']}
    assert not recovered['complete']


def test_sidecars_recover_across_world_sizes_and_completed_index_is_stable(tmp_path):
    root = tmp_path / 'pool'
    args = SimpleNamespace(output=root, draws=2, resume=True)
    jobs, identity = tasks()[:2], dict(draws=2, seed=3)
    state = initialize_pool(args, identity, jobs)
    # Simulate two rank owners producing disjoint shards before rank-zero merge.
    for task in jobs:
        write_completed(root, identity, task, create_record(root, task))
    assert not json.loads((root / 'index.json').read_text())['complete']
    resumed = initialize_pool(args, identity, jobs)
    assert len(resumed['shards']) == 2
    assert not resumed['complete']
    finalize_pool(args, resumed, jobs)
    digest = file_digest(root / 'index.json')
    # World size is deliberately absent from pool identity; 2 -> 1 -> 2 is safe.
    assert identity_digest(identity) == identity_digest(dict(seed=3, draws=2))
    for world_size in (1, 2):
        assert set(assign_shards(jobs, world_size)) == {task['key'] for task in jobs}
        resumed = initialize_pool(args, identity, jobs)
        finalize_pool(args, resumed, jobs)
        assert file_digest(root / 'index.json') == digest


def test_mismatched_completion_identity_and_damaged_shard_are_rejected(tmp_path):
    root = tmp_path / 'pool'
    args = SimpleNamespace(output=root, draws=2, resume=True)
    task, identity = tasks()[0], dict(draws=2, seed=3)
    state = initialize_pool(args, identity, [task])
    record = create_record(root, task)
    write_completed(root, dict(draws=2, seed=4), task, record)
    with pytest.raises(ValueError, match='identity differs'):
        recover_shards(root, state, [task], 2)
    write_completed(root, identity, task, record)
    (root / record['file']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='shard changed'):
        recover_shards(root, state, [task], 2)


def test_same_hash_metadata_still_requires_valid_offsets_and_exact_cohort(tmp_path):
    root = tmp_path / 'pool'
    task = tasks()[-1]
    record = create_record(root, task)
    path = root / record['file']
    np.savez(path, points=np.zeros((2, 3), np.float32), offsets=np.array([0, 2, 1]), frame_ids=np.array([7]))
    record['sha256'] = file_digest(path)
    with pytest.raises(ValueError, match='arrays differ'):
        validate_shard(root, task, record, 2)
    record = create_record(root, task)
    changed = dict(task, indices=[99])
    with pytest.raises(ValueError, match='cohort differs'):
        validate_shard(root, changed, record, 2)
