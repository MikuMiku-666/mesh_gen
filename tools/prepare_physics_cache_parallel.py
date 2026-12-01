"""Prepare the unchanged visibility cache with independent sequence processes.

The serial builder owns the output lock, shared regions and final index. Workers
only write their own sequence NPZ. Worker count and raster implementation do not
change the numerical preparation signature.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __package__:
    from . import prepare_physics_cache as serial
else:
    import prepare_physics_cache as serial


_STATE = None


def _initialize(state):
    global _STATE
    _STATE = state
    # Per-frame bars from many workers are very large and unreadable. Sequence
    # completion is still printed; the parent prints a single overall bar.
    serial.tqdm = lambda values, **kwargs: values


def _work(task):
    return serial._prepare_sequence(task, _STATE)


def prepare_parallel(tasks, state, *, workers):
    """Yield in selected-sequence order, preserving deterministic index order."""
    count = min(workers, len(tasks))
    if not count:
        return
    # Spawn avoids inheriting native thread pools, interpreter state and GPU
    # runtime handles. The mesh asset/context is transferred only once/worker.
    with ProcessPoolExecutor(max_workers=count,
                             mp_context=multiprocessing.get_context('spawn'),
                             initializer=_initialize, initargs=(state,)) as pool:
        futures = {pool.submit(_work, task): i for i, task in enumerate(tasks)}
        ready = {}
        next_result = 0
        try:
            for future in serial.tqdm(as_completed(futures), total=len(futures),
                                      desc='Visibility sequences', unit='sequence'):
                # Observe worker failures as soon as they finish, even if an
                # earlier selected sequence is still running.
                ready[futures[future]] = future.result()
                while next_result in ready:
                    yield ready.pop(next_result)
                    next_result += 1
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1),
                        help='Independent sequence processes (default: at most 8)')
    parallel, remaining = parser.parse_known_args(args)
    if parallel.workers < 1:
        parser.error('workers must be positive')
    # Set before spawning: every child imports NumPy afresh. Do not consume a
    # BLAS thread pool per worker. This does not change the physics algorithm.
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    print(f'Visibility preparation: {parallel.workers} worker processes', flush=True)
    def runner(tasks, state):
        return prepare_parallel(tasks, state, workers=parallel.workers)
    runner.workers = parallel.workers
    return serial.main(remaining, sequence_map=runner)


if __name__ == '__main__':
    raise SystemExit(main())
