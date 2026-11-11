# V4 denoiser capacity experiments

`tools/run_v4_capacity_experiments.py` runs six V4 backbone variants in order on the mmBody and own-data training caches, then evaluates each final `last.pt`. It does not pick a best checkpoint or run periodic generation evaluation during training.

## Variants and defaults

| Variant | Width | Blocks | Heads | Inducing points | Local geometry |
|---|---:|---:|---:|---:|---|
| `baseline` | 192 | 6 | 6 | 32 | off |
| `inducing64` | 192 | 6 | 6 | 64 | off |
| `inducing128` | 192 | 6 | 6 | 128 | off |
| `depth8` | 192 | 8 | 6 | 32 | off |
| `local` | 192 | 6 | 6 | 32 | on |
| `combined` | 192 | 8 | 6 | 64 | on |

The defaults are 50 epochs for mmBody, 15 for own data, batch size 32 per rank, learning rate `4e-4`, 500 warmup steps, seed 1234, cosine noise schedule with 1000 diffusion steps, and EMA decay 0.999. With two devices, the effective batch size is 64. Override the epoch counts with `--mmbody-epochs` and `--own-epochs`, or override both with `--epochs`.

The runner defaults to zero data workers and a sequence cache of 8. For the own-data cache, which spans many sequences, users with sufficient host memory can add `--preload-data`; otherwise, increase `--num-workers` and/or `--memory-sequences` to reduce repeated cache loads.

The default is a single-seed ablation. For conclusions about capacity differences, use multiple seeds such as `--seeds 1234 2345 3456`; one run alone is not evidence that an architecture is stronger.

The local branch keeps the existing global and human-condition attention in each layer. It adds an attention residual over the 16 nearest valid points using relative XYZ and distance encoding; the residual is gated by `alpha_bar**2`. Neighbor search is chunked in groups of 128, but the distance search remains O(N²). This branch does not remove points, smooth clouds, or impose a uniform-density target. The default V4 configuration keeps local geometry off and remains compatible with older V4 checkpoints.

## Server commands

From the server checkout, first print the plan. This command reads the selected cache indexes when present but does not create files or start training:

```bash
cd /mnt/data/lzy/workspace/mesh_gen
python tools/run_v4_capacity_experiments.py --plan-only --devices 0 1
```

Start the full sequence in the foreground:

```bash
python tools/run_v4_capacity_experiments.py --devices 0 1
```

To run on one GPU, use `--devices 0`. To select particular datasets, variants, or seeds, pass for example:

```bash
python tools/run_v4_capacity_experiments.py --datasets mmbody own --variants baseline local combined --seeds 1234 2345 --devices 0 1
```

The runner processes one dataset/variant/seed at a time. A failed command stops the sequence and records the stage, child PID, error, and output log in the manifest. It does not lower the batch size or retry with changed settings. Each run's `runner.log` includes the exact commands and subprocess output; the training module also writes `metrics.jsonl` in that run directory.

If the runner stops, repeat the same command and add `--resume`:

```bash
python tools/run_v4_capacity_experiments.py --devices 0 1 --resume
```

Keep the original dataset, variant, seed, cache, device, and training/evaluation options unchanged when resuming. The manifest binds these settings to the runner/training/evaluation code hash and the selected cache `index.json` hashes. The runner checks those small files before each stage and stops if they change; do not update code or cache indexes while it is running. Completed runs are skipped; incomplete runs continue from their own `last.pt` when it exists. A fresh run rejects nonempty output directories so it cannot silently reuse an old checkpoint.

## Outputs and evaluation

The default root is `runs/v4_capacity_20261111/`. It contains `manifest.json`, `summary.json`, and `summary.csv`, plus one directory per dataset/variant/seed. Each completed run directory contains `last.pt`, `config.json`, `metrics.jsonl`, `runner.log`, `evaluation_test.json`, and `evaluation_val.json` when its validation split is nonempty. The summary records model and trainable parameter counts, elapsed wall time, sequence-macro F1/Chamfer/count MAE when available, spatial metric summaries, and all-sample count MAE/W1.

Training validation and generation selection are disabled (`--eval-every 0 --generation-eval-every 0`). The runner evaluates the fixed final `last.pt` on the test split after training; test metrics do not select or replace checkpoints. If the cache has a validation split, it is also reported separately. Evaluation defaults to 512 sequence-stratified conditions with two samples per condition, 50 sampling steps, and generation/cohort seeds 20261103. This is a fixed cohort comparison, not a full-test-set evaluation. To evaluate the entire test split later, run `radar_diffusion.evaluate` manually with `--max-examples 0` and the desired checkpoint.

## Server verification commands

After syncing the code, run the focused regression tests on the server:

```bash
python -m pytest -q tests/test_local_geometry.py tests/test_v4_training_options.py tests/test_v4_capacity_experiments.py tests/test_model_v4.py tests/test_model_v2.py tests/test_training_epochs.py
```

Optional two-step cache smoke check (a wiring check only, not a training result):

```bash
python -m radar_diffusion.train \
  --cache data_cache/single_person_v4_visibility_training \
  --output runs/validation/v4_capacity_local_smoke \
  --architecture v4 --steps 2 --batch-size 2 --width 192 --blocks 6 \
  --heads 6 --inducing 32 --noise-schedule cosine --v4-local-geometry \
  --eval-every 0 --generation-eval-every 0 --num-workers 0 --save-every 2
```

The smoke check writes a disposable checkpoint under `runs/validation/`; it does not produce evidence about model quality or compare capacity variants.
