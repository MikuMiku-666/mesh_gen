# V4 denoiser capacity experiments

`tools/run_v4_capacity_experiments.py` runs six V4 backbone variants in order on the mmBody and own-data training caches, then evaluates each final `last.pt`. It does not pick a best checkpoint or run periodic generation evaluation during training.

## Data loading: preload own-data runs

Do not rely on the runner's worker/LRU defaults for own-data long runs. The own-data training cache has 132 sequences and the sampler shuffles windows globally, so an 8-sequence LRU misses on almost every sample. Every miss reopens the sequence `.npz`, re-hashes its physics visibility file, and repeats the alignment check; without worker prefetch this work runs inside the training process and starves the accelerator. The historical server default used `--num-workers 0`; the current local runner defaults to 4 workers per rank. Preload is still the recommended fix because it removes the repeated loads entirely.

Measured on the server (2x PPU-ZW810E, V4 baseline, 32 samples/rank, 64 global batch):

| Data path | Sample cost | Optimizer step |
|---|---:|---:|
| `memory_sequences=8`, no preload | ~45.9 ms | ~1.8 s |
| full train preload | ~0.07 ms | ~0.10 s |

Preload costs 2.32 GiB/rank for the 132-sequence train split (decoded), takes ~7 s/rank, and two ranks use ~4.6 GiB. Always pass `--preload-data` for own-data capacity or long runs. If host RAM is insufficient, use `--num-workers 4` and raise `--memory-sequences` (for example 64); do not run long jobs with the 0/8 defaults.

The runner's data-loading options are part of the manifest identity. Changing `--preload-data`, `--num-workers`, or `--memory-sequences` requires a new output root and manifest; `--resume` rejects the change with `ManifestConflict`.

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

The runner defaults to 4 data workers per rank and a sequence cache of 8. The own-data cache spans many sequences and is globally shuffled, so a small LRU still reloads sequence files repeatedly; 4 workers overlap that work but do not eliminate it. With ample host memory, add `--preload-data` to keep the whole split resident; otherwise raise `--num-workers` and/or `--memory-sequences` to reduce repeated cache loads.

The default is a single-seed ablation. For conclusions about capacity differences, use multiple seeds such as `--seeds 1234 2345 3456`; one run alone is not evidence that an architecture is stronger.

The local branch keeps the existing global and human-condition attention in each layer. It adds an attention residual over the 16 nearest valid points using relative XYZ and distance encoding; the residual is gated by `alpha_bar**2`. Neighbor search is chunked in groups of 128, but the distance search remains O(N²). This branch does not remove points, smooth clouds, or impose a uniform-density target. The default V4 configuration keeps local geometry off and remains compatible with older V4 checkpoints.

## Server commands

From the server checkout, first print the plan. This command reads the selected cache indexes when present but does not create files or start training:

```bash
cd /mnt/data/lzy/workspace/mesh_gen
python tools/run_v4_capacity_experiments.py --plan-only --devices 0 1 --preload-data
```

Start the full sequence in the foreground:

```bash
python tools/run_v4_capacity_experiments.py --devices 0 1 --preload-data
```

To run on one GPU, use `--devices 0`. To select particular datasets, variants, or seeds, pass for example:

```bash
python tools/run_v4_capacity_experiments.py --datasets mmbody own --variants baseline local combined --seeds 1234 2345 --devices 0 1 --preload-data
```

The runner processes one dataset/variant/seed at a time. A failed command stops the sequence and records the stage, child PID, error, and output log in the manifest. It does not lower the batch size or retry with changed settings. Each run's `runner.log` records the exact stage commands and the subprocess output; the same output is teed live to the runner's console, and the training module also writes `metrics.jsonl` in that run directory.

The manifest binds a hash of the runner and the `radar_diffusion` sources, rechecked before every stage. Syncing code changes to the server while a queue is running therefore fails the next stage's bound-input check; apply code changes only between queues, or start a fresh output root.

If the runner stops, repeat the same command and add `--resume`:

```bash
python tools/run_v4_capacity_experiments.py --devices 0 1 --preload-data --resume
```

Keep the original dataset, variant, seed, cache, device, and training/evaluation options unchanged when resuming. The manifest binds these settings to the runner/training/evaluation code hash and the selected cache `index.json` hashes. The runner checks those small files before each stage and stops if they change; do not update code or cache indexes while it is running. Completed runs are skipped; incomplete runs continue from their own `last.pt` when it exists. A fresh run rejects nonempty output directories so it cannot silently reuse an old checkpoint.

### Changing the data pipeline after a stop

Data-loading flags are manifest-bound, so do not try to add `--preload-data` to an existing `--resume` invocation; the runner rejects it with `ManifestConflict`. To keep an existing `last.pt` and switch to preload, with user approval for stopping the run:

1. Stop the runner with SIGINT so it terminates the child process group and saves the manifest.
2. Create a new output root and manifest with the desired flags. `runner.build_plan(...)` followed by `runner.open_manifest(manifest_path, identity, runs, resume=False)` creates the manifest without starting training:
   ```python
   from pathlib import Path
   from tools import run_v4_capacity_experiments as runner
   args = runner.parse_args(["--datasets", "own", "--variants", "baseline", "local", "combined",
                             "--devices", "0", "1", "--preload-data",
                             "--output-root", "runs/v4_capacity_YYYYMMDD_preload"])
   plan = runner.build_plan(args, require_caches=True)
   runner.open_manifest(Path(plan["identity"]["config"]["output_root"]) / "manifest.json",
                        plan["identity"], plan["runs"], resume=False)
   ```
3. Copy the old `<run_dir>/last.pt` into the matching run directory under the new root. Optionally copy `config.json` and `metrics.jsonl` as `config_before_resume.json` and `metrics_before_resume.jsonl` for provenance.
4. Start the new runner with the same flags plus `--resume`.

The checkpoint restores model/optimizer/EMA/RNG and the sampler cursor; only the data pipeline changes. Record the switch in the run notes because the manifest's `data_loading` field describes the resumed segment.

## Known pitfall: slow data path

On 2026-11-12 the first own-data capacity baseline used the 0/8 data path and spent 12.5 h to reach step 24k (~1.8 s/step) with low accelerator utilization. It was stopped, resumed from step 24000 under a preload manifest (`runs/v4_capacity_20261112_preload`), and then ran at ~0.10 s/step. A run started with the 0/8 data path on this cache should be expected to be roughly 15-20x slower per step; 4 workers narrows but does not remove the gap.

## Outputs and evaluation

The default root is `runs/v4_capacity_20261111/`. It contains `manifest.json`, `summary.json`, and `summary.csv`, plus one directory per dataset/variant/seed. Each completed run directory contains `last.pt`, `config.json`, `metrics.jsonl`, `runner.log`, `evaluation_test.json`, and `evaluation_val.json` when its validation split is nonempty. The summary records model and trainable parameter counts, elapsed wall time, sequence-macro F1/Chamfer/count MAE when available, spatial metric summaries, and all-sample count MAE/W1.

Training validation and generation selection are disabled (`--eval-every 0 --generation-eval-every 0`). The runner evaluates the fixed final `last.pt` on the test split after training; test metrics do not select or replace checkpoints. If the cache has a validation split, it is also reported separately. Evaluation defaults to 512 sequence-stratified conditions with two samples per condition, 50 sampling steps, and generation/cohort seeds 20261103. This is a fixed cohort comparison, not a full-test-set evaluation. To evaluate the entire test split later, run `radar_diffusion.evaluate` manually with `--max-examples 0` and the desired checkpoint.

## Server verification commands

### Recover completed checkpoints after a code-hash conflict

On 2026-11-13 a read-only audit found that all three own-data runs in
`runs/v4_capacity_20261112_preload_v2` reached step 51300 (15 epochs).
Baseline/local have test and val reports; combined saved `last.pt` but the runner
refused its evaluation because the project code hash changed. The manifest's
bound hash matches commit `a814871288aa7f16c36b6c749ec72204821e9100`.
The package changes through `f741016` concern velocity training/inference and
video rendering; the XYZ model, training and evaluation sources are unchanged.
Do not rewrite the historical manifest or weaken its resume checks.

`tools/evaluate_v4_capacity_checkpoints.py` creates an independent evaluation
manifest. It reads the saved checkpoints directly and never invokes training.
Original reports, logs, weights and manifests remain untouched. By default it
re-evaluates every source run with generation seeds 20261103/20261104/20261105.
Each model uses the same fixed cohort, 512 conditions per split, 50 sampling
steps and 2 draws per condition per seed, inherited from the source manifest.
Thus each model has 6 draws per condition and 3 seed-level measurements.
Training seed 1234 is unchanged: these repeats measure generation variability,
not variation between independent training runs.

After syncing via Git, run on the server (in the existing PT environment):

```bash
cd /mnt/data/lzy/workspace/mesh_gen
conda activate PT
python -m pytest -q tests/test_v4_capacity_checkpoint_evaluation.py tests/test_v4_capacity_experiments.py

python tools/evaluate_v4_capacity_checkpoints.py \
  --source-root runs/v4_capacity_20261112_preload_v2 \
  --output-root runs/v4_capacity_20261113_eval_multiseed \
  --eval-seeds 20261103 20261104 20261105 \
  --devices 0
```

Add `--plan-only` to preview the plan without creating any files. Run inside
tmux if the SSH session may disconnect. An interrupted evaluation resumes with
the exact same command plus `--resume`, skipping only reports recorded by the
new manifest. The script checks report hashes on reuse. Changing seeds, devices,
code, source manifest, cache indexes or checkpoints requires a fresh output root.
Do not sync code while this evaluation queue is running.

Outputs in the new root:

- `aggregate_summary.csv` / `.json`: one row per model and split; equal-weight
  seed means (`*_mean`) and sample standard deviations across seeds (`*_std`,
  ddof=1). A single seed has null std. Missing values remain null and are not
  averaged over a smaller subset of seeds. These are not confidence intervals.
- `summary.csv` / `.json`: per-generation-seed results. The `seed` column remains
  the training seed; the run ID contains `eval_seed...`.
- `<source_run_id>__eval_seed<seed>/evaluation_test.json`, `evaluation_val.json`
  and `runner.log`: full reports and per-stage output.
- `manifest.json`: source identity plus current code, checkpoint and cache hashes,
  evaluation seeds, exact commands, progress and errors.

Aggregation checks that model reports have identical generation protocol
fingerprints for each dataset/split/seed. Keep test and val separate and consider
F1/Chamfer, counts and GT-referenced density jointly; no best seed is selected.
To evaluate only combined, add `--run-ids own__combined__seed1234` with a new output
root. For the shared multi-seed comparison, use all three models as above.

### Training runner regression checks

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
