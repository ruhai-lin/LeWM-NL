# LeWM-NL

First milestone: run and train a ViNL-style navigation + locomotion benchmark
with Barkour in MuJoCo/MJX, using `mujoco_playground` as the Barkour
dependency.

## Play ViNL

```bash
uv run play_vinl
```

Outputs are written under `outputs/vinl/` by default:

- `<map>_seed<seed>.mp4`
- `<map>_seed<seed>.json`
- `benchmark.csv`

Useful smoke-test options:

```bash
uv run play_vinl --steps 20 --height 240 --width 320
uv run play_vinl --map references/ViNL/resources/maps/Woonsocket_0.png --seed 3
uv run play_vinl --no-obstacles --steps 10
uv run --extra cuda play_vinl \
  --checkpoint outputs/train_vinl/<map-run>/checkpoints \
  --navigator astar \
  --steps 6250 \
  --no-video
uv run --extra cuda play_vinl \
  --nav-checkpoint outputs/train_vinl/<nav-run>/checkpoints \
  --low-level-checkpoint outputs/train_vinl/<map-run>/checkpoints \
  --nav-interval 25 \
  --steps 250 \
  --no-video
```

By default, MuJoCo Menagerie assets are cached under
`~/.cache/lewm-nl/mujoco_menagerie`. Override this with
`--menagerie /path/to/mujoco_menagerie` or `LEWMNL_MENAGERIE_PATH`.

For GPU JAX, install/run with the CUDA extra:

```bash
uv run --extra cuda play_vinl
```

The default action source is an intentionally small open-loop trot, useful for
smoke tests. A low success rate is expected until a trained Barkour policy is
loaded.

## Evaluate ViNL Maps

Run all ViNL map PNGs and write a schema-compatible benchmark CSV:

```bash
uv run eval_vinl --steps 400 --num-seeds 3
```

By default this evaluates:

- `Adrian_0`
- `Adrian_1`
- `Anaheim_1`
- `Woonsocket_0`
- `map1`

Outputs are written under `outputs/eval_vinl/`:

- `summary.json`
- `benchmark.csv`
- per-map/per-seed JSON metrics

Use `--videos` to render videos for each episode. The benchmark metrics include
the ViNL-style fields `success`, `dist_traveled`, `feet_collisions`,
`feet_collisions_per_meter`, and `num_steps`.

For per-map finetuned checkpoints, use a checkpoint pattern:

```bash
uv run --extra cuda eval_vinl \
  --maps 'references/ViNL/resources/maps/*.png' \
  --checkpoint-pattern 'outputs/train_vinl/map-{map}-1gpu-from-locomotion-8xh100-20260601-093647/checkpoints' \
  --navigator astar \
  --steps 6250 \
  --num-seeds 1 \
  --no-video \
  --output-dir outputs/eval_vinl/map_finetuned_astar_6250_1seed
```

High-level nav checkpoints are evaluated with:

```bash
uv run --extra cuda eval_vinl \
  --maps references/ViNL/resources/maps/Adrian_0.png \
  --nav-checkpoint outputs/train_vinl/<nav-run>/checkpoints \
  --low-level-checkpoint outputs/train_vinl/map-Adrian_0-1gpu-from-locomotion-8xh100-20260601-093647/checkpoints \
  --nav-interval 25 \
  --steps 250 \
  --num-seeds 1 \
  --no-video
```

## Train ViNL Locomotion

ViNL's original locomotion training is staged: rough-terrain walking, obstacle
walking, then vision/LBC locomotion. This MJX milestone mirrors the first two
pieces for Barkour:

1. Train Barkour velocity tracking using the stock `mujoco_playground`
   Barkour joystick task.
2. Finetune in a ViNL-style map with walls.

On the 8xH100 machine, install/run with CUDA JAX. The current best practical
split is to use multiple GPUs for the broad locomotion pretrain, then finetune
one map per GPU instead of forcing a single small map job across all devices.

```bash
uv sync --extra cuda
uv run --extra cuda train_vinl \
  --stage locomotion \
  --num-timesteps 100000000 \
  --num-envs 8192 \
  --num-eval-envs 128 \
  --max-devices-per-host 8
```

Then finetune on a ViNL floorplan:

```bash
JAX_CUDA_VISIBLE_DEVICES=0 uv run --extra cuda train_vinl \
  --stage map \
  --map references/ViNL/resources/maps/Adrian_0.png \
  --restore outputs/train_vinl/<locomotion-run>/checkpoints \
  --num-timesteps 50000000 \
  --num-envs 4096 \
  --num-eval-envs 64 \
  --num-minibatches 16 \
  --max-devices-per-host 1
```

Then train the high-level ViNL-style navigation policy around a frozen low-level
Barkour controller. `--nav-interval 25` matches ViNL's navigation polling
interval; smaller values such as `5` are useful only for quick sanity runs.

```bash
JAX_CUDA_VISIBLE_DEVICES=0 uv run --extra cuda train_vinl \
  --stage nav \
  --map references/ViNL/resources/maps/Adrian_0.png \
  --low-level-checkpoint outputs/train_vinl/<map-run>/checkpoints \
  --nav-interval 25 \
  --num-timesteps 500000 \
  --num-envs 64 \
  --num-eval-envs 8 \
  --num-evals 5 \
  --episode-length 250 \
  --batch-size 64 \
  --num-minibatches 4 \
  --num-updates-per-batch 1 \
  --unroll-length 5 \
  --max-devices-per-host 1
```

Checkpoints are written to:

```text
outputs/train_vinl/<run-name>/checkpoints/
```

Replay or benchmark a checkpoint:

```bash
uv run play_vinl --checkpoint outputs/train_vinl/<run-name>/checkpoints --steps 400
uv run eval_vinl --checkpoint outputs/train_vinl/<run-name>/checkpoints --steps 400 --num-seeds 3
```

Current reproduction checkpoint status:

- Locomotion pretrain: `outputs/train_vinl/locomotion-8xh100-20260601-093647`
- Per-map finetunes: `outputs/train_vinl/map-*-1gpu-from-locomotion-8xh100-20260601-093647`
- Direct-goal eval, 5 maps x 3 seeds: `0.0` success rate.
- A* waypoint eval, 5 maps x 1 seed, 6250 steps: `0.0` success rate, mean final distance `12.259m`.
- High-level nav sanity (`nav_interval=5`, Adrian_0 only): `0.0` success rate, final distance `13.537m`, distance traveled `7.128m`.
- Example video: `outputs/videos/astar_adrian0_600/Adrian_0_seed1.mp4`.

This is not yet the full ViNL paper stack: the Habitat visual navigation policy
and the final vision/LBC locomotion stage are still future LeWM-NL work. The
current target is a clean MJX/Barkour reproduction scaffold whose scores should
start poor, then improve through locomotion training and map finetuning.

References:
```bash
mkdir references & cd references
git clone git@github.com:lucas-maes/le-wm.git
git clone git@github.com:SimarKareer/ViNL.git
git clone git@github.com:google-deepmind/mujoco_playground.git
```
