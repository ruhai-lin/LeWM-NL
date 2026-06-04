# LeWM-NL

First milestone: migrate the ViNL method stack onto Barkour in MuJoCo/MJX,
using `mujoco_playground` as the Barkour dependency. Replacing AlienGo/Isaac
with Barkour/MuJoCo is intentional; replacing ViNL's navigation, LBC, visual
locomotion, or evaluation protocol is not.

Current status:

- Barkour/MJX locomotion and map rollout scaffold works.
- ViNL-compatible metric writing works.
- Original ViNL episode-file protocol is implemented behind
  `--episode-source vinl`.
- `generate_vinl_episodes` can create auditable local episode PNGs using ViNL's
  filename protocol and start/goal constraints. These files are valid protocol
  tests, not an external fixed benchmark episode set.
- `--episode-source generated` explicitly creates temporary in-memory episodes;
  do not report these as original ViNL benchmark episodes.
- ViNL-style visual rollout collection now writes proprioception, rho/theta,
  level depth, tilted depth, action, command, qpos, and qvel arrays.
- A first MuJoCo-side visual locomotion student is trainable from those rollouts
  and playable/evaluable with depth input.
- Original ViNL `kinNav` and LBC checkpoints have strict play/eval adapter
  entrypoints; they do not fall back to A* or MuJoCo smoke policies when assets
  or Python dependencies are missing.
- A MuJoCo-retrained visual navigation scaffold is available: it consumes
  ViNL-style `level_depth + rho_theta` and emits velocity commands. This is not
  the original Habitat `kinNav.pth` checkpoint.
- Habitat visual navigation, original ViNL weights, and strict episode assets are
  still required before reporting a true ViNL benchmark reproduction.
- The default MuJoCo map scale is now ViNL's original episode-coordinate extent
  (`49.944m`). Use `--world-size 12.0` only to reproduce old compressed-map
  smoke runs.
- `--planner-clearance` is available for A* teacher paths. On Barkour this is
  required because a free map pixel is not automatically a collision-free body
  path.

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
uv run play_vinl --episode-source generated --episode-id 0 --steps 10
uv run play_vinl --episode-source vinl --episode-id 0
uv run --extra cuda play_vinl \
  --checkpoint outputs/train_vinl/<map-run>/checkpoints \
  --navigator astar \
  --planner-clearance 0.75 \
  --steps 6250 \
  --no-video
uv run --extra cuda play_vinl \
  --nav-checkpoint outputs/train_vinl/<nav-run>/checkpoints \
  --low-level-checkpoint outputs/train_vinl/<map-run>/checkpoints \
  --nav-interval 25 \
  --steps 250 \
  --no-video
uv run --extra cuda play_vinl \
  --vision-locomotion-checkpoint outputs/train_lbc_vision/<run-name> \
  --episode-source generated \
  --navigator astar \
  --steps 400 \
  --dual-view
uv run --extra cuda play_vinl \
  --checkpoint outputs/train_vinl/<locomotion-run>/checkpoints \
  --visual-nav-checkpoint outputs/train_visual_nav/<run-name> \
  --episode-source vinl \
  --episode-id 0 \
  --steps 400 \
  --dual-view
uv run --extra cuda play_vinl \
  --episode-source vinl \
  --episode-id 0 \
  --original-kin-nav-checkpoint references/ViNL/weights/kinNav.pth \
  --original-lbc-checkpoint references/ViNL/weights/lbc.pt \
  --steps 6250 \
  --dual-view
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

Run all ViNL map PNGs and write a schema-compatible benchmark CSV. Strict ViNL
episode mode requires episode PNGs:

```bash
uv run eval_vinl --steps 400 --num-seeds 3
uv run eval_vinl --episode-source vinl --episode-id 0 --steps 6250
uv run --extra cuda eval_vinl \
  --episode-source vinl \
  --original-kin-nav-checkpoint references/ViNL/weights/kinNav.pth \
  --original-lbc-checkpoint references/ViNL/weights/lbc.pt \
  --steps 6250 \
  --num-seeds 10 \
  --videos \
  --dual-view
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

Generate local protocol-test episode files:

```bash
uv run generate_vinl_episodes --count 10 --output-dir episodes
uv run check_vinl_assets --allow-generated-episodes
```

`check_vinl_assets` without `--allow-generated-episodes` still treats those
episodes as generated and will not bless them for paper-number claims.

For per-map finetuned checkpoints, use a checkpoint pattern:

```bash
uv run --extra cuda eval_vinl \
  --maps 'references/ViNL/resources/maps/*.png' \
  --checkpoint-pattern 'outputs/train_vinl/map-{map}-1gpu-from-locomotion-8xh100-20260601-093647/checkpoints' \
  --navigator astar \
  --planner-clearance 0.75 \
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

## Collect ViNL Visual Rollouts

Collect MuJoCo/Barkour rollouts with ViNL-style visual observations:

```bash
uv run --extra cuda collect_vinl_rollouts \
  --episode-source generated \
  --episode-id 0 \
  --checkpoint outputs/train_vinl/<run-name>/checkpoints \
  --navigator astar \
  --steps 400 \
  --sample-every 5
```

The output `.npz` includes:

- `proprioception`: `(T, 48)`
- `rho_theta`: `(T, 2)`
- `level_depth`, `tilted_depth`: `(T, H, W, 1)`
- `action`, `command`, `qpos`, `qvel`, `target_xy`

Train and replay a MuJoCo-retrained visual navigation policy:

```bash
uv run --extra cuda collect_visual_nav_dataset \
  --episode-source vinl \
  --num-episodes 10 \
  --samples-per-episode 64 \
  --yaw-samples 3 \
  --planner-clearance 0.75 \
  --output-dir outputs/visual_nav_dataset

uv run --extra cuda train_visual_nav \
  'outputs/visual_nav_dataset/*.npz' \
  --epochs 20 \
  --batch-size 32

uv run --extra cuda play_vinl \
  --visual-nav-checkpoint outputs/train_visual_nav/<run-name> \
  --episode-source vinl \
  --episode-id 0 \
  --steps 400 \
  --dual-view
```

This policy preserves the ViNL navigation interface (`level_depth + rho_theta`
to velocity command), but it is trained from MuJoCo rollout labels and must be
reported separately from original Habitat `kinNav` results.

Train and replay the first MuJoCo-side visual locomotion student:

```bash
uv run --extra cuda train_lbc_vision \
  'outputs/vinl_rollouts/*.npz' \
  --epochs 20 \
  --batch-size 32

uv run --extra cuda play_vinl \
  --vision-locomotion-checkpoint outputs/train_lbc_vision/<run-name> \
  --episode-source generated \
  --navigator astar \
  --steps 400 \
  --dual-view
```

This is a supervised visual student on MuJoCo rollouts, not yet the full ViNL
LBC stack with the original teacher encoders and Habitat kinNav policy.

## Strict ViNL Asset Check

Before reporting strict ViNL reproduction numbers, this check must pass:

```bash
git -C references/ViNL -c url.https://github.com/.insteadOf=git@github.com: \
  submodule update --init --recursive
uv run check_vinl_assets
```

It checks the original ViNL/rsl_rl/Habitat source files, Python dependencies,
paper-stage weights, and strict episode PNGs. A failing check means generated
episodes or smoke checkpoints must not be reported as ViNL benchmark numbers.

Known asset sources and gaps are tracked in `docs/vinl_assets.md`. The only
public source found so far for an original ViNL navigation checkpoint is the
`joannetruong/habitat-lab` ViNL AlienGo weight entry. Probe it with:

```bash
uv run fetch_vinl_assets --asset kinNav
uv run check_vinl_assets --sources
```

The three locomotion-stage weights `rough.pt`, `obs.pt`, and `lbc.pt` are still
external assets unless they are supplied or retrained.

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
- 2026-06-02 diagnosis: the old `12m` map scale compressed ViNL's floorplans
  and made Barkour collide in corridors. The ViNL-aligned default is now
  `49.944m`.
- A* teacher, Adrian_0 episode 0, original scale, `--planner-clearance 0.75`:
  `1.0` success, final distance `0.321m`, 3665 steps, zero foot-wall
  collisions.
- Generated protocol-test episodes now require start-goal occupancy
  connectivity. The connected set is under `episodes_connected/`; the older
  `episodes/` set did not enforce connectivity and should not be used for
  success-rate claims.
- A* teacher, connected 5 maps x episode 0, original scale,
  `--planner-clearance 0.75`, generic Barkour low-level checkpoint:
  `1.000` success rate, mean final distance `0.320m`
  (`outputs/eval_astar_teacher_5maps_ep0_connected_original_scale_clearance075_lowlevel150m`).
- MuJoCo visual-nav checkpoint trained on 3 Adrian_0 original-scale episodes:
  1500-step Adrian_0 rollout reduced distance from `46.048m` to `37.888m` but
  did not succeed; this is not yet a Habitat `kinNav` reproduction.
- Dual-view success videos:
  `outputs/videos/astar_teacher_connected_original_scale_clearance075_adrian0_dual/Adrian_0_seed1.mp4`
  and
  `outputs/videos/astar_teacher_original_scale_clearance075_adrian0_dual/Adrian_0_seed1.mp4`.

This is not yet the full ViNL paper stack. The Habitat visual navigation policy
and the final vision/LBC locomotion stage are required next steps, not optional
polish.

References:
```bash
mkdir references & cd references
git clone git@github.com:lucas-maes/le-wm.git
git clone git@github.com:SimarKareer/ViNL.git
git clone git@github.com:google-deepmind/mujoco_playground.git
```
