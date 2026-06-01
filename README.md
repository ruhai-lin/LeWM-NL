# LeWM-NL

First milestone: run a ViNL-style navigation benchmark scene with Barkour in
MuJoCo/MJX, using `mujoco_playground` as the Barkour dependency.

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
```

By default, MuJoCo Menagerie assets are cached under
`~/.cache/lewm-nl/mujoco_menagerie`. Override this with
`--menagerie /path/to/mujoco_menagerie` or `LEWMNL_MENAGERIE_PATH`.

For GPU JAX, install/run with the CUDA extra:

```bash
uv run --extra cuda play_vinl
```

The current action source is an intentionally small open-loop trot, not a
trained Barkour policy. A low success rate is expected until we add or load a
real locomotion controller.


References:
```bash
mkdir references & cd references
git clone git@github.com:lucas-maes/le-wm.git
git clone git@github.com:SimarKareer/ViNL.git
git clone git@github.com:google-deepmind/mujoco_playground.git
```