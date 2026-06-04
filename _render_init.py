"""Render the static room scene (no policy) as a 2x2 fixed-camera video.
Task-1 deliverable: outputs/video1/init.mp4. Eye-verify all 4 views."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np

from etils import epath
from env.room import build_room, DEFAULT_MAP
from mujoco_playground._src import mjx_env

_cache = Path.home() / ".cache" / "lewm-nl" / "mujoco_menagerie"
_cache.parent.mkdir(parents=True, exist_ok=True)
mjx_env.EXTERNAL_DEPS_PATH = epath.Path(_cache.parent)
mjx_env.MENAGERIE_PATH = epath.Path(_cache)
mjx_env.ensure_menagerie_exists()

scene = build_room()
model = scene.mj_model
data = mujoco.MjData(model)
data.qpos[:] = model.qpos0
mujoco.mj_forward(model, data)

H = W = 480
CAMS = ["wall_mid", "top_down", "corner_bl", "corner_br"]
renderer = mujoco.Renderer(model, height=H, width=W)


def view(cam):
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


# 10s @ 25fps = 250 frames; static scene so all frames identical (init).
panes = {c: view(c) for c in CAMS}
top = np.concatenate([panes["wall_mid"], panes["top_down"]], axis=1)
bot = np.concatenate([panes["corner_bl"], panes["corner_br"]], axis=1)
frame = np.concatenate([top, bot], axis=0)

# also save each pane separately for eye-verification
out = Path("outputs/video1")
out.mkdir(parents=True, exist_ok=True)
for c in CAMS:
    imageio.imwrite(out / f"init_{c}.png", panes[c])
imageio.imwrite(out / "init_grid.png", frame)
imageio.mimwrite(out / "init.mp4", [frame] * 250, fps=25, macro_block_size=1)
renderer.close()
print("Wrote outputs/video1/init.mp4 and per-camera PNGs")
print("start", scene.start, "goal", scene.goal, "world_size", scene.world_size)
