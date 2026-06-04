"""Eye-check render of the static obstacle field (no policy) for video2.

Step-1 verification: confirm env/field.py's scattered-obstacle terrain and the
Barkour robot (standing 'home' pose) look right. Renders a 2x2 grid of fixed
views + per-camera PNGs into outputs/video2/. Egocentric depth + per-episode
panes come later in locomotion.py."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np

from etils import epath
from mujoco_playground._src import mjx_env

_cache = Path.home() / ".cache" / "lewm-nl" / "mujoco_menagerie"
_cache.parent.mkdir(parents=True, exist_ok=True)
mjx_env.EXTERNAL_DEPS_PATH = epath.Path(_cache.parent)
mjx_env.MENAGERIE_PATH = epath.Path(_cache)
mjx_env.ensure_menagerie_exists()

from env.field import obstacle_field_spec


def _look_at_quat(cam_pos, target):
    cam_pos = np.asarray(cam_pos, float)
    forward = np.asarray(target, float) - cam_pos
    forward /= np.linalg.norm(forward) + 1e-9
    z = -forward
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z); x /= np.linalg.norm(x) + 1e-9
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    return quat.tolist()


PLANE_SIZE = 16.0
spec, obstacles = obstacle_field_spec(plane_size=PLANE_SIZE, density=200, seed=0)

# top_down frames the WHOLE field (high overhead); the other three frame the
# robot at the origin spawn circle to judge local clutter density.
cams = {
    "top_down":  ([0.0, 0.0, PLANE_SIZE * 0.95], [0.0, 0.0, 0.0], 60.0),  # whole field
    "oblique":   ([3.0, -3.0, 3.0], [0.0, 0.0, 0.3], 55.0),  # angled-above robot
    "left_rear": ([-2.8, 2.2, 1.4], [0.0, 0.0, 0.3], 60.0),  # behind-left robot
    "side":      ([0.0, -3.2, 1.2], [0.0, 0.0, 0.3], 60.0),  # side of robot
}
for name, (pos, target, fovy) in cams.items():
    spec.worldbody.add_camera(name=name, pos=pos, quat=_look_at_quat(pos, target), fovy=fovy)

# Egocentric depth uses Barkour's built-in head camera "realsense/depth" (its
# native position/fov); the grayscale algorithm follows ViNL below. ViNL pitches
# the LBC cam 30deg down to see floor obstacles, so we tilt the EXISTING camera
# down 30deg about its own right (x) axis -- no new camera added.
EGO_CAM = "realsense/depth"
_ego = spec.camera(EGO_CAM)
_pitch = np.empty(4)
mujoco.mju_axisAngle2Quat(_pitch, [1.0, 0.0, 0.0], -np.pi / 6)  # 30deg down
_tilted = np.empty(4)
mujoco.mju_mulQuat(_tilted, np.array(_ego.quat, float), _pitch)
_ego.quat = _tilted.tolist()

model = spec.compile()
model.vis.global_.offwidth = 960
model.vis.global_.offheight = 960
data = mujoco.MjData(model)
data.qpos[:] = model.key_qpos[0]  # home standing pose at origin
mujoco.mj_forward(model, data)

H = W = 480
renderer = mujoco.Renderer(model, height=H, width=W)


def view(cam):
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


# Egocentric depth: ViNL normalization clamp(d, 0, MAX_DEPTH)/MAX_DEPTH -> gray.
MAX_DEPTH = 10.0
DH, DW = 90, 160  # 16:9 thumbnail
depth_renderer = mujoco.Renderer(model, height=DH, width=DW)
depth_renderer.enable_depth_rendering()
depth_renderer.update_scene(data, camera=EGO_CAM)
depth = depth_renderer.render()
depth_gray = (np.clip(depth, 0, MAX_DEPTH) / MAX_DEPTH * 255).astype(np.uint8)
depth_rgb = np.repeat(depth_gray[..., None], 3, axis=2)
depth_renderer.close()


def with_depth_inset(pane):
    """Paste the egocentric depth thumbnail into the pane's top-left corner."""
    out = pane.copy()
    b = 3  # white border
    out[: DH + 2 * b, : DW + 2 * b] = 255
    out[b : b + DH, b : b + DW] = depth_rgb
    return out


panes = {c: with_depth_inset(view(c)) for c in cams}
top = np.concatenate([panes["top_down"], panes["oblique"]], axis=1)
bot = np.concatenate([panes["left_rear"], panes["side"]], axis=1)
grid = np.concatenate([top, bot], axis=0)

out = Path("outputs/video2")
out.mkdir(parents=True, exist_ok=True)
for c in cams:
    imageio.imwrite(out / f"field_{c}.png", panes[c])
imageio.imwrite(out / "field_depth.png", depth_rgb)
imageio.imwrite(out / "field_grid.png", grid)
renderer.close()
print(f"Wrote outputs/video2/field_grid.png ({len(obstacles.centers)} obstacles)")
