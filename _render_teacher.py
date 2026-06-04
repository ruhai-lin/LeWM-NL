"""Sanity-check render of a trained teacher walking the obstacle field (video2).

Loads a PPO teacher checkpoint (train_teacher.py), drives it forward across the
ObstacleField with a constant velocity command, and renders a 2x2 multi-angle
tracking video with the robot's egocentric depth inset (tilted realsense/depth,
ViNL clamp(d,0,10)/10 grayscale). Also reports the ViNL locomotion KPI:
foot-obstacle collisions per meter.

Usage:
  .venv/bin/python _render_teacher.py --checkpoint outputs/teacher/<run>/stage2_d200/checkpoints
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
import numpy as np

from etils import epath
from brax.training import checkpoint as brax_checkpoint
from brax.training import networks as brax_networks
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground._src import mjx_env

_cache = Path.home() / ".cache" / "lewm-nl" / "mujoco_menagerie"
_cache.parent.mkdir(parents=True, exist_ok=True)
mjx_env.EXTERNAL_DEPS_PATH = epath.Path(_cache.parent)
mjx_env.MENAGERIE_PATH = epath.Path(_cache)
mjx_env.ensure_menagerie_exists()

from env.field import ObstacleField, FORWARD_SIGN

PPO_CONFIG = "ppo_network_config.json"
KERNEL_INIT_KEYS = (
    "mean_kernel_init_fn",
    "policy_network_kernel_init_fn",
    "value_network_kernel_init_fn",
)
MAX_DEPTH = 10.0  # ViNL depth normalization range


def _resolve_checkpoint(path: Path) -> Path:
    path = Path(path).resolve()
    if (path / PPO_CONFIG).exists():
        return path
    cands = [c for c in path.rglob("*") if c.is_dir() and (c / PPO_CONFIG).exists()]
    if not cands:
        raise FileNotFoundError(f"No Brax checkpoint under {path}")
    return max(cands, key=lambda c: int(c.name) if c.name.isdigit() else -1)


def _load_ppo_config(config_path: Path):
    cfg = json.loads(config_path.read_text())
    kwargs = cfg["network_factory_kwargs"]
    if isinstance(kwargs.get("activation"), str):
        kwargs["activation"] = brax_networks.ACTIVATION[kwargs["activation"]]
    for key in KERNEL_INIT_KEYS:
        value = kwargs.get(key)
        if value is None:
            kwargs.pop(key, None)
        elif isinstance(value, str):
            kwargs[key] = brax_networks.KERNEL_INITIALIZER[value]
    return config_dict.create(**cfg)


def _load_policy(checkpoint_path: Path, observation_size, action_size):
    path = _resolve_checkpoint(checkpoint_path)
    cfg = _load_ppo_config(path / PPO_CONFIG)
    with cfg.ignore_type():
        cfg.observation_size = observation_size
        cfg.action_size = action_size
    network = brax_checkpoint.get_network(cfg, ppo_networks.make_ppo_networks)
    params = brax_checkpoint.load(path)
    inference_fn = ppo_networks.make_inference_fn(network)(params, deterministic=True)
    print(f"Loaded teacher checkpoint: {path}")
    return jax.jit(inference_fn)


def _tilt_depth_camera(model, deg=30.0):
    """Tilt Barkour's native realsense/depth camera `deg` down about its own x
    axis (ViNL LBC cam pitch), in-place on the compiled model -- no new camera."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "realsense/depth")
    pitch = np.empty(4)
    mujoco.mju_axisAngle2Quat(pitch, [1.0, 0.0, 0.0], -np.deg2rad(deg))
    tilted = np.empty(4)
    mujoco.mju_mulQuat(tilted, model.cam_quat[cam_id].copy(), pitch)
    model.cam_quat[cam_id] = tilted
    return cam_id


def main() -> None:
    args = _parse_args()
    env = ObstacleField(
        config_overrides={"episode_length": args.steps + 1, "impl": "jax", "obs_noise": 0.0},
        plane_size=args.plane_size,
        density=args.density,
        obstacle_seed=args.seed,
        foot_collision_penalty=0.0,
    )
    model = env.mj_model
    _tilt_depth_camera(model, args.depth_tilt_deg)

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    collisions = jax.jit(env.foot_obstacle_collisions)
    state = reset(jax.random.PRNGKey(args.seed))

    policy = _load_policy(args.checkpoint, state.obs.shape[-1], env.action_size)
    forward_cmd = jp.array([FORWARD_SIGN * args.speed, 0.0, 0.0])

    # Rollout with a constant forward command. Pin info["step"]<500 so the base
    # env never resamples the command mid-episode.
    states, total_coll, path_len = [state], 0, 0.0
    prev_xy = np.asarray(state.data.qpos[:2])
    for i in range(args.steps):
        info = {**state.info, "command": forward_cmd, "step": jp.int32(1)}
        state = state.replace(info=info)
        action = policy(state.obs, jax.random.PRNGKey(0))[0]
        state = step(state, action)
        total_coll += int(collisions(state.data))
        xy = np.asarray(state.data.qpos[:2])
        path_len += float(np.linalg.norm(xy - prev_xy))
        prev_xy = xy
        states.append(state)

    start_xy = np.asarray(states[0].data.qpos[:2])
    net_disp = float(np.linalg.norm(prev_xy - start_xy))
    coll_per_m = total_coll / max(path_len, 1e-6)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = _render(env, model, states[:: args.render_every], args)
    imageio.mimwrite(out, frames, fps=args.fps, macro_block_size=1)

    print("\n========== teacher locomotion sanity check ==========")
    print(f"steps={args.steps}  density={args.density}  speed={args.speed}")
    print(f"path length      : {path_len:.2f} m")
    print(f"net displacement : {net_disp:.2f} m")
    print(f"foot-obstacle collisions (total): {total_coll}")
    print(f"foot collisions per meter (KPI) : {coll_per_m:.2f}")
    print(f"video: {out} ({len(frames)} frames)")


def _render(env, model, states, args):
    h, w = args.size, args.size
    azimuths = [90.0, 160.0, 230.0, 20.0]
    elevations = [-20.0, -25.0, -15.0, -30.0]
    renderer = mujoco.Renderer(model, height=h, width=w)
    dh, dw = h // 3, (h // 3) * 16 // 9
    depth_renderer = mujoco.Renderer(model, height=dh, width=dw)
    depth_renderer.enable_depth_rendering()
    data = mujoco.MjData(model)

    def depth_inset():
        depth_renderer.update_scene(data, camera="realsense/depth")
        d = depth_renderer.render()
        gray = (np.clip(d, 0, MAX_DEPTH) / MAX_DEPTH * 255).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)

    def pane(az, el):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = np.asarray(data.qpos[:3])
        cam.distance, cam.azimuth, cam.elevation = args.cam_distance, az, el
        renderer.update_scene(data, camera=cam)
        img = renderer.render().copy()
        inset = depth_inset()
        b = 2
        img[: dh + 2 * b, : dw + 2 * b] = 255
        img[b : b + dh, b : b + dw] = inset
        return img

    frames = []
    for state in states:
        data.qpos[:] = np.asarray(state.data.qpos)
        data.qvel[:] = np.asarray(state.data.qvel)
        mujoco.mj_forward(model, data)
        panes = [pane(az, el) for az, el in zip(azimuths, elevations)]
        top = np.concatenate([panes[0], panes[1]], axis=1)
        bot = np.concatenate([panes[2], panes[3]], axis=1)
        frames.append(np.concatenate([top, bot], axis=0))
    renderer.close()
    depth_renderer.close()
    return frames


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Teacher PPO checkpoint dir.")
    p.add_argument("--plane-size", type=float, default=8.0)
    p.add_argument("--density", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--speed", type=float, default=1.0, help="Forward speed command (m/s).")
    p.add_argument("--size", type=int, default=480, help="Per-pane HxW.")
    p.add_argument("--cam-distance", type=float, default=2.5)
    p.add_argument("--depth-tilt-deg", type=float, default=30.0)
    p.add_argument("--render-every", type=int, default=2)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--output", default="outputs/video2/field_teacher.mp4")
    return p.parse_args()


if __name__ == "__main__":
    main()
