"""Play a ViNL-style Barkour navigation episode and write video/metrics."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
import numpy as np
from PIL import Image
from PIL import ImageDraw

from brax.training import checkpoint as brax_checkpoint
from brax.training import networks as brax_networks
from brax.training.agents.ppo import networks as ppo_networks
from envs.barkour import BarkourNavigation
from envs.barkour import SUCCESS_RADIUS
from envs.barkour import configure_menagerie_cache
from envs.barkour import heuristic_trot_action
from envs.navigation import GridNavigator
from envs.navigation_task import BarkourNavPolicyTask
from envs.navigation_task import default_nav_config
from envs.terrain import DEFAULT_MAP
from envs.terrain import load_map
from mujoco_playground._src import mjx_env


PPO_CONFIG = "ppo_network_config.json"
KERNEL_INIT_KEYS = (
    "mean_kernel_init_fn",
    "policy_network_kernel_init_fn",
    "value_network_kernel_init_fn",
)


def main() -> None:
    args = _parse_args()
    metrics = run_episode(args)
    if metrics["video_path"]:
        print(f"Video: {metrics['video_path']}")
    print(f"Metrics: {metrics['metrics_path']}")
    print(
        "success_rate={success_rate:.3f} final_distance={final_distance:.3f} "
        "steps={num_steps} reward={total_reward:.3f}".format(**metrics)
    )


def run_episode(args: argparse.Namespace) -> dict[str, float | int | str]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    terrain = load_map(
        args.map,
        world_size=args.world_size,
        wall_height=args.wall_height,
        seed=args.seed,
        start=_xy_arg(args.start),
        goal=_xy_arg(args.goal),
    )

    configure_menagerie_cache(args.menagerie)
    mjx_env.ensure_menagerie_exists()
    rng = jax.random.PRNGKey(args.seed)
    if args.nav_checkpoint is not None:
        return _run_nav_episode(args, output_dir, terrain, rng)

    env = BarkourNavigation(
        terrain,
        config_overrides={
            "episode_length": args.steps,
            "impl": args.impl,
            "obs_noise": args.obs_noise,
        },
        add_obstacles=not args.no_obstacles,
    )
    policy = _load_policy(args.checkpoint, env.observation_size, env.action_size)
    navigator = (
        GridNavigator(terrain, args.waypoint_lookahead)
        if args.navigator == "astar"
        else None
    )

    if args.no_video and policy is not None:
        metrics = _run_fast_checkpoint_episode(env, terrain, args, policy, rng, navigator)
        return _write_episode_metrics(output_dir, terrain.name, args.seed, metrics)

    reset = jax.jit(env.reset)
    step_env = jax.jit(env.step)
    state = reset(rng)
    trajectory = [state]
    positions = [np.array(state.data.qpos[:2])]
    target_positions = []
    commands = []
    rewards = []
    foot_collisions = []
    distances = [float(env.distance_to_goal(state.data))]
    done_reason = "timeout"
    start_time = time.time()

    for step_idx in range(args.steps):
        rng, obs_rng, act_rng = jax.random.split(rng, 3)
        if navigator is None:
            target_xy = terrain.episode.goal
            command = env.command_to_goal(state.data)
        else:
            target_xy = navigator.target(np.array(state.data.qpos[:2]))
            command = env.command_to_xy(state.data, target_xy)
        target_positions.append(target_xy)
        commands.append(np.array(command))
        state = env.state_with_command_obs(state, command, obs_rng)
        action = _select_action(
            args.policy, step_idx, command, env.action_size, act_rng, state.obs, policy
        )
        state = step_env(state, action)
        trajectory.append(state)
        positions.append(np.array(state.data.qpos[:2]))
        rewards.append(float(state.reward))
        foot_collisions.append(_foot_collision_count(env, state.data))
        distance = float(env.distance_to_goal(state.data))
        distances.append(distance)
        if distance <= SUCCESS_RADIUS:
            done_reason = "success"
            break
        if bool(state.done):
            done_reason = "done"
            break

    elapsed = time.time() - start_time
    video_path = output_dir / f"{terrain.name}_seed{args.seed}.mp4"
    if not args.no_video:
        frames = _render_video(env, trajectory[:: args.render_every], args)
        frames = _annotate_frames(frames, terrain.name, done_reason, distances[-1])
        imageio.mimwrite(video_path, frames, fps=args.fps, macro_block_size=1)

    metrics = _metrics(
        terrain=terrain,
        rewards=rewards,
        positions=positions,
        distances=distances,
        done_reason=done_reason,
        elapsed=elapsed,
        video_path=None if args.no_video else video_path,
        obstacle_count=len(terrain.obstacles) if not args.no_obstacles else 0,
        foot_collisions=foot_collisions,
        episode_id=args.episode_id if args.episode_id is not None else args.seed,
        seed=args.seed,
        attempt=args.attempt,
    )
    trajectory_path = output_dir / f"{terrain.name}_seed{args.seed}_trajectory.csv"
    _write_trajectory_csv(trajectory_path, positions, distances, target_positions, commands)
    metrics["trajectory_path"] = str(trajectory_path)
    return _write_episode_metrics(output_dir, terrain.name, args.seed, metrics)


def _run_nav_episode(
    args: argparse.Namespace,
    output_dir: Path,
    terrain,
    rng: jax.Array,
) -> dict[str, float | int | str]:
    if args.low_level_checkpoint is None:
        raise ValueError("--nav-checkpoint requires --low-level-checkpoint")
    base_env = BarkourNavigation(
        terrain,
        config_overrides={
            "episode_length": args.steps * args.nav_interval,
            "impl": args.impl,
            "obs_noise": args.obs_noise,
        },
        add_obstacles=not args.no_obstacles,
    )
    low_policy = _load_policy(
        args.low_level_checkpoint, base_env.observation_size, base_env.action_size
    )
    nav_config = default_nav_config()
    nav_config.nav_interval = args.nav_interval
    env = BarkourNavPolicyTask(
        terrain,
        low_policy=low_policy,
        config_overrides={
            "episode_length": args.steps * args.nav_interval,
            "impl": args.impl,
            "obs_noise": args.obs_noise,
        },
        nav_config=nav_config,
        add_obstacles=not args.no_obstacles,
    )
    policy = _load_policy(args.nav_checkpoint, env.observation_size, env.action_size)
    start_time = time.time()
    reset = jax.jit(env.reset)
    rollout = jax.jit(_fast_nav_rollout_fn(env, policy, args.steps))
    stats = rollout(reset(rng), rng)
    elapsed = time.time() - start_time
    steps = int(stats["steps"])
    low_steps = steps * args.nav_interval
    success = float(stats["success"])
    done_reason = "success" if success else ("done" if bool(stats["done"]) else "timeout")
    metrics = {
        "map_name": terrain.name,
        "episode_id": args.episode_id if args.episode_id is not None else args.seed,
        "seed": args.seed,
        "attempt": args.attempt,
        "success": success,
        "success_rate": success,
        "num_steps": low_steps,
        "dist_traveled": float(stats["dist_traveled"]),
        "start_x": terrain.episode.start[0],
        "start_y": terrain.episode.start[1],
        "goal_x": terrain.episode.goal[0],
        "goal_y": terrain.episode.goal[1],
        "initial_distance": float(stats["initial_distance"]),
        "final_distance": float(stats["final_distance"]),
        "total_reward": float(stats["total_reward"]),
        "mean_reward": float(stats["total_reward"]) / steps if steps else 0.0,
        "done_reason": done_reason,
        "feet_collisions": 0,
        "feet_collisions_per_meter": 0.0,
        "feet_collisions_per_step": 0.0,
        "crash_freq": float(done_reason == "done"),
        "obstacle_count": len(terrain.obstacles) if not args.no_obstacles else 0,
        "elapsed_seconds": elapsed,
        "video_path": "",
    }
    return _write_episode_metrics(output_dir, terrain.name, args.seed, metrics)


def _write_episode_metrics(
    output_dir: Path,
    terrain_name: str,
    seed: int,
    metrics: dict[str, float | int | str],
) -> dict[str, float | int | str]:
    metrics_path = output_dir / f"{terrain_name}_seed{seed}.json"
    csv_path = output_dir / "benchmark.csv"
    metrics["metrics_path"] = str(metrics_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    _append_csv(csv_path, metrics)
    return metrics


def _run_fast_checkpoint_episode(
    env: BarkourNavigation,
    terrain,
    args: argparse.Namespace,
    policy,
    rng: jax.Array,
    navigator: GridNavigator | None,
) -> dict[str, float | int | str]:
    start_time = time.time()
    reset = jax.jit(env.reset)
    path_xy = jp.array(navigator.path_xy) if navigator is not None else None
    rollout = jax.jit(
        _fast_rollout_fn(env, policy, args.steps, path_xy, args.waypoint_lookahead)
    )
    stats = rollout(reset(rng), rng)

    steps = int(stats["steps"])
    success = float(stats["success"])
    done_reason = "success" if success else ("done" if bool(stats["done"]) else "timeout")
    elapsed = time.time() - start_time
    dist_traveled = float(stats["dist_traveled"])
    collision_count = int(stats["feet_collisions"])
    return {
        "map_name": terrain.name,
        "episode_id": args.episode_id if args.episode_id is not None else args.seed,
        "seed": args.seed,
        "attempt": args.attempt,
        "success": success,
        "success_rate": success,
        "num_steps": steps,
        "dist_traveled": dist_traveled,
        "start_x": terrain.episode.start[0],
        "start_y": terrain.episode.start[1],
        "goal_x": terrain.episode.goal[0],
        "goal_y": terrain.episode.goal[1],
        "initial_distance": float(stats["initial_distance"]),
        "final_distance": float(stats["final_distance"]),
        "total_reward": float(stats["total_reward"]),
        "mean_reward": float(stats["total_reward"]) / steps if steps else 0.0,
        "done_reason": done_reason,
        "feet_collisions": collision_count,
        "feet_collisions_per_meter": (
            collision_count / dist_traveled if dist_traveled > 0.0 else 0.0
        ),
        "feet_collisions_per_step": collision_count / steps if steps else 0.0,
        "crash_freq": float(done_reason == "done"),
        "obstacle_count": len(terrain.obstacles) if not args.no_obstacles else 0,
        "elapsed_seconds": elapsed,
        "video_path": "",
    }


def _fast_rollout_fn(
    env: BarkourNavigation,
    policy,
    steps: int,
    path_xy: jax.Array | None,
    waypoint_lookahead: float,
):
    floor_id = env._mj_model.geom("floor").id
    foot_ids = jp.array(
        [
            env._mj_model.geom("foot_front_left").id,
            env._mj_model.geom("foot_hind_left").id,
            env._mj_model.geom("foot_front_right").id,
            env._mj_model.geom("foot_hind_right").id,
        ],
        dtype=jp.int32,
    )

    def foot_collision_count(data) -> jax.Array:
        contact = data._impl.contact
        geom1 = contact.geom1
        geom2 = contact.geom2
        active = contact.dist < 0.02
        foot_contact = jp.any(geom1[:, None] == foot_ids[None, :], axis=1) | jp.any(
            geom2[:, None] == foot_ids[None, :], axis=1
        )
        floor_contact = (geom1 == floor_id) | (geom2 == floor_id)
        collision = active & foot_contact & ~floor_contact
        return jp.sum(collision).astype(jp.int32)

    def rollout(state, rng):
        initial_distance = env.distance_to_goal(state.data)
        initial_xy = state.data.qpos[:2]

        def body(carry, step_idx):
            state, rng, prev_xy = carry
            rng, obs_rng, act_rng = jax.random.split(rng, 3)
            if path_xy is None:
                command = env.command_to_goal(state.data)
            else:
                target = _path_target(path_xy, waypoint_lookahead, state.data.qpos[:2])
                command = env.command_to_xy(state.data, (target[0], target[1]))
            state = env.state_with_command_obs(state, command, obs_rng)
            action, _ = policy(state.obs, act_rng)
            next_state = env.step(state, action)
            xy = next_state.data.qpos[:2]
            distance = env.distance_to_goal(next_state.data)
            transition = {
                "reward": next_state.reward,
                "distance": distance,
                "dist_delta": jp.linalg.norm(xy - prev_xy),
                "success": distance <= SUCCESS_RADIUS,
                "done": next_state.done > 0.0,
                "feet_collisions": foot_collision_count(next_state.data),
            }
            return (next_state, rng, xy), transition

        _, transitions = jax.lax.scan(
            body, (state, rng, initial_xy), jp.arange(steps)
        )
        terminal = transitions["success"] | transitions["done"]
        has_terminal = jp.any(terminal)
        first_terminal = jp.argmax(terminal)
        num_steps = jp.where(has_terminal, first_terminal + 1, steps)
        mask = jp.arange(steps) < num_steps
        final_idx = num_steps - 1
        success = jp.any(transitions["success"] & mask)
        done = jp.any(transitions["done"] & mask)
        return {
            "steps": num_steps,
            "success": success,
            "done": done & ~success,
            "initial_distance": initial_distance,
            "final_distance": transitions["distance"][final_idx],
            "total_reward": jp.sum(jp.where(mask, transitions["reward"], 0.0)),
            "dist_traveled": jp.sum(jp.where(mask, transitions["dist_delta"], 0.0)),
            "feet_collisions": jp.sum(
                jp.where(mask, transitions["feet_collisions"], 0)
            ),
        }

    return rollout


def _fast_nav_rollout_fn(env: BarkourNavPolicyTask, policy, steps: int):
    def rollout(state, rng):
        initial_distance = env.distance_to_goal(state.data)
        initial_xy = state.data.qpos[:2]

        def body(carry, _):
            state, rng, prev_xy = carry
            rng, act_rng = jax.random.split(rng)
            action, _ = policy(state.obs, act_rng)
            next_state = env.step(state, action)
            xy = next_state.data.qpos[:2]
            distance = env.distance_to_goal(next_state.data)
            transition = {
                "reward": next_state.reward,
                "distance": distance,
                "dist_delta": jp.linalg.norm(xy - prev_xy),
                "success": distance <= SUCCESS_RADIUS,
                "done": next_state.done > 0.0,
            }
            return (next_state, rng, xy), transition

        _, transitions = jax.lax.scan(body, (state, rng, initial_xy), None, steps)
        terminal = transitions["success"] | transitions["done"]
        has_terminal = jp.any(terminal)
        first_terminal = jp.argmax(terminal)
        num_steps = jp.where(has_terminal, first_terminal + 1, steps)
        mask = jp.arange(steps) < num_steps
        final_idx = num_steps - 1
        success = jp.any(transitions["success"] & mask)
        done = jp.any(transitions["done"] & mask)
        return {
            "steps": num_steps,
            "success": success,
            "done": done & ~success,
            "initial_distance": initial_distance,
            "final_distance": transitions["distance"][final_idx],
            "total_reward": jp.sum(jp.where(mask, transitions["reward"], 0.0)),
            "dist_traveled": jp.sum(jp.where(mask, transitions["dist_delta"], 0.0)),
        }

    return rollout


def _path_target(path_xy: jax.Array, lookahead_m: float, xy: jax.Array) -> jax.Array:
    distances = jp.linalg.norm(path_xy - xy, axis=1)
    nearest = jp.argmin(distances)
    ahead = (jp.arange(path_xy.shape[0]) >= nearest) & (distances >= lookahead_m)
    target_idx = jp.where(jp.any(ahead), jp.argmax(ahead), path_xy.shape[0] - 1)
    return path_xy[target_idx]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episode-id", type=int, default=None)
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--world-size", type=float, default=12.0)
    parser.add_argument("--wall-height", type=float, default=0.7)
    parser.add_argument("--start", default=None, help="Optional 'x,y' start.")
    parser.add_argument("--goal", default=None, help="Optional 'x,y' goal.")
    parser.add_argument("--navigator", choices=("direct", "astar"), default="direct")
    parser.add_argument("--waypoint-lookahead", type=float, default=0.8)
    parser.add_argument(
        "--policy",
        choices=("trot", "zero", "random"),
        default="trot",
        help="Smoke-test action source. Not a trained Barkour policy.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Brax PPO checkpoint directory, e.g. logs/.../checkpoints/000000100000.",
    )
    parser.add_argument("--nav-checkpoint", type=Path, default=None)
    parser.add_argument("--low-level-checkpoint", type=Path, default=None)
    parser.add_argument("--nav-interval", type=int, default=25)
    parser.add_argument(
        "--obs-noise",
        type=float,
        default=-1.0,
        help="Observation noise for play/eval. Use -1 for deterministic observations.",
    )
    parser.add_argument("--impl", default="jax", choices=("jax",))
    parser.add_argument("--output-dir", default="outputs/vinl")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--render-every", type=int, default=2)
    parser.add_argument("--camera", default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--menagerie",
        default=None,
        help="MuJoCo Menagerie cache path. Defaults to ~/.cache/lewm-nl/.",
    )
    parser.add_argument("--no-obstacles", action="store_true")
    return parser.parse_args()


def _xy_arg(value: str | None) -> tuple[float, float] | None:
    if value is None:
        return None
    x, y = value.split(",", maxsplit=1)
    return float(x), float(y)


def _select_action(
    policy: str,
    step_idx: int,
    command: jax.Array,
    action_size: int,
    rng: jax.Array,
    obs: jax.Array,
    loaded_policy,
) -> jax.Array:
    if loaded_policy is not None:
        action, _ = loaded_policy(obs, rng)
        return action
    if policy == "zero":
        return jp.zeros(action_size)
    if policy == "random":
        key = jax.random.fold_in(rng, step_idx)
        return jax.random.uniform(key, (action_size,), minval=-0.4, maxval=0.4)
    return heuristic_trot_action(step_idx, command, action_size)


def _load_policy(checkpoint_path: Path | None, observation_size, action_size: int):
    if checkpoint_path is None:
        return None
    path = _resolve_checkpoint(checkpoint_path)
    cfg = _load_ppo_config(path / PPO_CONFIG)
    with cfg.ignore_type():
        cfg.observation_size = observation_size
        cfg.action_size = action_size
    network = brax_checkpoint.get_network(cfg, ppo_networks.make_ppo_networks)
    params = brax_checkpoint.load(path)
    inference_fn = ppo_networks.make_inference_fn(network)(params, deterministic=True)
    return jax.jit(inference_fn)


def _load_ppo_config(config_path: Path):
    cfg = json.loads(config_path.read_text())
    kwargs = cfg["network_factory_kwargs"]
    activation = kwargs.get("activation")
    if isinstance(activation, str):
        kwargs["activation"] = brax_networks.ACTIVATION[activation]
    for key in KERNEL_INIT_KEYS:
        value = kwargs.get(key)
        if value is None:
            kwargs.pop(key, None)
        elif isinstance(value, str):
            kwargs[key] = brax_networks.KERNEL_INITIALIZER[value]
    return config_dict.create(**cfg)


def _resolve_checkpoint(path: Path) -> Path:
    path = Path(path).resolve()
    if (path / PPO_CONFIG).exists():
        return path
    children = sorted(child for child in path.iterdir() if child.is_dir())
    children = [child for child in children if (child / PPO_CONFIG).exists()]
    if not children:
        raise FileNotFoundError(f"No Brax checkpoint found under {path}")
    return children[-1]


def _render_video(
    env: BarkourNavigation, trajectory: list, args: argparse.Namespace
) -> list[np.ndarray]:
    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
    return list(
        env.render(
            trajectory,
            height=args.height,
            width=args.width,
            camera=args.camera,
            scene_option=scene_option,
        )
    )


def _foot_collision_count(env: BarkourNavigation, data) -> int:
    contact = data._impl.contact if hasattr(data, "_impl") else data.contact
    geom1 = np.asarray(contact.geom1)
    geom2 = np.asarray(contact.geom2)
    dist = np.asarray(contact.dist)
    active = dist < 0.02
    floor_id = env._mj_model.geom("floor").id
    foot_geom_names = (
        "foot_front_left",
        "foot_hind_left",
        "foot_front_right",
        "foot_hind_right",
    )
    foot_ids = {env._mj_model.geom(name).id for name in foot_geom_names}
    foot_contact = np.isin(geom1, list(foot_ids)) | np.isin(geom2, list(foot_ids))
    floor_contact = (geom1 == floor_id) | (geom2 == floor_id)
    collision = np.logical_and(active, np.logical_and(foot_contact, ~floor_contact))
    return int(collision.sum())


def _annotate_frames(
    frames: list[np.ndarray], map_name: str, done_reason: str, distance: float
) -> list[np.ndarray]:
    annotated = []
    for frame in frames:
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 330, 58), fill=(255, 255, 255))
        draw.text((16, 16), f"{map_name} | {done_reason}", fill=(0, 0, 0))
        draw.text((16, 36), f"goal distance: {distance:.2f} m", fill=(0, 0, 0))
        annotated.append(np.asarray(image))
    return annotated


def _metrics(
    *,
    terrain,
    rewards: list[float],
    positions: list[np.ndarray],
    distances: list[float],
    done_reason: str,
    elapsed: float,
    video_path: Path | None,
    obstacle_count: int,
    foot_collisions: list[int],
    episode_id: int,
    seed: int,
    attempt: int,
) -> dict[str, float | int | str]:
    deltas = np.diff(np.stack(positions), axis=0) if len(positions) > 1 else []
    dist_traveled = float(np.linalg.norm(deltas, axis=1).sum()) if len(deltas) else 0.0
    success = float(done_reason == "success")
    collision_count = int(sum(foot_collisions))
    steps = len(positions) - 1
    return {
        "map_name": terrain.name,
        "episode_id": episode_id,
        "seed": seed,
        "attempt": attempt,
        "success": success,
        "success_rate": success,
        "num_steps": steps,
        "dist_traveled": dist_traveled,
        "start_x": terrain.episode.start[0],
        "start_y": terrain.episode.start[1],
        "goal_x": terrain.episode.goal[0],
        "goal_y": terrain.episode.goal[1],
        "initial_distance": distances[0],
        "final_distance": distances[-1],
        "total_reward": float(sum(rewards)),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "done_reason": done_reason,
        "feet_collisions": collision_count,
        "feet_collisions_per_meter": (
            collision_count / dist_traveled if dist_traveled > 0.0 else 0.0
        ),
        "feet_collisions_per_step": collision_count / steps if steps else 0.0,
        "crash_freq": float(done_reason == "done"),
        "obstacle_count": obstacle_count,
        "elapsed_seconds": elapsed,
        "video_path": str(video_path) if video_path is not None else "",
    }


def _append_csv(path: Path, metrics: dict[str, float | int | str]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(metrics)


def _write_trajectory_csv(
    path: Path,
    positions: list[np.ndarray],
    distances: list[float],
    targets: list[tuple[float, float]],
    commands: list[np.ndarray],
) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "x",
                "y",
                "distance_to_goal",
                "target_x",
                "target_y",
                "cmd_x",
                "cmd_y",
                "cmd_yaw",
            ],
        )
        writer.writeheader()
        for step, position in enumerate(positions):
            row = {
                "step": step,
                "x": float(position[0]),
                "y": float(position[1]),
                "distance_to_goal": distances[step],
                "target_x": "",
                "target_y": "",
                "cmd_x": "",
                "cmd_y": "",
                "cmd_yaw": "",
            }
            if step < len(targets):
                row["target_x"] = targets[step][0]
                row["target_y"] = targets[step][1]
                row["cmd_x"] = float(commands[step][0])
                row["cmd_y"] = float(commands[step][1])
                row["cmd_yaw"] = float(commands[step][2])
            writer.writerow(row)


if __name__ == "__main__":
    main()
