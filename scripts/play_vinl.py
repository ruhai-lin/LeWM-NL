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
import mujoco
import numpy as np
from PIL import Image
from PIL import ImageDraw

from envs.barkour import BarkourNavigation
from envs.barkour import SUCCESS_RADIUS
from envs.barkour import configure_menagerie_cache
from envs.barkour import heuristic_trot_action
from envs.terrain import DEFAULT_MAP
from envs.terrain import load_map
from mujoco_playground._src import mjx_env


def main() -> None:
    args = _parse_args()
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
    env = BarkourNavigation(
        terrain,
        config_overrides={
            "episode_length": args.steps,
            "impl": args.impl,
        },
        add_obstacles=not args.no_obstacles,
    )

    rng = jax.random.PRNGKey(args.seed)
    reset = jax.jit(env.reset)
    step_env = jax.jit(env.step)
    state = reset(rng)
    trajectory = [state]
    positions = [np.array(state.data.qpos[:2])]
    rewards = []
    distances = [float(env.distance_to_goal(state.data))]
    done_reason = "timeout"
    start_time = time.time()

    for step_idx in range(args.steps):
        command = env.command_to_goal(state.data)
        state.info["command"] = command
        action = _select_action(args.policy, step_idx, command, env.action_size, rng)
        state = step_env(state, action)
        trajectory.append(state)
        positions.append(np.array(state.data.qpos[:2]))
        rewards.append(float(state.reward))
        distance = float(env.distance_to_goal(state.data))
        distances.append(distance)
        if distance <= SUCCESS_RADIUS:
            done_reason = "success"
            break
        if bool(state.done):
            done_reason = "done"
            break

    elapsed = time.time() - start_time
    frames = _render_video(env, trajectory[:: args.render_every], args)
    frames = _annotate_frames(frames, terrain.name, done_reason, distances[-1])
    video_path = output_dir / f"{terrain.name}_seed{args.seed}.mp4"
    imageio.mimwrite(video_path, frames, fps=args.fps, macro_block_size=1)

    metrics = _metrics(
        terrain=terrain,
        rewards=rewards,
        positions=positions,
        distances=distances,
        done_reason=done_reason,
        elapsed=elapsed,
        video_path=video_path,
        obstacle_count=len(terrain.obstacles) if not args.no_obstacles else 0,
    )
    metrics_path = output_dir / f"{terrain.name}_seed{args.seed}.json"
    csv_path = output_dir / "benchmark.csv"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    _append_csv(csv_path, metrics)

    print(f"Video: {video_path}")
    print(f"Metrics: {metrics_path}")
    print(
        "success_rate={success_rate:.3f} final_distance={final_distance:.3f} "
        "steps={num_steps} reward={total_reward:.3f}".format(**metrics)
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--world-size", type=float, default=12.0)
    parser.add_argument("--wall-height", type=float, default=0.7)
    parser.add_argument("--start", default=None, help="Optional 'x,y' start.")
    parser.add_argument("--goal", default=None, help="Optional 'x,y' goal.")
    parser.add_argument(
        "--policy",
        choices=("trot", "zero", "random"),
        default="trot",
        help="Smoke-test action source. Not a trained Barkour policy.",
    )
    parser.add_argument("--impl", default="jax", choices=("jax",))
    parser.add_argument("--output-dir", default="outputs/vinl")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--render-every", type=int, default=2)
    parser.add_argument("--camera", default=None)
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
) -> jax.Array:
    if policy == "zero":
        return jp.zeros(action_size)
    if policy == "random":
        key = jax.random.fold_in(rng, step_idx)
        return jax.random.uniform(key, (action_size,), minval=-0.4, maxval=0.4)
    return heuristic_trot_action(step_idx, command, action_size)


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
    video_path: Path,
    obstacle_count: int,
) -> dict[str, float | int | str]:
    deltas = np.diff(np.stack(positions), axis=0) if len(positions) > 1 else []
    dist_traveled = float(np.linalg.norm(deltas, axis=1).sum()) if len(deltas) else 0.0
    success = float(done_reason == "success")
    return {
        "map_name": terrain.name,
        "success": success,
        "success_rate": success,
        "num_steps": len(positions) - 1,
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
        "feet_collisions_per_meter": 0.0,
        "crash_freq": float(done_reason == "done"),
        "obstacle_count": obstacle_count,
        "elapsed_seconds": elapsed,
        "video_path": str(video_path),
    }


def _append_csv(path: Path, metrics: dict[str, float | int | str]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(metrics)


if __name__ == "__main__":
    main()
