"""Evaluate ViNL-style Barkour navigation across maps and seeds."""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from scripts.play_vinl import run_episode


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for map_path in _maps(args):
        for seed in range(args.seed, args.seed + args.num_seeds):
            episode_args = argparse.Namespace(**vars(args))
            episode_args.map = map_path
            episode_args.checkpoint = _checkpoint_for_map(args, map_path)
            episode_args.seed = seed
            episode_args.episode_id = (
                seed if args.episode_id is None else args.episode_id
            )
            episode_args.attempt = args.attempt + seed - args.seed
            episode_args.output_dir = str(output_dir / map_path.stem / f"seed{seed}")
            metrics = run_episode(episode_args)
            rows.append(metrics)
            print(
                "{map_name} seed={seed} success={success:.0f} "
                "final_distance={final_distance:.3f} steps={num_steps}".format(
                    **metrics
                ),
                flush=True,
            )

    summary = _summary(rows)
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "benchmark.csv"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    _write_csv(csv_path, rows)

    print(f"Summary: {summary_path}")
    print(f"Benchmark: {csv_path}")
    print(
        "success_rate={success_rate:.3f} mean_final_distance={mean_final_distance:.3f} "
        "episodes={num_episodes}".format(**summary)
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", default="references/ViNL/resources/maps/*.png")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--episode-id", type=int, default=None)
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--world-size", type=float, default=12.0)
    parser.add_argument("--wall-height", type=float, default=0.7)
    parser.add_argument("--start", default=None)
    parser.add_argument("--goal", default=None)
    parser.add_argument("--navigator", choices=("direct", "astar"), default="direct")
    parser.add_argument("--waypoint-lookahead", type=float, default=0.8)
    parser.add_argument("--policy", choices=("trot", "zero", "random"), default="trot")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--checkpoint-pattern",
        default=None,
        help="Optional per-map checkpoint path pattern. Supports {map}.",
    )
    parser.add_argument("--nav-checkpoint", type=Path, default=None)
    parser.add_argument("--low-level-checkpoint", type=Path, default=None)
    parser.add_argument("--nav-interval", type=int, default=25)
    parser.add_argument("--obs-noise", type=float, default=-1.0)
    parser.add_argument("--impl", default="jax", choices=("jax",))
    parser.add_argument("--output-dir", default="outputs/eval_vinl")
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--render-every", type=int, default=4)
    parser.add_argument("--camera", default=None)
    parser.add_argument("--menagerie", default=None)
    parser.add_argument("--no-obstacles", action="store_true")
    parser.add_argument("--no-video", action="store_true", default=True)
    parser.add_argument("--videos", action="store_false", dest="no_video")
    return parser.parse_args()


def _checkpoint_for_map(args: argparse.Namespace, map_path: Path) -> Path | None:
    if args.checkpoint_pattern is None:
        return args.checkpoint
    return Path(args.checkpoint_pattern.format(map=map_path.stem))


def _maps(args: argparse.Namespace) -> list[Path]:
    paths = [Path(p) for p in sorted(glob.glob(args.maps))]
    if not paths:
        direct = Path(args.maps)
        if direct.exists():
            paths = [direct]
    if not paths:
        raise FileNotFoundError(f"No maps matched {args.maps}")
    return paths


def _summary(rows: list[dict]) -> dict[str, float | int]:
    success = np.array([float(row["success"]) for row in rows], dtype=float)
    final_distance = np.array([float(row["final_distance"]) for row in rows])
    dist_traveled = np.array([float(row["dist_traveled"]) for row in rows])
    return {
        "num_episodes": len(rows),
        "success_rate": float(success.mean()) if len(rows) else 0.0,
        "mean_final_distance": float(final_distance.mean()) if len(rows) else 0.0,
        "mean_dist_traveled": float(dist_traveled.mean()) if len(rows) else 0.0,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
