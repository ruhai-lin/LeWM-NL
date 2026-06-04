"""Train the Barkour locomotion teacher on the obstacle field.

PPO over many parallel ObstacleField envs (the ViNL "lots of robots wandering a
cluttered field" setting). The playground Barkour joystick base already walks and
samples randomized velocity+yaw commands, so the teacher learns to walk, turn,
and -- with the foot-obstacle-collision penalty -- step over the scattered
obstacles. This privileged teacher is what train_vinl / train_lewmnl distill from.
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from etils import epath
import jax
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params
from mujoco_playground._src import mjx_env

from env.field import ObstacleField


def _menagerie() -> None:
    cache = Path.home() / ".cache" / "lewm-nl" / "mujoco_menagerie"
    cache.parent.mkdir(parents=True, exist_ok=True)
    mjx_env.EXTERNAL_DEPS_PATH = epath.Path(cache.parent)
    mjx_env.MENAGERIE_PATH = epath.Path(cache)
    mjx_env.ensure_menagerie_exists()


def _make_env(args, density):
    return ObstacleField(
        config_overrides={
            "episode_length": args.episode_length,
            "impl": "jax",
            "obs_noise": args.obs_noise,
        },
        plane_size=args.plane_size,
        density=density,
        obstacle_seed=args.obstacle_seed,
        foot_collision_penalty=args.foot_collision_penalty,
        randomize_spawn=True,
    )


def main() -> None:
    args = _parse_args()
    _menagerie()

    # Density curriculum: train sequential stages of increasing obstacle density,
    # each warm-started from the previous stage. The teacher obs is 652-dim and
    # density-independent, so PPO params restore cleanly across stages. This is
    # the MJX-friendly analogue of ViNL's spatial difficulty curriculum (it tiles
    # easy->hard cells; we can't vary terrain per-env under one shared MJX model,
    # so we vary it across training stages instead). The robot spawns at a random
    # free cell + one of 8 headings each reset (randomize_spawn) so it stays
    # immersed in the large field instead of walking out of the clutter.
    curriculum = [int(d) for d in args.density_curriculum.split(",")] if args.density_curriculum else [args.density]
    if args.stage_timesteps:
        stage_steps = [int(s) for s in args.stage_timesteps.split(",")]
        assert len(stage_steps) == len(curriculum), "stage-timesteps must match curriculum length"
    else:
        stage_steps = [args.num_timesteps // len(curriculum)] * len(curriculum)

    run_name = args.run_name or f"teacher-curr-{dt.datetime.now():%Y%m%d-%H%M%S}"
    logdir = (Path(args.logdir) / run_name).resolve()
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "config.json").write_text(
        json.dumps({**vars(args), "curriculum": curriculum, "stage_steps": stage_steps}, indent=2) + "\n"
    )
    print(f"JAX devices: {jax.devices()}  logdir: {logdir}")
    print(f"Curriculum (density:timesteps): {list(zip(curriculum, stage_steps))}")

    restore = _abs(args.restore)
    final_ckpt = None
    t0 = time.monotonic()
    for stage, (density, n_steps) in enumerate(zip(curriculum, stage_steps)):
        env, eval_env = _make_env(args, density), _make_env(args, density)
        params = locomotion_params.brax_ppo_config("BarkourJoystick", "jax")
        params.num_timesteps = n_steps
        params.num_envs = args.num_envs
        params.num_eval_envs = args.num_eval_envs
        params.num_evals = args.num_evals
        params.episode_length = args.episode_length

        ckpt_dir = logdir / f"stage{stage}_d{density}" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        network_factory = functools.partial(ppo_networks.make_ppo_networks, **params.network_factory)
        train_params = dict(params)
        del train_params["network_factory"]
        num_eval_envs = train_params.pop("num_eval_envs")

        print(f"\n=== Stage {stage}: density={density}, timesteps={n_steps}, "
              f"restore={'(scratch)' if restore is None else restore} ===", flush=True)

        def progress(step, metrics, _d=density, _s=stage):
            r = metrics.get("eval/episode_reward")
            if r is not None:
                print(f"[stage{_s} d{_d}] {step}: eval/episode_reward={float(r):.3f}", flush=True)

        ppo.train(
            environment=env,
            eval_env=eval_env,
            progress_fn=progress,
            network_factory=network_factory,
            save_checkpoint_path=ckpt_dir,
            restore_checkpoint_path=restore,
            wrap_env_fn=wrapper.wrap_for_brax_training,
            num_eval_envs=num_eval_envs,
            seed=args.seed,
            max_devices_per_host=args.max_devices_per_host,
            **train_params,
        )
        final_ckpt = _latest_ckpt(ckpt_dir)
        restore = str(final_ckpt) if final_ckpt else restore
        print(f"Stage {stage} done. latest checkpoint: {final_ckpt}", flush=True)

    print(f"\nDone. {time.monotonic() - t0:.1f}s. Final teacher checkpoint: {final_ckpt}")


def _latest_ckpt(ckpt_dir: Path):
    """Highest-numbered brax checkpoint subdir (one with a ppo_network_config)."""
    cands = [c for c in Path(ckpt_dir).iterdir() if c.is_dir() and (c / "ppo_network_config.json").exists()]
    return max(cands, key=lambda c: int(c.name)) if cands else None


def _abs(path):
    return str(Path(path).resolve()) if path else None


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-timesteps", type=int, default=150_000_000,
                   help="Total timesteps, split evenly across curriculum stages.")
    p.add_argument("--density-curriculum", default="100,200,300",
                   help="Comma list of obstacle densities (8x8-equivalent per-area; "
                        "scatter scales them by area to the actual --plane-size). "
                        "Overrides --density; trains one stage per value.")
    p.add_argument("--stage-timesteps", default=None,
                   help="Comma list of per-stage timesteps (must match curriculum).")
    p.add_argument("--num-envs", type=int, default=8192)
    p.add_argument("--num-eval-envs", type=int, default=64)
    p.add_argument("--num-evals", type=int, default=15)
    p.add_argument("--episode-length", type=int, default=1000)
    p.add_argument("--plane-size", type=float, default=16.0)
    p.add_argument("--density", type=int, default=200)
    p.add_argument("--obstacle-seed", type=int, default=0)
    p.add_argument("--foot-collision-penalty", type=float, default=0.05)
    p.add_argument("--obs-noise", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-devices-per-host", type=int, default=2)
    p.add_argument("--restore", default=None, help="Warm-start checkpoint (652-dim).")
    p.add_argument("--logdir", default="outputs/teacher")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


if __name__ == "__main__":
    main()
