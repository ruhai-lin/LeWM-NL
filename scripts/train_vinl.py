"""Train Barkour PPO policies for the ViNL-MuJoCo pipeline."""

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
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=True"
)

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
import jax
from mujoco_playground import registry
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params

from envs.barkour import BarkourNavigation
from envs.barkour import configure_menagerie_cache
from envs.navigation_task import BarkourNavPolicyTask
from envs.navigation_task import default_nav_config
from envs.terrain import DEFAULT_MAP
from envs.terrain import load_map
from mujoco_playground._src import mjx_env
from scripts.play_vinl import _load_policy


def main() -> None:
    args = _parse_args()
    configure_menagerie_cache(args.menagerie)
    mjx_env.ensure_menagerie_exists()

    env = _make_env(args)
    eval_env = _make_env(args)
    params = locomotion_params.brax_ppo_config("BarkourJoystick", args.impl)
    _apply_overrides(params, args)

    run_name = args.run_name or _default_run_name(args)
    logdir = (Path(args.logdir) / run_name).resolve()
    checkpoint_dir = logdir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (logdir / "train_config.json").write_text(
        json.dumps(_run_metadata(args, params), indent=2) + "\n"
    )

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks, **params.network_factory
    )
    training_params = dict(params)
    del training_params["network_factory"]
    num_eval_envs = training_params.pop("num_eval_envs")

    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")
    print(f"Stage: {args.stage}")
    print(f"Logdir: {logdir}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"PPO params:\n{params}")

    times = [time.monotonic()]

    def progress(num_steps, metrics):
        times.append(time.monotonic())
        reward = metrics.get("eval/episode_reward")
        if reward is not None:
            print(f"{num_steps}: eval/episode_reward={float(reward):.3f}")

    ppo.train(
        environment=env,
        eval_env=eval_env,
        progress_fn=progress,
        network_factory=network_factory,
        save_checkpoint_path=checkpoint_dir,
        restore_checkpoint_path=_checkpoint_arg(args.restore),
        wrap_env_fn=wrapper.wrap_for_brax_training,
        num_eval_envs=num_eval_envs,
        seed=args.seed,
        max_devices_per_host=args.max_devices_per_host,
        **training_params,
    )
    print(f"Done. Elapsed seconds: {time.monotonic() - times[0]:.1f}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("locomotion", "map", "nav"),
        default="locomotion",
        help="locomotion trains velocity tracking; map adds walls; nav trains high-level commands.",
    )
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--impl", choices=("jax",), default="jax")
    parser.add_argument("--num-timesteps", type=int, default=100_000_000)
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--num-eval-envs", type=int, default=128)
    parser.add_argument("--num-evals", type=int, default=10)
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-minibatches", type=int, default=32)
    parser.add_argument("--num-updates-per-batch", type=int, default=4)
    parser.add_argument("--unroll-length", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-cost", type=float, default=1e-2)
    parser.add_argument("--obs-noise", type=float, default=0.05)
    parser.add_argument("--max-devices-per-host", type=int, default=8)
    parser.add_argument("--logdir", default="outputs/train_vinl")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--restore", default=None)
    parser.add_argument(
        "--low-level-checkpoint",
        default=None,
        help="Frozen Barkour checkpoint used by --stage nav.",
    )
    parser.add_argument("--nav-interval", type=int, default=25)
    parser.add_argument("--menagerie", default=None)
    return parser.parse_args()


def _make_env(args: argparse.Namespace):
    overrides = {
        "impl": args.impl,
        "episode_length": args.episode_length,
        "obs_noise": args.obs_noise,
    }
    if args.stage == "locomotion":
        return registry.load("BarkourJoystick", config_overrides=overrides)
    terrain = load_map(args.map, seed=args.seed)
    if args.stage == "nav":
        if args.low_level_checkpoint is None:
            raise ValueError("--stage nav requires --low-level-checkpoint")
        base_env = BarkourNavigation(
            terrain, config_overrides=overrides, add_obstacles=True
        )
        low_policy = _load_policy(
            Path(args.low_level_checkpoint),
            base_env.observation_size,
            base_env.action_size,
        )
        nav_config = default_nav_config()
        nav_config.nav_interval = args.nav_interval
        return BarkourNavPolicyTask(
            terrain,
            low_policy=low_policy,
            config_overrides=overrides,
            nav_config=nav_config,
            add_obstacles=True,
        )
    return BarkourNavigation(terrain, config_overrides=overrides, add_obstacles=True)


def _apply_overrides(params, args: argparse.Namespace) -> None:
    params.num_timesteps = args.num_timesteps
    params.num_envs = args.num_envs
    params.num_eval_envs = args.num_eval_envs
    params.num_evals = args.num_evals
    params.episode_length = args.episode_length
    params.batch_size = args.batch_size
    params.num_minibatches = args.num_minibatches
    params.num_updates_per_batch = args.num_updates_per_batch
    params.unroll_length = args.unroll_length
    params.learning_rate = args.learning_rate
    params.entropy_cost = args.entropy_cost


def _default_run_name(args: argparse.Namespace) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{args.stage}-{Path(args.map).stem}-seed{args.seed}-{stamp}"


def _checkpoint_arg(path: str | None) -> str | None:
    if not path:
        return None
    checkpoint = Path(path).resolve()
    if (checkpoint / "ppo_network_config.json").exists():
        return str(checkpoint)
    children = sorted(
        child
        for child in checkpoint.iterdir()
        if child.is_dir() and (child / "ppo_network_config.json").exists()
    )
    if children:
        return str(children[-1])
    return str(checkpoint)


def _run_metadata(args: argparse.Namespace, params) -> dict:
    args_dict = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    return {
        "args": args_dict,
        "ppo": params.to_dict(),
    }


if __name__ == "__main__":
    main()
