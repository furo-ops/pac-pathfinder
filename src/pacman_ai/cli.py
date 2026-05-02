"""Command line interface for training and running the Pac-Man agent."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

from .training import evaluate_model, train_model
from .environment import PacmanEnv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pac-Man reinforcement learning project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train a PPO Pac-Man agent")
    train_parser.add_argument("--timesteps", type=int, default=400_000)
    train_parser.add_argument("--model-path", type=Path, default=None)
    train_parser.add_argument("--seed", type=int, default=None)

    play_parser = subparsers.add_parser("play", help="Watch a trained model play")
    play_parser.add_argument("--model-path", type=Path, default=None)
    play_parser.add_argument("--episodes", type=int, default=3)
    play_parser.add_argument("--deterministic", action="store_true")
    play_parser.add_argument("--seed", type=int, default=None)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a trained model headlessly")
    eval_parser.add_argument("--model-path", type=Path, default=None)
    eval_parser.add_argument("--episodes", type=int, default=20)
    eval_parser.add_argument("--deterministic", action="store_true")
    eval_parser.add_argument("--seed", type=int, default=None)

    random_parser = subparsers.add_parser("random-play", help="Run a random-action baseline")
    random_parser.add_argument("--episodes", type=int, default=1)
    random_parser.add_argument("--seed", type=int, default=None)

    return parser


def run_random_play(episodes: int, seed: int | None) -> int:
    env = PacmanEnv(render_mode="human", seed=seed)
    rng = random.Random(seed)

    for episode in range(episodes):
        _, info = env.reset(seed=None if seed is None else seed + episode)
        terminated = False
        truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action = rng.randint(0, env.action_space.n - 1)
            _, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            time.sleep(0.03)

        print(
            f"Episode {episode + 1}: reward={total_reward:.2f}, "
            f"pellets_remaining={info['pellets_remaining']}"
        )

    env.close()
    return 0


def run_play(
    model_path: Path | None,
    episodes: int,
    deterministic: bool,
    seed: int | None,
) -> int:
    stats = evaluate_model(
        episodes=episodes,
        model_path=model_path,
        render=True,
        deterministic=deterministic,
        seed=seed,
    )
    print(
        f"Evaluation complete: average_reward={stats['average_reward']:.2f}, "
        f"win_rate={stats['win_rate']:.2%}, "
        f"ghost_clear_rate={stats['ghost_clear_rate']:.2%}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        model_path = train_model(
            timesteps=args.timesteps,
            model_path=args.model_path,
            seed=args.seed,
        )
        print(f"Model saved to {model_path}")
        return 0

    if args.command == "play":
        return run_play(args.model_path, args.episodes, args.deterministic, args.seed)

    if args.command == "evaluate":
        stats = evaluate_model(
            episodes=args.episodes,
            model_path=args.model_path,
            render=False,
            deterministic=args.deterministic,
            seed=args.seed,
        )
        print(
            f"average_reward={stats['average_reward']:.2f} "
            f"win_rate={stats['win_rate']:.2%} "
            f"ghost_clear_rate={stats['ghost_clear_rate']:.2%}"
        )
        return 0

    if args.command == "random-play":
        return run_random_play(args.episodes, args.seed)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
