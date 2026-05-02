"""Training and evaluation helpers for the Pac-Man RL project."""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from .config import DEFAULT_MODEL_PATH, MODEL_DIR
from .environment import PacmanEnv


def make_env(render_mode: str | None = None, seed: int | None = None) -> PacmanEnv:
    env = PacmanEnv(render_mode=render_mode, seed=seed)
    return Monitor(env)


def make_curriculum_env(
    ghost_randomness: float,
    power_duration: int,
    max_steps: int,
    seed: int | None = None,
) -> Monitor:
    env = PacmanEnv(
        render_mode=None,
        ghost_randomness=ghost_randomness,
        power_duration=power_duration,
        max_steps=max_steps,
        seed=seed,
    )
    return Monitor(env)


def build_model(env, seed: int | None = None) -> PPO:
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=512,
        gamma=0.999,
        gae_lambda=0.99,
        learning_rate=1.0e-4,
        ent_coef=0.004,
        clip_range=0.10,
        vf_coef=1.0,
        normalize_advantage=True,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [256, 256, 256, 128]},
        seed=seed,
    )


def train_model(
    timesteps: int,
    model_path: Path | None = None,
    seed: int | None = None,
) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    resolved_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    curriculum = [
        {"fraction": 0.20, "ghost_randomness": 0.80, "power_duration": 88, "max_steps": 640},
        {"fraction": 0.25, "ghost_randomness": 0.65, "power_duration": 84, "max_steps": 620},
        {"fraction": 0.25, "ghost_randomness": 0.55, "power_duration": 78, "max_steps": 580},
        {"fraction": 0.30, "ghost_randomness": 0.45, "power_duration": 72, "max_steps": 520},
    ]

    model: PPO | None = None
    for index, stage in enumerate(curriculum):
        stage_steps = max(16384, int(timesteps * stage["fraction"]))
        env = make_vec_env(
            make_curriculum_env,
            n_envs=8,
            seed=None if seed is None else seed + index,
            env_kwargs={
                "ghost_randomness": stage["ghost_randomness"],
                "power_duration": stage["power_duration"],
                "max_steps": stage["max_steps"],
                "seed": None if seed is None else seed + index,
            },
        )

        if model is None:
            model = build_model(env, seed=seed)
        else:
            model.set_env(env)

        print(
            "Curriculum stage "
            f"{index + 1}/{len(curriculum)}: ghost_randomness={stage['ghost_randomness']}, "
            f"power_duration={stage['power_duration']}, "
            f"max_steps={stage['max_steps']}, "
            f"timesteps={stage_steps}"
        )
        model.learn(total_timesteps=stage_steps, progress_bar=False, reset_num_timesteps=False)
        env.close()

    assert model is not None
    model.save(str(resolved_path))
    return resolved_path.with_suffix(".zip")


def load_model(model_path: Path | None = None) -> PPO:
    resolved_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH.with_suffix(".zip")
    return PPO.load(str(resolved_path))


def evaluate_model(
    episodes: int,
    model_path: Path | None = None,
    render: bool = False,
    deterministic: bool = False,
    seed: int | None = None,
) -> dict[str, float]:
    model = load_model(model_path)
    env = PacmanEnv(render_mode="human" if render else None, seed=seed)
    total_reward = 0.0
    wins = 0
    ghost_clear_episodes = 0

    for episode in range(episodes):
        observation, _ = env.reset(seed=None if seed is None else seed + episode)
        terminated = False
        truncated = False
        episode_reward = 0.0
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=deterministic)
            observation, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward

        total_reward += episode_reward
        if info["ghosts_eaten"] >= 2:
            wins += 1
        if info["ghosts_eaten"] >= 2:
            ghost_clear_episodes += 1

    env.close()
    return {
        "episodes": float(episodes),
        "average_reward": total_reward / episodes,
        "win_rate": wins / episodes,
        "ghost_clear_rate": ghost_clear_episodes / episodes,
    }
