# Pac-Man RL Agent

This project trains a Pac-Man agent with reinforcement learning so it improves by playing repeatedly. It uses a local Python Pac-Man environment, `gymnasium` for the RL API, `stable-baselines3` for PPO training, and `pygame` for visual execution.

The game logic now includes power mushrooms: when Pac-Man eats a mushroom, ghosts become vulnerable for a short time and Pac-Man can eat them. New mushrooms can also spawn during the episode roughly every 10-15 seconds of game time to keep runs fairer. The reward design is now survival-first, so Pac-Man is trained to hide from nearby ghosts, open distance, and only switch into attack mode after getting a mushroom. A full win requires clearing the pellets, clearing the mushrooms, and eating all ghosts at least once.

## What is included

- A self-contained Pac-Man-like environment implemented in Python
- PPO-based reinforcement learning training
- Checkpoint save/load support
- Play mode to watch the trained agent
- A reproducible Windows setup using a virtual environment named `roche-ai`

## Important Python version note

Use **Python 3.9** for this project. PyTorch and `stable-baselines3` are much more reliable on Python 3.9 for this stack.

## Project structure

```text
roche-ai/
+-- main.py
+-- README.md
+-- requirements.txt
+-- src/
    +-- pacman_ai/
        +-- __init__.py
        +-- cli.py
        +-- config.py
        +-- environment.py
        +-- training.py
```

## 1. Create and activate the virtual environment

From the repository root:

```powershell
py -3.9 -m venv roche-ai
.\roche-ai\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\roche-ai\Scripts\Activate.ps1
```

Upgrade packaging tools:

```powershell
python -m pip install --upgrade pip setuptools wheel
```

## 2. Install dependencies

```powershell
pip install -r requirements.txt
```

## 3. Train the Pac-Man agent

This trains a PPO agent and stores the model under `models/`.

```powershell
python .\main.py train --timesteps 700000
```

Useful options:

```powershell
python .\main.py train --timesteps 700000 --model-path models\pacman_ppo.zip
python .\main.py train --timesteps 1000000 --seed 7
```

## 4. Watch the trained agent play

```powershell
python .\main.py play --model-path models\pacman_ppo.zip
```

Run a faster headless evaluation:

```powershell
python .\main.py evaluate --model-path models\pacman_ppo.zip --episodes 20
```

For a deterministic policy rollout instead of the default stochastic policy:

```powershell
python .\main.py evaluate --model-path models\pacman_ppo.zip --episodes 20 --deterministic
python .\main.py play --model-path models\pacman_ppo.zip --deterministic
```

## 5. Run a random baseline

This is useful to compare trained vs. untrained behavior:

```powershell
python .\main.py random-play
```

## How the learning works

- The agent sees the board as a numeric observation tensor
- It chooses one of four actions: up, down, left, right
- Rewards encourage useful play:
  - Staying alive and opening distance from ghosts
  - Eating pellets
  - Eating power mushrooms
  - Reaching mushrooms when danger is close
  - Chasing ghosts while powered up
  - Eating ghosts after a power mushroom
  - Clearing the board
- Penalties discourage poor play:
  - Wasting steps
  - Invalid movement into walls
  - Revisiting the same safe corner repeatedly
  - Getting caught by ghosts
- PPO improves the policy over repeated episodes

## Environment rules

- Small grid-based maze
- Walls, pellets, power mushrooms, Pac-Man, and two ghosts
- Ghosts chase Pac-Man normally and flee while vulnerable
- Extra power mushrooms can spawn mid-run every 10-15 seconds of game time
- Episode ends if:
  - Pac-Man clears pellets and apples and eats all ghosts at least once
  - Pac-Man is caught
  - Step limit is reached

## Local replication checklist

1. Open PowerShell in this repo root
2. Create the venv with `py -3.9 -m venv roche-ai`
3. Activate it with `.\roche-ai\Scripts\Activate.ps1`
4. Install packages with `pip install -r requirements.txt`
5. Train with `python .\main.py train --timesteps 700000`
6. Watch the result with `python .\main.py play --model-path models\pacman_ppo.zip`

## Notes

- The first trained model may still be weak if you use low timesteps. Increase training time to improve play.
- CPU-only training is supported by default.
- If PyTorch detects GPU support, it can use it automatically.
- The root `main.py` file injects `src/` into `sys.path`, so you can run everything directly from the repo root without extra environment variables.

## Suggested training progression

- `50000` timesteps: smoke test only
- `300000` timesteps: behavior starts to stabilize
- `700000+` timesteps: realistic target for higher survival and win rate
- `1000000+` timesteps: best chance of pushing toward 50%+ win rate

## Troubleshooting

If `pip install` fails because of Python version compatibility, confirm the environment is using Python 3.9:

```powershell
python --version
```

If it does not say `Python 3.9.x`, recreate the venv with:

```powershell
deactivate
Remove-Item -Recurse -Force .\roche-ai
py -3.9 -m venv roche-ai
.\roche-ai\Scripts\Activate.ps1
pip install -r requirements.txt
```
