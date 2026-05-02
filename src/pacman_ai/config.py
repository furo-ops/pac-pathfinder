"""Shared configuration values for the Pac-Man project."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "pacman_ppo"

GRID_LAYOUT = [
    "#############",
    "#Po...#...oG#",
    "#.##.#.#.##.#",
    "#...........#",
    "#.##.#.#.##.#",
    "#....#.#....#",
    "###.##.##.###",
    "#....#.#....#",
    "#.##.#.#.##.#",
    "#Go..#...o..#",
    "#############",
]

RENDER_FPS = 18
CELL_SIZE = 32
