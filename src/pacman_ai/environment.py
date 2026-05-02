"""Gymnasium environment for a compact Pac-Man-like game."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Iterable

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

from .config import CELL_SIZE, GRID_LAYOUT, RENDER_FPS


Action = int

UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

ACTION_TO_DELTA = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}

COLOR_BG = (0, 0, 0)
COLOR_GRID = (8, 8, 8)
COLOR_WALL = (33, 81, 255)
COLOR_PELLET = (255, 205, 170)
COLOR_POWER_PELLET = (255, 110, 80)
COLOR_PACMAN = (255, 220, 0)
COLOR_GHOSTS = [
    (255, 0, 0),
    (255, 184, 255),
    (0, 255, 255),
    (255, 184, 82),
]
COLOR_GHOST_VULNERABLE = (50, 90, 255)
COLOR_TEXT = (255, 255, 255)
COLOR_TITLE = (255, 210, 0)


@dataclass(frozen=True)
class Position:
    row: int
    col: int

    def move(self, delta: tuple[int, int]) -> "Position":
        return Position(self.row + delta[0], self.col + delta[1])


class PacmanEnv(gym.Env[np.ndarray, Action]):
    """Small grid world where PPO can learn Pac-Man navigation."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": RENDER_FPS}

    def __init__(
        self,
        render_mode: str | None = None,
        max_steps: int = 520,
        ghost_randomness: float = 0.45,
        power_duration: int = 72,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.ghost_randomness = ghost_randomness
        self.power_duration = power_duration

        self._rng = random.Random(seed)
        self._board = [list(row) for row in GRID_LAYOUT]
        self.height = len(self._board)
        self.width = len(self._board[0])
        self.spawn_interval_range = (RENDER_FPS * 3, RENDER_FPS * 5)

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.height, self.width, 7),
            dtype=np.float32,
        )

        self.window: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self._font: pygame.font.Font | None = None
        self._static_background: pygame.Surface | None = None

        self._walls: set[Position] = set()
        self._all_pellets: set[Position] = set()
        self._all_power_pellets: set[Position] = set()
        self._pacman_start = Position(1, 1)
        self._ghost_starts: list[Position] = []
        self._distance_cache: dict[tuple[Position, Position], int] = {}
        self._load_static_layout()

        self.pacman = self._pacman_start
        self.ghosts = list(self._ghost_starts)
        self.pellets = set(self._all_pellets)
        self.power_pellets = set(self._all_power_pellets)
        self.ghost_respawn_queue: list[tuple[Position, int]] = []
        self.eaten_ghosts = 0
        self.power_timer = 0
        self.next_power_spawn_step = 0
        self.direction = RIGHT
        self.visited_counts: dict[Position, int] = {}
        self.steps = 0
        self.score = 0.0

    def _load_static_layout(self) -> None:
        for row in range(self.height):
            for col in range(self.width):
                cell = self._board[row][col]
                pos = Position(row, col)
                if cell == "#":
                    self._walls.add(pos)
                elif cell == ".":
                    self._all_pellets.add(pos)
                elif cell == "o":
                    self._all_power_pellets.add(pos)
                elif cell == "P":
                    self._pacman_start = pos
                elif cell == "G":
                    self._ghost_starts.append(pos)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        self.pacman = self._pacman_start
        self.ghosts = list(self._ghost_starts)
        self.pellets = set(self._all_pellets)
        self.power_pellets = set(self._all_power_pellets)
        self.ghost_respawn_queue = []
        self.eaten_ghosts = 0
        self.power_timer = 0
        self.next_power_spawn_step = self._rng.randint(*self.spawn_interval_range)
        self.direction = RIGHT
        self.visited_counts = {self.pacman: 1}
        self.steps = 0
        self.score = 0.0
        return self._get_observation(), self._get_info()

    def step(self, action: Action) -> tuple[np.ndarray, float, bool, bool, dict]:
        reward = -0.01
        self.steps += 1

        previous_position = self.pacman
        moved = self._move_pacman(action)
        if not moved:
            reward -= 0.25

        if moved:
            reward += self._movement_shaping(previous_position)

        if self.pacman in self.pellets:
            self.pellets.remove(self.pacman)
            reward += 0.1

        if self.pacman in self.power_pellets:
            self.power_pellets.remove(self.pacman)
            self.power_timer = self.power_duration
            reward += 10.0

        reward += self._maybe_spawn_power_mushroom()

        terminated = False
        reward, terminated = self._resolve_pacman_ghost_collisions(reward)

        if not terminated:
            self._move_ghosts()
            reward, terminated = self._resolve_pacman_ghost_collisions(reward)

        self._update_respawning_ghosts()

        if self.power_timer > 0:
            self.power_timer -= 1

        revisit_penalty = 0.018 * max(self.visited_counts.get(self.pacman, 0) - 5, 0)
        reward -= revisit_penalty
        self.visited_counts[self.pacman] = self.visited_counts.get(self.pacman, 0) + 1

        truncated = self.steps >= self.max_steps

        if not terminated and self.eaten_ghosts >= 2:
            reward += 60.0
            terminated = True

        self.score += reward
        observation = self._get_observation()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def _move_pacman(self, action: Action) -> bool:
        delta = ACTION_TO_DELTA.get(action, (0, 0))
        candidate = self.pacman.move(delta)
        if candidate in self._walls or not (0 <= candidate.row < self.height and 0 <= candidate.col < self.width):
            return False
        self.pacman = candidate
        self.direction = action
        return True

    def _movement_shaping(self, previous_position: Position) -> float:
        nearest_ghost_previous = self._nearest_ghost_distance(previous_position)
        nearest_ghost_current = self._nearest_ghost_distance(self.pacman)

        if self.power_timer > 0 and self.ghosts:
            previous_distance = nearest_ghost_previous
            current_distance = nearest_ghost_current
            reward = 0.08 if current_distance < previous_distance else -0.03
            if current_distance <= 2:
                reward += 0.2
            return reward

        danger_reward = 0.0
        if nearest_ghost_current < self.height * self.width:
            if nearest_ghost_current > nearest_ghost_previous:
                danger_reward += 0.12
            elif nearest_ghost_current < nearest_ghost_previous:
                danger_reward -= 0.18

            if nearest_ghost_current <= 2:
                danger_reward -= 0.5
            elif nearest_ghost_current <= 4:
                danger_reward -= 0.15
            elif nearest_ghost_current >= 7:
                danger_reward += 0.04

        mushroom_reward = 0.0
        if self.power_pellets:
            previous_mushroom_distance = min(
                self._path_distance(previous_position, mushroom) for mushroom in self.power_pellets
            )
            current_mushroom_distance = min(
                self._path_distance(self.pacman, mushroom) for mushroom in self.power_pellets
            )
            if nearest_ghost_current <= 6:
                mushroom_reward = 0.35 if current_mushroom_distance < previous_mushroom_distance else -0.12
            else:
                mushroom_reward = 0.12 if current_mushroom_distance < previous_mushroom_distance else -0.03

        pellet_reward = 0.0
        if self.pellets and nearest_ghost_current >= 6:
            previous_pellet_distance = min(self._path_distance(previous_position, pellet) for pellet in self.pellets)
            current_pellet_distance = min(self._path_distance(self.pacman, pellet) for pellet in self.pellets)
            pellet_reward = 0.04 if current_pellet_distance < previous_pellet_distance else -0.015

        return danger_reward + mushroom_reward + pellet_reward

    def _move_ghosts(self) -> None:
        updated: list[Position] = []
        for ghost in self.ghosts:
            valid_moves = [pos for pos in self._neighbors(ghost) if pos not in self._walls]
            if not valid_moves:
                updated.append(ghost)
                continue

            if self.power_timer > 0 and self._rng.random() < 0.45:
                updated.append(ghost)
                continue

            if self._rng.random() < self.ghost_randomness:
                updated.append(self._rng.choice(valid_moves))
                continue

            if self.power_timer > 0:
                best = self._rng.choice(valid_moves)
            else:
                best = min(valid_moves, key=self._distance_to_pacman)
            updated.append(best)
        self.ghosts = updated

    def _resolve_pacman_ghost_collisions(self, reward: float) -> tuple[float, bool]:
        collided = [ghost for ghost in self.ghosts if ghost == self.pacman]
        if not collided:
            return reward, False

        if self.power_timer > 0:
            for ghost in collided:
                self.ghosts.remove(ghost)
                self.ghost_respawn_queue.append((ghost, 12))
                self.eaten_ghosts += 1
                reward += 35.0
            return reward, False

        reward -= 28.0
        return reward, True

    def _update_respawning_ghosts(self) -> None:
        updated_queue: list[tuple[Position, int]] = []
        for spawn, timer in self.ghost_respawn_queue:
            if timer <= 1:
                if spawn != self.pacman and spawn not in self.ghosts:
                    self.ghosts.append(spawn)
                else:
                    updated_queue.append((spawn, 1))
            else:
                updated_queue.append((spawn, timer - 1))
        self.ghost_respawn_queue = updated_queue

    def _maybe_spawn_power_mushroom(self) -> float:
        if self.steps < self.next_power_spawn_step:
            if self.power_timer == 0 and self._nearest_ghost_distance(self.pacman) <= 4:
                return self._spawn_rescue_mushroom()
            return 0.0

        available_positions = [
            Position(row, col)
            for row in range(self.height)
            for col in range(self.width)
            if Position(row, col) not in self._walls
            and Position(row, col) not in self.pellets
            and Position(row, col) not in self.power_pellets
            and Position(row, col) not in self.ghosts
            and Position(row, col) != self.pacman
        ]

        self.next_power_spawn_step = self.steps + self._rng.randint(*self.spawn_interval_range)
        if not available_positions:
            return 0.0

        self.power_pellets.add(self._rng.choice(available_positions))
        return 0.2

    def _spawn_rescue_mushroom(self) -> float:
        candidates = [
            neighbor
            for neighbor in self._neighbors(self.pacman)
            if neighbor not in self._walls
            and neighbor not in self.pellets
            and neighbor not in self.power_pellets
            and neighbor not in self.ghosts
        ]
        if not candidates:
            return 0.0

        safest = max(candidates, key=self._nearest_ghost_distance)
        self.power_pellets.add(safest)
        self.next_power_spawn_step = self.steps + self._rng.randint(*self.spawn_interval_range)
        return 0.4

    def _neighbors(self, pos: Position) -> Iterable[Position]:
        for delta in ACTION_TO_DELTA.values():
            candidate = pos.move(delta)
            if 0 <= candidate.row < self.height and 0 <= candidate.col < self.width:
                yield candidate

    def _distance_to_pacman(self, pos: Position) -> int:
        return self._path_distance(pos, self.pacman)

    def _nearest_ghost_distance(self, pos: Position) -> int:
        if not self.ghosts:
            return self.height * self.width
        return min(self._path_distance(pos, ghost) for ghost in self.ghosts)

    def _path_distance(self, left: Position, right: Position) -> int:
        key = (left, right)
        if key in self._distance_cache:
            return self._distance_cache[key]

        if left == right:
            self._distance_cache[key] = 0
            return 0

        queue: deque[tuple[Position, int]] = deque([(left, 0)])
        visited = {left}

        while queue:
            current, distance = queue.popleft()
            for neighbor in self._neighbors(current):
                if neighbor in self._walls or neighbor in visited:
                    continue
                if neighbor == right:
                    self._distance_cache[(left, right)] = distance + 1
                    self._distance_cache[(right, left)] = distance + 1
                    return distance + 1
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))

        fallback = self.height * self.width
        self._distance_cache[(left, right)] = fallback
        self._distance_cache[(right, left)] = fallback
        return fallback

    def _get_observation(self) -> np.ndarray:
        obs = np.zeros((self.height, self.width, 7), dtype=np.float32)
        for wall in self._walls:
            obs[wall.row, wall.col, 0] = 1.0
        for pellet in self.pellets:
            obs[pellet.row, pellet.col, 1] = 1.0
        for power_pellet in self.power_pellets:
            obs[power_pellet.row, power_pellet.col, 2] = 1.0
        obs[self.pacman.row, self.pacman.col, 3] = 1.0
        for ghost in self.ghosts:
            obs[ghost.row, ghost.col, 4] = 1.0
        obs[:, :, 5] = min(self.steps / self.max_steps, 1.0)
        obs[:, :, 6] = min(self.power_timer / max(self.power_duration, 1), 1.0)
        return obs

    def _get_info(self) -> dict:
        return {
            "score": round(self.score, 3),
            "steps": self.steps,
            "pellets_remaining": len(self.pellets),
            "power_pellets_remaining": len(self.power_pellets),
            "ghosts_eaten": self.eaten_ghosts,
            "powered_up": self.power_timer > 0,
        }

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None

        if self.window is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.window = pygame.display.set_mode(
                    (self.width * CELL_SIZE, self.height * CELL_SIZE + 64)
                )
            else:
                self.window = pygame.Surface((self.width * CELL_SIZE, self.height * CELL_SIZE + 64))
            self.clock = pygame.time.Clock()
            self._font = pygame.font.SysFont("arial", 20, bold=True)
            self._static_background = self._build_static_background()

        assert self._static_background is not None
        canvas = self._static_background.copy()

        for pellet in self.pellets:
            rect = pygame.Rect(pellet.col * CELL_SIZE, pellet.row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.circle(
                canvas,
                COLOR_PELLET,
                rect.center,
                max(CELL_SIZE // 8, 3),
            )
        for power_pellet in self.power_pellets:
            rect = pygame.Rect(power_pellet.col * CELL_SIZE, power_pellet.row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            self._draw_mushroom(canvas, rect.center)

        self._draw_pacman(canvas)

        for index, ghost in enumerate(self.ghosts):
            ghost_color = (
                COLOR_GHOST_VULNERABLE
                if self.power_timer > 0
                else COLOR_GHOSTS[index % len(COLOR_GHOSTS)]
            )
            self._draw_ghost(canvas, ghost, ghost_color)

        if self._font is not None:
            title = self._font.render("PAC-MAN RL", True, COLOR_TITLE)
            text = self._font.render(
                (
                    f"Score: {self.score:.2f}   Steps: {self.steps}   "
                    f"Pellets: {len(self.pellets)}   Mushrooms: {len(self.power_pellets)}   "
                    f"Ghosts eaten: {self.eaten_ghosts}"
                ),
                True,
                COLOR_TEXT,
            )
            canvas.blit(title, (8, self.height * CELL_SIZE + 8))
            canvas.blit(text, (8, self.height * CELL_SIZE + 34))

        if self.render_mode == "human":
            assert self.window is not None
            assert self.clock is not None
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return None
            self.window.blit(canvas, canvas.get_rect())
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
            return None

        return np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))

    def _build_static_background(self) -> pygame.Surface:
        background = pygame.Surface((self.width * CELL_SIZE, self.height * CELL_SIZE + 64))
        background.fill(COLOR_BG)
        for row in range(self.height):
            for col in range(self.width):
                rect = pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                pos = Position(row, col)
                if pos in self._walls:
                    pygame.draw.rect(background, COLOR_WALL, rect, width=3, border_radius=8)
                else:
                    pygame.draw.rect(background, COLOR_GRID, rect)
        return background

    def _draw_pacman(self, canvas: pygame.Surface) -> None:
        center_x = self.pacman.col * CELL_SIZE + CELL_SIZE // 2
        center_y = self.pacman.row * CELL_SIZE + CELL_SIZE // 2
        radius = CELL_SIZE // 2 - 3
        mouth_angle = math.pi / 5
        direction_angle = {
            RIGHT: 0.0,
            LEFT: math.pi,
            UP: -math.pi / 2,
            DOWN: math.pi / 2,
        }[self.direction]

        points = [(center_x, center_y)]
        for angle in np.linspace(
            direction_angle + mouth_angle,
            direction_angle + (2 * math.pi) - mouth_angle,
            28,
        ):
            points.append(
                (
                    center_x + radius * math.cos(angle),
                    center_y + radius * math.sin(angle),
                )
            )
        pygame.draw.polygon(canvas, COLOR_PACMAN, points)

    def _draw_ghost(self, canvas: pygame.Surface, ghost: Position, color: tuple[int, int, int]) -> None:
        left = ghost.col * CELL_SIZE + 4
        top = ghost.row * CELL_SIZE + 4
        width = CELL_SIZE - 8
        height = CELL_SIZE - 8

        body_rect = pygame.Rect(left, top + 6, width, height - 6)
        head_rect = pygame.Rect(left, top, width, height - 8)
        pygame.draw.rect(canvas, color, body_rect)
        pygame.draw.ellipse(canvas, color, head_rect)

        foot_width = width // 4
        for index in range(4):
            foot_rect = pygame.Rect(left + index * foot_width, top + height - 8, foot_width, 8)
            pygame.draw.arc(canvas, color, foot_rect, 0, math.pi, 6)

        eye_y = top + 10
        for eye_x in (left + 8, left + width - 12):
            pygame.draw.circle(canvas, (255, 255, 255), (eye_x, eye_y), 4)
            pygame.draw.circle(canvas, (20, 20, 100), (eye_x + 1, eye_y), 2)

    def _draw_mushroom(self, canvas: pygame.Surface, center: tuple[int, int]) -> None:
        cap_rect = pygame.Rect(center[0] - 8, center[1] - 8, 16, 10)
        stem_rect = pygame.Rect(center[0] - 3, center[1] - 1, 6, 8)
        pygame.draw.ellipse(canvas, COLOR_POWER_PELLET, cap_rect)
        pygame.draw.rect(canvas, (245, 235, 210), stem_rect, border_radius=2)
        pygame.draw.circle(canvas, (255, 230, 200), (center[0] - 4, center[1] - 4), 2)
        pygame.draw.circle(canvas, (255, 230, 200), (center[0] + 4, center[1] - 5), 2)

    def close(self) -> None:
        if self.window is not None and self.render_mode == "human":
            pygame.display.quit()
        if pygame.get_init():
            pygame.quit()
        self.window = None
        self.clock = None
        self._font = None
        self._static_background = None
