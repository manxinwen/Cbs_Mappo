import random
from typing import List, Tuple, Set, Optional, Dict

import numpy as np


class PermanentObstacleManager:
    """永久障碍物管理器"""

    def __init__(
        self,
        grid_shape: Tuple[int, int],
        spawn_prob: float = 0.02,
        initial_density: float = 0.05,
        on_path_prob: float = 0.8,
        seed: Optional[int] = None,
    ):
        self.rows, self.cols = grid_shape
        self.spawn_prob = spawn_prob
        self.initial_density = initial_density
        self.on_path_prob = on_path_prob

        self.obstacles: Set[Tuple[int, int]] = set()
        self.obstacle_history: Dict[Tuple[int, int], int] = {}
        self.step_count = 0

        self.rng = random.Random(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        self.obstacles.clear()
        self.obstacle_history.clear()
        self.step_count = 0
        if seed is not None:
            self.rng = random.Random(seed)

    def spawn_initial(self, empty_cells: List[Tuple[int, int]]) -> None:
        num_obs = int(len(empty_cells) * self.initial_density)
        if num_obs > 0:
            selected = self.rng.sample(empty_cells, min(num_obs, len(empty_cells)))
            for pos in selected:
                self._add_obstacle(pos, step=0)

    def spawn_step(
        self,
        empty_cells: List[Tuple[int, int]],
        cbs_paths: Optional[List[List[Tuple[int, int]]]] = None,
    ) -> List[Tuple[int, int]]:
        self.step_count += 1
        new_obstacles = []

        if self.rng.random() >= self.spawn_prob:
            return new_obstacles

        if cbs_paths and self.rng.random() < self.on_path_prob:
            path_cells = []
            for path in cbs_paths:
                future_idx = min(len(path) // 2, len(path) - 1)
                path_cells.extend(path[future_idx:])

            available_path = [p for p in path_cells if p not in self.obstacles and p in empty_cells]

            if available_path:
                pos = self.rng.choice(available_path)
                self._add_obstacle(pos, self.step_count)
                new_obstacles.append(pos)
                return new_obstacles

        available = [p for p in empty_cells if p not in self.obstacles]
        if available:
            pos = self.rng.choice(available)
            self._add_obstacle(pos, self.step_count)
            new_obstacles.append(pos)

        return new_obstacles

    def _add_obstacle(self, pos: Tuple[int, int], step: int) -> None:
        self.obstacles.add(pos)
        self.obstacle_history[pos] = step

    def apply_to_grid(self, grid: np.ndarray) -> np.ndarray:
        new_grid = grid.copy()
        for (i, j) in self.obstacles:
            if 0 <= i < self.rows and 0 <= j < self.cols:
                new_grid[i, j] = 1
        return new_grid

    def get_obstacle_count(self) -> int:
        return len(self.obstacles)

    def get_density(self) -> float:
        total_cells = self.rows * self.cols
        return len(self.obstacles) / total_cells if total_cells > 0 else 0.0

    def is_blocked(self, pos: Tuple[int, int]) -> bool:
        return pos in self.obstacles

    def get_info(self) -> dict:
        return {
            "count": len(self.obstacles),
            "density": self.get_density(),
            "step_count": self.step_count,
            "latest_spawn_step": max(self.obstacle_history.values()) if self.obstacle_history else 0,
        }
