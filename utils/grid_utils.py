"""
网格工具函数
处理地图解析、坐标转换、路径可视化等
"""
import numpy as np
from typing import List, Tuple, Set, Optional


class GridParser:
    """ASCII 地图解析器"""

    # 符号定义
    EMPTY = "."      # 空地
    OBSTACLE = "#"   # 障碍物
    AGENT = "A"      # 智能体起点（可选）
    TARGET = "T"     # 目标点（可选）

    @classmethod
    def parse(cls, map_str: str) -> np.ndarray:
        """
        解析 ASCII 地图字符串为 numpy 数组

        Args:
            map_str: ASCII 地图，如 ".....#....."

        Returns:
            2D numpy 数组: 0=空地, 1=障碍物
        """
        lines = map_str.strip().split("\n")
        rows = len(lines)
        cols = max(len(line) for line in lines)

        grid = np.zeros((rows, cols), dtype=np.int32)

        for i, line in enumerate(lines):
            for j, char in enumerate(line):
                if char == cls.OBSTACLE:
                    grid[i, j] = 1
                elif char == cls.EMPTY:
                    grid[i, j] = 0
                # AGENT 和 TARGET 符号在 POGEMA 中由配置单独指定

        return grid

    @classmethod
    def to_ascii(cls, grid: np.ndarray) -> str:
        """将 numpy 数组转回 ASCII 字符串"""
        lines = []
        for row in grid:
            line = "".join("#" if cell else "." for cell in row)
            lines.append(line)
        return "\n".join(lines)

    @classmethod
    def get_empty_cells(cls, grid: np.ndarray) -> List[Tuple[int, int]]:
        """获取所有空格子的坐标"""
        rows, cols = grid.shape
        empty = []
        for i in range(rows):
            for j in range(cols):
                if grid[i, j] == 0:
                    empty.append((i, j))
        return empty


def manhattan_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> int:
    """曼哈顿距离"""
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


def get_local_grid(
    grid: np.ndarray, 
    center: Tuple[int, int], 
    radius: int
) -> np.ndarray:
    """
    获取以 center 为中心、radius 为半径的局部网格（泡泡圈）

    Args:
        grid: 全局地图
        center: (row, col) 中心坐标
        radius: 观测半径

    Returns:
        (2*radius+1, 2*radius+1) 的局部网格，越界部分填充为 1（障碍物）
    """
    rows, cols = grid.shape
    size = 2 * radius + 1
    local = np.ones((size, size), dtype=np.int32)  # 默认越界=障碍

    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            gi, gj = center[0] + di, center[1] + dj
            li, lj = di + radius, dj + radius

            if 0 <= gi < rows and 0 <= gj < cols:
                local[li, lj] = grid[gi, gj]

    return local


def is_valid_move(
    grid: np.ndarray, 
    pos: Tuple[int, int], 
    new_pos: Tuple[int, int]
) -> bool:
    """检查移动是否合法（不越界、不撞墙）"""
    rows, cols = grid.shape
    ni, nj = new_pos

    if not (0 <= ni < rows and 0 <= nj < cols):
        return False
    if grid[ni, nj] == 1:
        return False

    return True


def get_neighbors(
    grid: np.ndarray, 
    pos: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """获取某位置的四邻域可行走格子"""
    rows, cols = grid.shape
    i, j = pos
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    neighbors = []
    for di, dj in directions:
        ni, nj = i + di, j + dj
        if 0 <= ni < rows and 0 <= nj < cols and grid[ni, nj] == 0:
            neighbors.append((ni, nj))

    return neighbors
