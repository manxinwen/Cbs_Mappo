"""
MAPF 标准评价指标

提供所有实验中统一的指标计算函数。
"""
from typing import List, Tuple


def success_rate(agent_done: List[bool]) -> float:
    """到达目标的智能体比例 (Success Rate)."""
    if not agent_done:
        return 0.0
    return sum(agent_done) / len(agent_done)


def sum_of_costs(paths: List[List[Tuple[int, int]]]) -> int:
    """所有智能体路径总步数 (Sum of Costs).

    path 包含起始位置, 因此步数 = len(path) - 1.
    """
    if not paths:
        return 0
    return sum(max(0, len(p) - 1) for p in paths)


def makespan(paths: List[List[Tuple[int, int]]]) -> int:
    """最后到达智能体的完成步数 (Makespan)."""
    if not paths:
        return 0
    return max(max(0, len(p) - 1) for p in paths)
