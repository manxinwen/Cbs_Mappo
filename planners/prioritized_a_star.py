"""
Prioritized A* (PA*) 规划器

将多智能体路径规划 (MAPF) 分解为按优先级顺序的单智能体时空 A* 搜索。
相比完整的 CBS，PA* 以牺牲全局最优性为代价换取多项式时间复杂度，
适用于在线实时规划场景（如仓储 AGV）。

参考：
- Silver, D. (2005). Cooperative Pathfinding.
- Ma, H., et al. (2019). Searching with Consistent Prioritization for Multi-Agent Path Finding.
"""

import heapq
import random
from contextlib import contextmanager
from typing import List, Tuple, Optional, Dict, Set
import numpy as np

from planners.reservation_table import ReservationTable
from utils.grid_utils import manhattan_distance, get_neighbors


class SpaceTimeAStar:
    """
    单智能体时空 A* 搜索

    在四维状态空间 (x, y, t) 中搜索最短路径，避让预留表中的时空占用。
    """

    # 移动方向：上、下、左、右、等待
    DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]

    def __init__(
        self,
        grid: np.ndarray,
        reservation_table: ReservationTable,
        max_time: int = 256,
    ):
        """
        Args:
            grid: 2D 地图数组 (0=空地, 1=障碍)
            reservation_table: 时空预留表（包含其他智能体的路径）
            max_time: 最大搜索时间步（防止无限等待）
        """
        self.grid = grid
        self.rows, self.cols = grid.shape
        self.reservation_table = reservation_table
        self.max_time = max_time

    def search(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        agent_id: int,
        start_time: int = 0,
    ) -> Optional[List[Tuple[int, int, int]]]:
        """
        执行时空 A* 搜索

        Args:
            start: (x, y) 起始位置
            goal: (x, y) 目标位置
            agent_id: 当前智能体 ID（用于排除自身预留）
            start_time: 起始时间步

        Returns:
            时空路径 [(x, y, t), ...]，如果无解则返回 None
        """
        # 简单情况：起点即终点
        if start == goal:
            return [(start[0], start[1], start_time)]

        # A* 优先队列: (f_score, g_score, x, y, t, parent_key)
        # f = g + h, g = 实际步数, h = 曼哈顿距离启发式
        open_set = []
        start_h = manhattan_distance(start, goal)
        heapq.heappush(
            open_set,
            (start_h, 0, start[0], start[1], start_time, None)
        )

        # 访问记录: {(x, y, t): (g_score, parent_key)}
        visited: Dict[Tuple[int, int, int], Tuple[int, Optional[Tuple]]] = {}
        start_key = (start[0], start[1], start_time)
        visited[start_key] = (0, None)

        # 闭集合（已扩展的节点）
        closed: Set[Tuple[int, int, int]] = set()

        while open_set:
            f, g, x, y, t, parent = heapq.heappop(open_set)
            key = (x, y, t)

            if key in closed:
                continue
            closed.add(key)

            # 检查是否到达目标
            if (x, y) == goal:
                # 重构路径
                path = []
                cur_key = key
                while cur_key is not None:
                    cx, cy, ct = cur_key
                    path.append((cx, cy, ct))
                    cur_key = visited[cur_key][1]
                path.reverse()
                return path

            # 扩展邻居
            for dx, dy in self.DIRECTIONS:
                nx, ny = x + dx, y + dy
                nt = t + 1

                # 时间上限检查
                if nt > self.max_time:
                    continue

                # 边界检查
                if not (0 <= nx < self.rows and 0 <= ny < self.cols):
                    continue

                # 静态障碍检查
                if self.grid[nx, ny] == 1:
                    continue

                nkey = (nx, ny, nt)
                if nkey in closed:
                    continue

                # 节点冲突检查（该时空节点是否被其他智能体占用）
                if not self.reservation_table.is_node_available((nx, ny), nt, agent_id):
                    continue

                # 边冲突检查（交换冲突）
                if not self.reservation_table.is_edge_available(
                    (x, y), (nx, ny), nt, agent_id
                ):
                    continue

                # 计算新代价
                new_g = g + 1

                # 如果已访问且新路径不更优，跳过
                if nkey in visited and visited[nkey][0] <= new_g:
                    continue

                # 启发式（曼哈顿距离）
                h = manhattan_distance((nx, ny), goal)
                new_f = new_g + h

                visited[nkey] = (new_g, key)
                heapq.heappush(
                    open_set,
                    (new_f, new_g, nx, ny, nt, key)
                )

        # 无可用路径
        return None


class PrioritizedAStarPlanner:
    """
    基于优先级排序的 A* 多智能体路径规划器 (PA*)

    将 MAPF 分解为多个单智能体时空 A* 搜索，按优先级顺序依次规划，
    已规划智能体的路径写入预留表供后续智能体避让。
    """

    PRIORITY_RULES = ["shortest_path_first", "longest_path_first", "random"]

    def __init__(
        self,
        grid: np.ndarray,
        priority_rule: str = "shortest_path_first",
        max_time: int = 256,
    ):
        """
        Args:
            grid: 2D 地图数组 (0=空地, 1=障碍)
            priority_rule: 优先级规则
                - "shortest_path_first": 最短曼哈顿距离优先（简单场景）
                - "longest_path_first": 最长距离优先（减少后续冲突）
                - "random": 随机优先级
            max_time: 单智能体 A* 的最大搜索时间步
        """
        if priority_rule not in self.PRIORITY_RULES:
            raise ValueError(
                f"Unknown priority_rule: {priority_rule}. "
                f"Must be one of {self.PRIORITY_RULES}"
            )

        self.grid = grid
        self.priority_rule = priority_rule
        self.max_time = max_time
        self.reservation_table = ReservationTable()

    @contextmanager
    def _clear_goal_cells(self, goals: List[Tuple[int, int]]):
        """上下文管理器：临时将目标格子标记为空地。

        方案B中目标位于货架(1)上，A*搜索无法到达货架格子。
        此方法在规划期间临时清空目标格子，退出时自动恢复。
        """
        saved = {}
        for gx, gy in goals:
            saved[(gx, gy)] = self.grid[gx, gy]
            self.grid[gx, gy] = 0
        try:
            yield
        finally:
            for (gx, gy), val in saved.items():
                self.grid[gx, gy] = val

    def plan(
        self,
        starts: List[Tuple[int, int]],
        goals: List[Tuple[int, int]],
        existing_paths: Optional[Dict[int, List[Tuple[int, int, int]]]] = None,
    ) -> Optional[List[List[Tuple[int, int, int]]]]:
        """
        为所有智能体规划无冲突路径

        Args:
            starts: 起始位置列表 [(x,y), ...]
            goals: 目标位置列表 [(x,y), ...]
            existing_paths: 可选，已存在的路径（用于增量重规划时确定优先级）

        Returns:
            每个智能体的时空路径列表，如果无解则返回 None
        """
        num_agents = len(starts)
        assert len(goals) == num_agents, "starts 和 goals 长度必须一致"

        # 计算优先级顺序
        priorities = self._compute_priorities(starts, goals, num_agents, existing_paths)

        # 清空预留表
        self.reservation_table.clear()

        # 预加载已有路径（增量重规划场景）
        if existing_paths:
            for agent_id, path in existing_paths.items():
                self.reservation_table.reserve_path(agent_id, path)

        paths: List[Optional[List[Tuple[int, int, int]]]] = [None] * num_agents
        planner = SpaceTimeAStar(self.grid, self.reservation_table, self.max_time)

        # 方案B：目标可能在货架上，临时清空目标格子
        with self._clear_goal_cells(goals):
            for agent_id in priorities:
                path = planner.search(
                    start=starts[agent_id],
                    goal=goals[agent_id],
                    agent_id=agent_id,
                    start_time=0,
                )

                if path is None:
                    # 规划失败：尝试用 relaxed priority 重排
                    return self._replan_with_relaxed_priority(
                        starts, goals, priorities, agent_id, existing_paths
                    )

                paths[agent_id] = path
                self.reservation_table.reserve_path(agent_id, path)

        return paths

    def _compute_priorities(
        self,
        starts: List[Tuple[int, int]],
        goals: List[Tuple[int, int]],
        num_agents: int,
        existing_paths: Optional[Dict[int, List[Tuple[int, int, int]]]] = None,
    ) -> List[int]:
        """计算优先级顺序"""
        if self.priority_rule == "shortest_path_first":
            distances = [
                manhattan_distance(starts[i], goals[i])
                for i in range(num_agents)
            ]
            return sorted(range(num_agents), key=lambda i: distances[i])

        elif self.priority_rule == "longest_path_first":
            distances = [
                manhattan_distance(starts[i], goals[i])
                for i in range(num_agents)
            ]
            return sorted(range(num_agents), key=lambda i: -distances[i])

        elif self.priority_rule == "random":
            order = list(range(num_agents))
            random.shuffle(order)
            return order

        return list(range(num_agents))

    def _replan_with_relaxed_priority(
        self,
        starts: List[Tuple[int, int]],
        goals: List[Tuple[int, int]],
        original_priorities: List[int],
        failed_agent: int,
        existing_paths: Optional[Dict[int, List[Tuple[int, int, int]]]] = None,
    ) -> Optional[List[List[Tuple[int, int, int]]]]:
        """
        当某智能体规划失败时，尝试降低其优先级并重排

        策略：将失败智能体移到优先级队列末尾，让其拥有更多时空资源
        """
        num_agents = len(starts)

        # 构建新优先级：失败智能体放到最后
        new_priorities = [a for a in original_priorities if a != failed_agent]
        new_priorities.append(failed_agent)

        # 重新清空并规划
        self.reservation_table.clear()

        if existing_paths:
            for agent_id, path in existing_paths.items():
                if agent_id != failed_agent:
                    self.reservation_table.reserve_path(agent_id, path)

        paths: List[Optional[List[Tuple[int, int, int]]]] = [None] * num_agents
        planner = SpaceTimeAStar(self.grid, self.reservation_table, self.max_time)

        # 方案B：目标可能在货架上，临时清空目标格子
        with self._clear_goal_cells(goals):
            for agent_id in new_priorities:
                path = planner.search(
                    start=starts[agent_id],
                    goal=goals[agent_id],
                    agent_id=agent_id,
                    start_time=0,
                )
                if path is None:
                    # 仍然失败，返回 None
                    return None
                paths[agent_id] = path
                self.reservation_table.reserve_path(agent_id, path)

        return paths

    def replan_incremental(
        self,
        affected_agent_id: int,
        starts: List[Tuple[int, int]],
        goals: List[Tuple[int, int]],
        current_paths: Dict[int, List[Tuple[int, int, int]]],
    ) -> Optional[Dict[int, List[Tuple[int, int, int]]]]:
        """
        增量重规划：仅重新规划受影响的智能体及其后续优先级智能体

        相比全局重规划，计算开销可降低 50%–80%。

        Args:
            affected_agent_id: 受影响的智能体 ID（如路径被永久障碍物阻断）
            starts: 所有智能体的当前位置
            goals: 所有智能体的目标位置
            current_paths: 当前所有智能体的路径 {agent_id: path}

        Returns:
            更新后的路径字典，如果无解则返回 None
        """
        num_agents = len(starts)

        # 计算优先级顺序
        priorities = self._compute_priorities(
            starts, goals, num_agents, current_paths
        )

        # 找到 affected_agent_id 在优先级中的索引
        try:
            affected_idx = priorities.index(affected_agent_id)
        except ValueError:
            affected_idx = 0

        # 需要重规划的智能体：从 affected_idx 开始的所有智能体
        agents_to_replan = priorities[affected_idx:]
        agents_to_keep = priorities[:affected_idx]

        # 清空预留表并保留未受影响的智能体路径
        self.reservation_table.clear()
        new_paths: Dict[int, List[Tuple[int, int, int]]] = {}

        for agent_id in agents_to_keep:
            if agent_id in current_paths:
                path = current_paths[agent_id]
                new_paths[agent_id] = path
                self.reservation_table.reserve_path(agent_id, path)

        # 重新规划受影响的智能体
        planner = SpaceTimeAStar(self.grid, self.reservation_table, self.max_time)

        # 方案B：目标可能在货架上，临时清空目标格子
        with self._clear_goal_cells(goals):
            for agent_id in agents_to_replan:
                path = planner.search(
                    start=starts[agent_id],
                    goal=goals[agent_id],
                    agent_id=agent_id,
                    start_time=0,
                )
                if path is None:
                    return None  # 增量重规划失败

                new_paths[agent_id] = path
                self.reservation_table.reserve_path(agent_id, path)

        return new_paths

    def set_grid(self, grid: np.ndarray) -> None:
        """更新规划器使用的地图（用于动态障碍物场景）"""
        self.grid = grid
        self.rows, self.cols = grid.shape


