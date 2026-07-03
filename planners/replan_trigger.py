"""
轻量级重规划触发器 (Replan Trigger)

设计原则：
1. 轻量级：触发判断复杂度为 O(1) 或 O(N)，不调用规划器
2. 及时性：永久障碍物出现后 1-3 步内触发
3. 防抖动：冷却期机制避免频繁触发

触发条件（组合逻辑，满足任一即触发）：
- 路径阻断检测 (Path Blockage): PA* 路径上出现了永久障碍物
- 执行偏差阈值 (Deviation Threshold): AGV 实际位置偏离 PA* 路径过远
"""

import math
from typing import List, Tuple, Set, Optional, Dict


class ReplanTrigger:
    """
    智能重规划触发器

    组合两个独立条件进行触发决策，支持全局触发检查和增量重规划建议。
    """

    def __init__(
        self,
        blockage_threshold: float = 1.0,
        deviation_threshold: float = 2.0,
        cooldown_steps: int = 5,
    ):
        """
        Args:
            blockage_threshold: 路径阻断阈值
                - >= 1.0: 路径上只要出现 1 个永久障碍即触发
                - < 1.0: 按路径被阻断比例触发（如 0.5 表示阻断 50% 触发）
            deviation_threshold: 执行偏差阈值（格子数）
                - AGV 当前位置与 PA* 路径最近点的欧氏距离超过此值即触发
            cooldown_steps: 冷却期步数
                - 上次触发后至少经过 cooldown_steps 才能再次触发
        """
        self.blockage_threshold = blockage_threshold
        self.deviation_threshold = deviation_threshold
        self.cooldown_steps = cooldown_steps
        self.last_trigger_step = -9999

    def should_replan(
        self,
        agent_id: int,
        current_pos: Tuple[int, int],
        cbs_path: List[Tuple[int, int]],
        permanent_obstacles: Set[Tuple[int, int]],
        current_step: int,
    ) -> Tuple[bool, str]:
        """
        判断单个智能体是否触发重规划

        Args:
            agent_id: 智能体 ID（用于日志）
            current_pos: 当前位置 (x, y)
            cbs_path: PA* 规划的空间路径 [(x,y), ...]（不含时间维度）
            permanent_obstacles: 当前永久障碍物位置集合
            current_step: 当前环境步数

        Returns:
            (should_trigger, reason)
            - should_trigger: bool
            - reason: 触发原因字符串，未触发时为 "none"
        """
        # 冷却期检查
        if current_step - self.last_trigger_step < self.cooldown_steps:
            return False, "cooldown"

        # 空路径检查
        if not cbs_path:
            return False, "empty_path"

        # 条件 1: 路径阻断检测
        blocked_count = sum(1 for p in cbs_path if p in permanent_obstacles)

        if self.blockage_threshold >= 1.0:
            # 整数阈值模式：只要有 >= threshold 个障碍即触发
            if blocked_count >= self.blockage_threshold:
                self.last_trigger_step = current_step
                return True, f"blockage({blocked_count})"
        else:
            # 比例阈值模式
            ratio = blocked_count / len(cbs_path) if cbs_path else 0.0
            if ratio >= self.blockage_threshold:
                self.last_trigger_step = current_step
                return True, f"blockage_ratio({ratio:.2f})"

        # 条件 2: 执行偏差阈值
        # 计算当前位置到 PA* 路径最近点的欧氏距离
        min_dist = float('inf')
        for px, py in cbs_path:
            dist = math.sqrt((current_pos[0] - px) ** 2 + (current_pos[1] - py) ** 2)
            if dist < min_dist:
                min_dist = dist

        if min_dist >= self.deviation_threshold:
            self.last_trigger_step = current_step
            return True, f"deviation({min_dist:.2f})"

        return False, "none"

    def check_global_trigger(
        self,
        agent_positions: List[Tuple[int, int]],
        cbs_paths: List[List[Tuple[int, int]]],
        permanent_obstacles: Set[Tuple[int, int]],
        current_step: int,
    ) -> Tuple[bool, List[Tuple[int, str]]]:
        """
        全局触发检查：检查所有智能体，收集触发原因

        Args:
            agent_positions: 所有智能体当前位置
            cbs_paths: 所有智能体的 PA* 路径
            permanent_obstacles: 当前永久障碍物集合
            current_step: 当前环境步数

        Returns:
            (any_triggered, triggered_agents)
            - any_triggered: 是否有任一智能体触发
            - triggered_agents: 触发的智能体列表 [(agent_id, reason), ...]
        """
        triggered = []

        for i, (pos, path) in enumerate(zip(agent_positions, cbs_paths)):
            should, reason = self.should_replan(
                i, pos, path, permanent_obstacles, current_step
            )
            if should:
                triggered.append((i, reason))

        return len(triggered) > 0, triggered

    def reset(self) -> None:
        """重置触发器状态（如新 episode 开始时）"""
        self.last_trigger_step = -9999
