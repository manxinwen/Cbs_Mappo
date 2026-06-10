"""
时空预留表 (Space-Time Reservation Table)
用于多智能体路径规划中的冲突检测与避让

核心概念：
- 节点预留 (Node Reservation): 记录某智能体在某时刻占据某位置
- 边预留 (Edge Reservation): 记录某智能体在某时刻从位置 A 移动到位置 B
  用于检测"交换冲突"(swap conflict): 两个智能体同时交换位置
"""

from typing import List, Tuple, Set, Dict, Optional
from collections import defaultdict


class ReservationTable:
    """
    时空预留表

    维护所有已规划智能体的时空占用信息，供后续智能体规划时避让。
    """

    def __init__(self):
        # 节点预留: {(x, y, t): agent_id}
        self.node_table: Dict[Tuple[int, int, int], int] = {}

        # 边预留: {((x1, y1), (x2, y2), t): agent_id}
        # 表示 agent_id 在时刻 t 从 (x1,y1) 移动到 (x2,y2)
        self.edge_table: Dict[Tuple[Tuple[int, int], Tuple[int, int], int], int] = {}

        # 每个智能体的路径缓存: {agent_id: [(x,y,t), ...]}
        self.agent_paths: Dict[int, List[Tuple[int, int, int]]] = {}

    def clear(self) -> None:
        """清空所有预留信息"""
        self.node_table.clear()
        self.edge_table.clear()
        self.agent_paths.clear()

    def reserve_path(self, agent_id: int, path: List[Tuple[int, int, int]]) -> None:
        """
        为某个智能体预留整条路径

        Args:
            agent_id: 智能体 ID
            path: 时空路径列表 [(x, y, t), ...]
        """
        self.agent_paths[agent_id] = path

        for i, (x, y, t) in enumerate(path):
            # 节点预留
            self.node_table[(x, y, t)] = agent_id

            # 边预留（用于检测 swap conflict）
            if i > 0:
                prev_x, prev_y, prev_t = path[i - 1]
                if prev_t == t - 1:  # 确保时间连续
                    self.edge_table[((prev_x, prev_y), (x, y), t)] = agent_id

    def is_node_available(
        self,
        pos: Tuple[int, int],
        t: int,
        agent_id: Optional[int] = None
    ) -> bool:
        """
        检查某时空节点是否可用

        Args:
            pos: (x, y) 位置
            t: 时间步
            agent_id: 当前规划的智能体 ID（可选，用于排除自身预留）

        Returns:
            True 如果该时空节点未被其他智能体占用
        """
        key = (pos[0], pos[1], t)
        if key not in self.node_table:
            return True
        # 如果是自身预留（重规划时），视为可用
        if agent_id is not None and self.node_table[key] == agent_id:
            return True
        return False

    def is_edge_available(
        self,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        t: int,
        agent_id: Optional[int] = None
    ) -> bool:
        """
        检查某时空边是否可用（无交换冲突）

        交换冲突：agent A 从 p1→p2，同时 agent B 从 p2→p1

        Args:
            from_pos: 起始位置 (x1, y1)
            to_pos: 目标位置 (x2, y2)
            t: 到达 to_pos 的时间步
            agent_id: 当前规划的智能体 ID

        Returns:
            True 如果该时空边无冲突
        """
        # 检查反向边是否被占用
        reverse_key = (to_pos, from_pos, t)
        if reverse_key not in self.edge_table:
            return True
        if agent_id is not None and self.edge_table[reverse_key] == agent_id:
            return True
        return False

    def __len__(self) -> int:
        """返回已预留的智能体数量"""
        return len(self.agent_paths)

    def __repr__(self) -> str:
        return f"ReservationTable(agents={len(self.agent_paths)}, " \
               f"nodes={len(self.node_table)}, edges={len(self.edge_table)})"
