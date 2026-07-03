"""
PA* 路径编码器

将 PA* / CBS 规划的时空路径编码为固定长度的向量，
作为 MAPPO 观测空间的扩展。
"""

import math
import numpy as np
from typing import List, Tuple, Dict, Any


def encode_cbs_path(
    cbs_path: List[Tuple[int, int, int]],
    current_pos: Tuple[int, int],
    max_len: int = 8,
) -> Tuple[np.ndarray, float, int]:
    """
    将 PA* 时空路径编码为固定长度的向量序列

    Args:
        cbs_path: PA* 规划的时空路径 [(x, y, t), ...]
        current_pos: (x, y) 当前位置
        max_len: 嵌入序列长度（截断或填充）

    Returns:
        embedding: (max_len, 2) 路径点相对当前位置的偏移
        deviation: float 当前位置到 PA* 路径最近点的欧氏距离
        remaining_len: int PA* 路径剩余长度（从当前位置之后）
    """
    if not cbs_path:
        return np.zeros((max_len, 2), dtype=np.float32), 0.0, 0

    # 找到当前位置在路径中的索引（或最接近的点）
    best_idx = 0
    best_dist = float('inf')
    for idx, (x, y, t) in enumerate(cbs_path):
        dist = (x - current_pos[0]) ** 2 + (y - current_pos[1]) ** 2
        if dist < best_dist:
            best_dist = dist
            best_idx = idx

    # 取后续 max_len 个路径点（空间坐标，忽略时间）
    future_points = []
    for i in range(best_idx + 1, min(best_idx + 1 + max_len, len(cbs_path))):
        x, y, t = cbs_path[i]
        future_points.append([x - current_pos[0], y - current_pos[1]])

    remaining_len = len(cbs_path) - best_idx - 1

    # 填充到固定长度
    embedding = np.zeros((max_len, 2), dtype=np.float32)
    if future_points:
        embedding[:len(future_points)] = np.array(future_points, dtype=np.float32)

    # 计算偏差：当前位置到最近路径点的距离
    deviation = math.sqrt(best_dist)

    return embedding, deviation, remaining_len


def merge_obs_with_path(
    obs: Dict[str, Any],
    cbs_path: List[Tuple[int, int, int]],
    max_len: int = 8,
) -> np.ndarray:
    """
    将原始观测与 PA* 路径嵌入合并为一个向量

    Args:
        obs: 环境返回的观测字典
        cbs_path: PA* 路径
        max_len: 路径嵌入长度

    Returns:
        合并后的观测向量
    """
    from algorithms.mappo.actor_critic import obs_to_vector

    # 获取地图尺寸（从观测中推断或通过环境配置）
    # 这里使用 position 的最大可能值来推断
    pos = obs.get("position", (0, 0))
    target = obs.get("target", (15, 15))
    # 简单推断：取 position 和 target 的最大坐标 + 一些余量
    grid_size = (max(pos[0], target[0]) + 4, max(pos[1], target[1]) + 4)

    # 原始观测向量
    base_vec = obs_to_vector(obs, grid_size)

    # PA* 路径嵌入
    path_emb, deviation, remaining_len = encode_cbs_path(
        cbs_path, pos, max_len
    )

    # 展平路径嵌入并拼接
    path_vec = path_emb.flatten()  # (max_len * 2,)
    extra = np.array([deviation, float(remaining_len)], dtype=np.float32)

    merged = np.concatenate([base_vec, path_vec, extra])
    return merged


class PathEncoder:
    """路径编码器（包装类，便于配置管理）"""

    def __init__(self, max_len: int = 8):
        self.max_len = max_len

    def encode(self, cbs_path, current_pos):
        return encode_cbs_path(cbs_path, current_pos, self.max_len)

    def get_extra_dim(self) -> int:
        """返回路径嵌入带来的额外维度数"""
        return self.max_len * 2 + 2  # path embedding + deviation + remaining_len
