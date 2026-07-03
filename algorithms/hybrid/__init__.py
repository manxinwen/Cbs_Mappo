"""
CBS-MAPPO 深度融合模块

本模块实现 MAPPO + PA* 深度融合方法：
- PathEncoder: PA* 路径编码器
- HybridMAPPOTrainer: 融合 PA* 全局引导与 MAPPO 局部执行的增强训练器
"""

from algorithms.hybrid.path_encoder import PathEncoder, encode_cbs_path, merge_obs_with_path
from algorithms.hybrid.cbs_hybrid_trainer import HybridMAPPOTrainer

__all__ = [
    "PathEncoder",
    "encode_cbs_path",
    "merge_obs_with_path",
    "HybridMAPPOTrainer",
]
