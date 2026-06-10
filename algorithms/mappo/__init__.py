"""
MAPPO (Multi-Agent Proximal Policy Optimization) 算法实现

基于 Yu et al. (2022) "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"
采用 CTDE (Centralized Training with Decentralized Execution) 框架。
"""

from algorithms.mappo.actor_critic import Actor, Critic, obs_to_vector
from algorithms.mappo.trajectory_buffer import TrajectoryBuffer
from algorithms.mappo.mappo_trainer import MAPPOTrainer

__all__ = [
    "Actor",
    "Critic",
    "obs_to_vector",
    "TrajectoryBuffer",
    "MAPPOTrainer",
]
