"""
轨迹缓冲区 (Trajectory Buffer)

PPO 是在线策略算法，需要存储完整的 episode 或固定步数的轨迹，
然后计算 GAE 优势并用于多轮策略更新。

存储内容（每个时间步，每个智能体）：
- observations: 观测
- actions: 动作
- rewards: 奖励
- values: Critic 估计的价值
- log_probs: 动作的对数概率
- dones: 是否终止
"""

import numpy as np
import torch
from typing import Dict, List, Tuple


class TrajectoryBuffer:
    """
    MAPPO 轨迹缓冲区

    为每个智能体独立存储轨迹，支持 GAE 计算和 mini-batch 采样。
    """

    def __init__(
        self,
        num_agents: int,
        obs_dim: int,
        global_state_dim: int,
        capacity: int,
        device: torch.device,
    ):
        """
        Args:
            num_agents: 智能体数量
            obs_dim: 单个智能体的观测维度
            capacity: 缓冲区容量（最大步数）
            device: torch 设备
        """
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.global_state_dim = global_state_dim
        self.capacity = capacity
        self.device = device

        # 为每个智能体分配存储
        self.observations = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.global_states = np.zeros((capacity, global_state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents), dtype=np.int64)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.values = np.zeros((capacity, num_agents), dtype=np.float32)
        self.log_probs = np.zeros((capacity, num_agents), dtype=np.float32)
        self.dones = np.zeros((capacity, num_agents), dtype=np.float32)

        self.step = 0
        self.full = False

    def add(
        self,
        observations: np.ndarray,
        global_state: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        values: np.ndarray,
        log_probs: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        """
        添加一步数据

        Args:
            observations: (num_agents, obs_dim)
            global_state: (global_state_dim,)
            actions: (num_agents,)
            rewards: (num_agents,)
            values: (num_agents,)
            log_probs: (num_agents,)
            dones: (num_agents,)
        """
        idx = self.step % self.capacity
        self.observations[idx] = observations
        self.global_states[idx] = global_state
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.values[idx] = values
        self.log_probs[idx] = log_probs
        self.dones[idx] = dones

        self.step += 1
        if self.step >= self.capacity:
            self.full = True

    def compute_gae(
        self,
        gamma: float,
        gae_lambda: float,
        next_values: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算 GAE (Generalized Advantage Estimation)

        Args:
            gamma: 折扣因子
            gae_lambda: GAE lambda
            next_values: (num_agents,) 最后一步的下一状态价值估计

        Returns:
            advantages: (buffer_size, num_agents) 优势估计
            returns: (buffer_size, num_agents) 回报（价值目标）
        """
        buffer_size = self.capacity if self.full else self.step
        advantages = np.zeros((buffer_size, self.num_agents), dtype=np.float32)
        returns = np.zeros((buffer_size, self.num_agents), dtype=np.float32)

        # CTDE 框架中 Critic 输出全局价值，next_values 可能只有 1 个值
        # 如果长度为 1，广播到所有 agent
        if len(next_values) == 1 and self.num_agents > 1:
            next_values = np.repeat(next_values, self.num_agents)

        for agent_id in range(self.num_agents):
            gae = 0.0
            # 从后向前计算
            for t in reversed(range(buffer_size)):
                if t == buffer_size - 1:
                    next_value = next_values[agent_id]
                    next_done = 0.0  # 假设最后一步后未终止（或外部传入）
                else:
                    next_value = self.values[t + 1, agent_id]
                    next_done = self.dones[t + 1, agent_id]

                # TD error: delta = r + gamma * V(s') * (1 - done) - V(s)
                delta = (
                    self.rewards[t, agent_id]
                    + gamma * next_value * (1.0 - next_done)
                    - self.values[t, agent_id]
                )

                # GAE: A_t = delta_t + gamma * lambda * (1 - done) * A_{t+1}
                gae = delta + gamma * gae_lambda * (1.0 - next_done) * gae
                advantages[t, agent_id] = gae
                returns[t, agent_id] = gae + self.values[t, agent_id]

        return advantages, returns

    def get_batches(self, batch_size: int) -> List[Dict[str, torch.Tensor]]:
        """
        生成 mini-batch 用于 PPO 更新

        Args:
            batch_size: 每个 batch 的大小

        Returns:
            batch 列表，每个 batch 包含 obs, actions, old_log_probs, advantages, returns
        """
        buffer_size = self.capacity if self.full else self.step

        # 展平为 (buffer_size * num_agents, ...)
        obs_flat = self.observations[:buffer_size].reshape(-1, self.obs_dim)
        global_state_flat = np.repeat(
            self.global_states[:buffer_size],
            self.num_agents,
            axis=0
        )  # (buffer_size * num_agents, global_state_dim)
        actions_flat = self.actions[:buffer_size].reshape(-1)
        old_log_probs_flat = self.log_probs[:buffer_size].reshape(-1)

        # 需要外部传入 advantages 和 returns
        if not hasattr(self, '_advantages') or not hasattr(self, '_returns'):
            raise RuntimeError("请先调用 compute_gae 计算优势和回报")

        adv_flat = self._advantages[:buffer_size].reshape(-1)
        ret_flat = self._returns[:buffer_size].reshape(-1)

        # 归一化优势（提升训练稳定性）
        adv_mean = adv_flat.mean()
        adv_std = adv_flat.std() + 1e-8
        adv_flat = (adv_flat - adv_mean) / adv_std

        # 随机打乱
        indices = np.arange(buffer_size * self.num_agents)
        np.random.shuffle(indices)

        batches = []
        for start in range(0, len(indices), batch_size):
            end = min(start + batch_size, len(indices))
            batch_idx = indices[start:end]

            batch = {
                "obs": torch.FloatTensor(obs_flat[batch_idx]).to(self.device),
                "global_state": torch.FloatTensor(global_state_flat[batch_idx]).to(self.device),
                "actions": torch.LongTensor(actions_flat[batch_idx]).to(self.device),
                "old_log_probs": torch.FloatTensor(old_log_probs_flat[batch_idx]).to(self.device),
                "advantages": torch.FloatTensor(adv_flat[batch_idx]).to(self.device),
                "returns": torch.FloatTensor(ret_flat[batch_idx]).to(self.device),
            }
            batches.append(batch)

        return batches

    def set_advantages_and_returns(self, advantages: np.ndarray, returns: np.ndarray) -> None:
        """设置计算好的优势和回报"""
        self._advantages = advantages
        self._returns = returns

    def clear(self) -> None:
        """清空缓冲区"""
        self.step = 0
        self.full = False
        if hasattr(self, '_advantages'):
            del self._advantages
        if hasattr(self, '_returns'):
            del self._returns

    def __len__(self) -> int:
        return self.capacity if self.full else self.step
