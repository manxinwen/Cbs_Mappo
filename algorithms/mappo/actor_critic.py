"""
Actor-Critic 网络实现

包含：
- 观测编码器 (obs_to_vector): 将环境观测字典转为神经网络输入向量
- Actor: 策略网络，输出动作概率分布
- Critic: 价值网络，输出状态价值估计

网络结构：简单的 MLP，后续可扩展为 RNN 或 Self-Attention。
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Any


def obs_to_vector(
    obs: Dict[str, Any],
    grid_size: Tuple[int, int],
) -> np.ndarray:
    """
    将环境观测字典编码为向量

    Args:
        obs: 环境返回的观测字典
        grid_size: (rows, cols) 地图尺寸，用于归一化

    Returns:
        一维 numpy 向量
    """
    features = []

    # 1. 局部网格观测 (local_grid) -> 展平并归一化到 [-1, 1]
    if "local_grid" in obs:
        local_grid = np.array(obs["local_grid"], dtype=np.float32).flatten()
        local_grid = local_grid * 2.0 - 1.0  # [0,1] -> [-1,1]
        features.append(local_grid)

    # 2. 当前位置 -> 归一化
    if "position" in obs:
        pos = np.array(obs["position"], dtype=np.float32)
        pos[0] /= grid_size[0]
        pos[1] /= grid_size[1]
        features.append(pos)

    # 3. 目标位置 -> 归一化
    if "target" in obs:
        target = np.array(obs["target"], dtype=np.float32)
        target[0] /= grid_size[0]
        target[1] /= grid_size[1]
        features.append(target)

    # 4. 目标距离 -> 归一化（除以地图对角线）
    if "target_distance" in obs:
        max_dist = grid_size[0] + grid_size[1]
        dist = np.array([obs["target_distance"] / max_dist], dtype=np.float32)
        features.append(dist)

    # 5. 目标方向 -> 归一化
    if "target_direction" in obs:
        direction = np.array(obs["target_direction"], dtype=np.float32)
        # 简单归一化：除以地图尺寸
        direction[0] /= grid_size[0]
        direction[1] /= grid_size[1]
        features.append(direction)

    # 6. 是否完成
    if "done" in obs:
        features.append(np.array([1.0 if obs["done"] else 0.0], dtype=np.float32))

    # 7. 任务阶段
    if "phase" in obs:
        features.append(np.array([float(obs["phase"])], dtype=np.float32))

    return np.concatenate(features)


def batch_obs_to_tensor(
    observations: List[Dict[str, Any]],
    grid_size: Tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """
    批量将观测字典转为 PyTorch Tensor

    Args:
        observations: N 个智能体的观测列表
        grid_size: 地图尺寸
        device: torch 设备

    Returns:
        (N, obs_dim) 的 Tensor
    """
    vectors = [obs_to_vector(obs, grid_size) for obs in observations]
    return torch.FloatTensor(np.stack(vectors)).to(device)


class MLP(nn.Module):
    """简单的多层感知机"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())

        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Actor(nn.Module):
    """
    Actor（策略网络）

    输入：单个智能体的观测向量
    输出：动作概率分布（Categorical 分布的 logits）
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.mlp = MLP(obs_dim, hidden_dim, action_dim, num_layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (batch_size, obs_dim) 或 (obs_dim,)
        Returns:
            logits: (batch_size, action_dim) 动作 logits
        """
        logits = self.mlp(obs)
        return logits

    def get_action(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[np.ndarray, torch.Tensor]:
        """
        根据观测选择动作

        Args:
            obs: (obs_dim,) 单个观测
            deterministic: 是否确定性选择（True=argmax，False=采样）

        Returns:
            action: numpy int64
            log_prob: 动作的对数概率
        """
        with torch.no_grad():
            logits = self.forward(obs.unsqueeze(0))  # (1, action_dim)
            dist = torch.distributions.Categorical(logits=logits)

            if deterministic:
                action = dist.probs.argmax(dim=-1)
            else:
                action = dist.sample()

            log_prob = dist.log_prob(action)
            return action.cpu().numpy()[0], log_prob.squeeze(0)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        评估给定观测和动作的对数概率与熵（用于 PPO 更新）

        Args:
            obs: (batch_size, obs_dim)
            actions: (batch_size,)

        Returns:
            log_probs: (batch_size,)
            entropy: (batch_size,)
        """
        logits = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy


class Critic(nn.Module):
    """
    Critic（价值网络）

    输入：全局状态（所有智能体观测拼接）
    输出：状态价值估计 V(s)

    注：这是 CTDE 中的 Centralized Critic，训练时可见全局信息，
        但执行时每个 Agent 独立决策。
    """

    def __init__(self, global_state_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.mlp = MLP(global_state_dim, hidden_dim, 1, num_layers)

    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            global_state: (batch_size, global_state_dim)
        Returns:
            value: (batch_size, 1)
        """
        return self.mlp(global_state)


def build_global_state(
    observations: List[Dict[str, Any]],
    grid_size: Tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """
    构建全局状态向量（所有智能体观测的拼接）

    Args:
        observations: N 个智能体的观测列表
        grid_size: 地图尺寸
        device: torch 设备

    Returns:
        (1, N * obs_dim) 的全局状态 Tensor
    """
    obs_tensor = batch_obs_to_tensor(observations, grid_size, device)  # (N, obs_dim)
    global_state = obs_tensor.flatten().unsqueeze(0)  # (1, N * obs_dim)
    return global_state
