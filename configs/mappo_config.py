"""
MAPPO 算法配置
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class MAPPOConfig:
    """MAPPO 超参数配置"""

    # ========== 网络结构 ==========
    hidden_dim: int = 64              # 隐藏层维度
    num_layers: int = 2               # MLP 层数

    # ========== PPO 训练参数 ==========
    lr_actor: float = 5e-4            # Actor 学习率
    lr_critic: float = 5e-4           # Critic 学习率
    gamma: float = 0.99               # 折扣因子
    gae_lambda: float = 0.95          # GAE lambda
    clip_param: float = 0.2           # PPO clip 参数
    entropy_coef: float = 0.01        # 熵奖励系数
    value_loss_coef: float = 0.5      # 价值损失系数
    max_grad_norm: float = 0.5        # 梯度裁剪

    # ========== 训练流程 ==========
    num_episodes: int = 1000          # 总训练 episode 数
    episode_length: int = 128         # 每 episode 最大步数
    num_epochs: int = 10              # 每批数据训练轮数
    batch_size: int = 32              # mini-batch 大小
    buffer_capacity: int = 2048       # 轨迹缓冲区容量（步数）

    # ========== 评估 ==========
    eval_interval: int = 50           # 评估间隔（episode 数）
    eval_episodes: int = 10           # 每次评估的 episode 数

    # ========== 设备 ==========
    device: str = "cpu"               # cpu / cuda
    seed: Optional[int] = 42          # 随机种子

    # ========== Learned Trigger 配置 ==========
    use_learned_trigger: bool = False         # True=LearnedTrigger, False=手写ReplanTrigger
    trigger_penalty_lambda: float = 0.5       # 重规划成本系数（越大越保守）
    trigger_lr: float = 1e-3                  # trigger 网络学习率
