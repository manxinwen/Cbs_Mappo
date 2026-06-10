import random
import math
import torch
import torch.nn as nn
from typing import List, Tuple


class TriggerMLP(nn.Module):
    """5→16→16→1 小型网络, 输出 P(replan)"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class LearnedReplanTrigger:
    """可学习的重规划触发器, 使用 REINFORCE 训练"""

    def __init__(
        self,
        max_steps: int = 128,
        penalty_lambda: float = 0.5,
        lr: float = 1e-3,
    ):
        self.net = TriggerMLP()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.max_steps = max_steps
        self.penalty_lambda = penalty_lambda
        self.baseline = 0.0
        self.steps_since_replan = 0
        self.episode_log: List[Tuple[torch.Tensor, int, float]] = []
        self.replan_count = 0
        self._eval_mode = False

    def set_eval_mode(self, mode: bool = True) -> None:
        self._eval_mode = mode

    def should_replan(
        self,
        blockage_ratio: float,
        max_deviation: float,
        episode_step: int,
        obstacle_density: float,
    ) -> bool:
        prog = episode_step / self.max_steps
        since = self.steps_since_replan / self.max_steps
        features = torch.FloatTensor([
            blockage_ratio, max_deviation, prog, obstacle_density, since,
        ])
        with torch.no_grad():
            p = self.net(features).item()
        if self._eval_mode:
            action = bool(p > 0.5)
        else:
            action = random.random() < p
        self.episode_log.append((features, int(action), p))
        if action:
            self.steps_since_replan = 0
            self.replan_count += 1
        else:
            self.steps_since_replan += 1
        return action

    def end_episode(self, success_rate: float) -> float:
        G = success_rate - self.penalty_lambda * self.replan_count / self.max_steps
        advantage = G - self.baseline
        self.baseline = 0.9 * self.baseline + 0.1 * G

        self.optimizer.zero_grad()
        total_loss = torch.tensor(0.0)
        for features, action, prob in self.episode_log:
            p = torch.clamp(prob, 1e-8, 1 - 1e-8)
            log_prob = action * math.log(p) + (1 - action) * math.log(1 - p)
            total_loss += -torch.tensor(log_prob) * advantage
        total_loss.backward()
        self.optimizer.step()

        loss_val = total_loss.item()
        self.episode_log = []
        self.replan_count = 0
        self.steps_since_replan = 0
        return loss_val

    def save(self, path: str) -> None:
        torch.save(
            {
                "net_state_dict": self.net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "baseline": self.baseline,
                "penalty_lambda": self.penalty_lambda,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.net.load_state_dict(ckpt["net_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.baseline = ckpt.get("baseline", 0.0)
        self.penalty_lambda = ckpt.get("penalty_lambda", self.penalty_lambda)

    def reset(self) -> None:
        self.episode_log = []
        self.replan_count = 0
        self.steps_since_replan = 0
