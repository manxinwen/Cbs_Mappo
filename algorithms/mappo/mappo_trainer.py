"""
MAPPO 训练器

实现 CTDE 框架下的 MAPPO 训练循环：
1. 收集轨迹（Rollout）
2. 计算 GAE 优势
3. PPO 策略更新（CLIP + 价值损失 + 熵奖励）
4. 评估与日志
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional

from algorithms.mappo.actor_critic import Actor, Critic, batch_obs_to_tensor, build_global_state
from algorithms.mappo.trajectory_buffer import TrajectoryBuffer
from configs.mappo_config import MAPPOConfig
from utils.metrics import success_rate, sum_of_costs, makespan
from utils.plotting import plot_training_curve


class MAPPOTrainer:
    """MAPPO 训练器"""

    def __init__(
        self,
        env,
        config: MAPPOConfig,
        obs_dim: int,
        action_dim: int,
        grid_size: Tuple[int, int],
    ):
        """
        Args:
            env: 环境实例（需实现 reset, step, num_agents 接口）
            config: MAPPO 配置
            obs_dim: 单个智能体的观测维度
            action_dim: 动作空间大小
            grid_size: (rows, cols) 地图尺寸
        """
        self.env = env
        self.config = config
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.grid_size = grid_size
        self.num_agents = env.num_agents

        # 设备
        self.device = torch.device(config.device)

        # 全局状态维度 = 所有智能体观测拼接
        self.global_state_dim = obs_dim * self.num_agents

        # 网络
        self.actor = Actor(obs_dim, action_dim, config.hidden_dim, config.num_layers).to(self.device)
        self.critic = Critic(self.global_state_dim, config.hidden_dim, config.num_layers).to(self.device)

        # 优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.lr_critic)

        # 轨迹缓冲区
        self.buffer = TrajectoryBuffer(
            num_agents=self.num_agents,
            obs_dim=obs_dim,
            global_state_dim=self.global_state_dim,
            capacity=config.buffer_capacity,
            device=self.device,
        )

        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self._last_info = None  # 上一个 rollout 的最终 info，用于诊断打印

    def collect_rollout(self, episode: int = 0) -> Dict[str, float]:
        """
        收集一批轨迹数据

        Returns:
            统计信息字典
        """
        obs_list = self.env.reset(seed=self.config.seed + episode)
        episode_reward = 0.0
        episode_length = 0

        for step in range(self.config.buffer_capacity):
            # 构建观测 Tensor
            obs_tensor = batch_obs_to_tensor(obs_list, self.grid_size, self.device)  # (N, obs_dim)

            # 构建全局状态
            global_state = build_global_state(obs_list, self.grid_size, self.device)  # (1, N*obs_dim)

            # Actor 选择动作
            actions = []
            log_probs = []
            with torch.no_grad():
                for i in range(self.num_agents):
                    action, log_prob = self.actor.get_action(obs_tensor[i], deterministic=False)
                    actions.append(action)
                    log_probs.append(log_prob.item())

            actions_np = np.array(actions, dtype=np.int64)
            log_probs_np = np.array(log_probs, dtype=np.float32)

            # Critic 估计价值
            with torch.no_grad():
                values = self.critic(global_state).squeeze(0)  # (N,)
                values_np = values.cpu().numpy()

            # 执行动作
            next_obs_list, rewards, done, info = self.env.step(actions_np.tolist())
            rewards_np = np.array(rewards, dtype=np.float32)
            dones_np = np.array([done] * self.num_agents, dtype=np.float32)

            # 存入缓冲区
            global_state_np = global_state.cpu().numpy().squeeze(0)  # (global_state_dim,)
            self.buffer.add(
                observations=obs_tensor.cpu().numpy(),
                global_state=global_state_np,
                actions=actions_np,
                rewards=rewards_np,
                values=values_np,
                log_probs=log_probs_np,
                dones=dones_np,
            )

            episode_reward += rewards_np.sum()
            episode_length += 1

            obs_list = next_obs_list

            if done:
                break

        # 计算下一状态价值（用于 GAE）
        next_values = np.zeros(self.num_agents, dtype=np.float32)
        if not done:
            with torch.no_grad():
                global_state = build_global_state(obs_list, self.grid_size, self.device)
                next_values_tensor = self.critic(global_state).squeeze(0)
                next_values = next_values_tensor.cpu().numpy()

        # 保存最终 info（供诊断打印使用）
        self._last_info = info

        return {
            "episode_reward": episode_reward,
            "episode_length": episode_length,
            "next_values": next_values,
            "agent_paths": [list(p) for p in self.env.agent_paths],
            "agent_targets": [list(t) for t in self.env.agent_targets],
        }

    def update(self, next_values: np.ndarray) -> Dict[str, float]:
        """
        使用收集的轨迹进行 PPO 策略更新

        Args:
            next_values: (num_agents,) 最后一步的下一状态价值

        Returns:
            损失统计字典
        """
        # 计算 GAE
        advantages, returns = self.buffer.compute_gae(
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            next_values=next_values,
        )
        self.buffer.set_advantages_and_returns(advantages, returns)

        # 获取 mini-batches
        batches = self.buffer.get_batches(self.config.batch_size)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        num_updates = 0

        # 多轮更新
        for _ in range(self.config.num_epochs):
            for batch in batches:
                obs = batch["obs"]
                actions = batch["actions"]
                old_log_probs = batch["old_log_probs"]
                adv = batch["advantages"]
                ret = batch["returns"]

                # === Actor 更新 ===
                new_log_probs, entropy = self.actor.evaluate_actions(obs, actions)

                # PPO-CLIP 目标
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_param, 1.0 + self.config.clip_param) * adv
                actor_loss = -torch.min(surr1, surr2).mean()

                # 熵奖励（鼓励探索）
                entropy_loss = -entropy.mean()
                actor_total_loss = actor_loss + self.config.entropy_coef * entropy_loss

                self.actor_optimizer.zero_grad()
                actor_total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()

                # === Critic 更新 ===
                global_state_batch = batch["global_state"]
                values_pred = self.critic(global_state_batch).squeeze(-1)
                critic_loss = nn.MSELoss()(values_pred, ret)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                num_updates += 1

        # 清空缓冲区
        self.buffer.clear()

        if num_updates > 0:
            return {
                "actor_loss": total_actor_loss / num_updates,
                "critic_loss": total_critic_loss / num_updates,
                "entropy": total_entropy / num_updates,
            }
        return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

    def evaluate(self, num_episodes: int = 10) -> Dict[str, float]:
        """
        评估当前策略（确定性策略）

        Args:
            num_episodes: 评估 episode 数

        Returns:
            评估统计字典
        """
        total_rewards = []
        total_lengths = []
        total_collisions = []
        total_success_rates = []
        total_episode_srs = []
        total_socs = []
        total_makespans = []

        for ep in range(num_episodes):
            obs_list = self.env.reset(seed=self.config.seed + 10000 + ep)
            episode_reward = 0.0
            episode_length = 0
            episode_collisions = 0
            done = False

            while not done and episode_length < self.config.episode_length:
                obs_tensor = batch_obs_to_tensor(obs_list, self.grid_size, self.device)

                actions = []
                with torch.no_grad():
                    for i in range(self.num_agents):
                        action, _ = self.actor.get_action(obs_tensor[i], deterministic=True)
                        actions.append(action)

                next_obs_list, rewards, done, info = self.env.step(actions)
                episode_reward += sum(rewards)
                episode_length += 1

                obs_list = next_obs_list

            episode_collisions = info.get("collision_count", 0)
            total_rewards.append(episode_reward)
            total_lengths.append(episode_length)
            total_collisions.append(episode_collisions)

            agent_paths = info.get("agent_paths", [])
            agent_done = info.get("agent_done", [False] * self.num_agents)
            total_success_rates.append(success_rate(agent_done))
            total_episode_srs.append(1.0 if all(agent_done) else 0.0)
            if all(agent_done):
                total_socs.append(sum_of_costs(agent_paths))
                total_makespans.append(makespan(agent_paths))
            else:
                total_makespans.append(episode_length)

        return {
            "eval_reward_mean": np.mean(total_rewards),
            "eval_reward_std": np.std(total_rewards),
            "eval_length_mean": np.mean(total_lengths),
            "eval_collision_mean": np.mean(total_collisions),
            "eval_success_rate": np.mean(total_success_rates),
            "eval_episode_success_rate": np.mean(total_episode_srs),
            "eval_soc": np.mean(total_socs) if total_socs else None,
            "eval_makespan": np.mean(total_makespans),
        }

    def _print_detailed_analysis(self, episode: int):
        """每 N 回合打印一次 agent-level 诊断信息，用于分析奖励函数和协调问题"""
        if self._last_info is None:
            print("\n  [诊断] 无可用 info（等待第一个 rollout 完成）")
            return

        info = self._last_info
        agent_done = info.get("agent_done", [])
        agent_collisions = info.get("agent_collisions", [0] * self.num_agents)
        agent_positions = info.get("agent_positions", [])
        agent_targets = info.get("agent_targets", [])
        arrival_steps = info.get("agent_arrival_steps", [-1] * (len(agent_done) or self.num_agents))
        reward_bd = info.get("reward_breakdown", {})

        from utils.grid_utils import manhattan_distance

        # 1. 到达状态
        arrival = [1 if d else 0 for d in agent_done]

        print(f"\n{'─' * 70}")
        print(f"  [诊断] Episode {episode} — AGV 级详细状态")
        print(f"{'─' * 70}")
        print(f"  Arrival:         {arrival}")
        print(f"  ArrivalSteps:    {arrival_steps}")
        print(f"  Collisions:      {agent_collisions}")

        # 3. 曼哈顿距离
        if agent_positions and agent_targets:
            dists = [
                manhattan_distance(agent_positions[i], agent_targets[i])
                for i in range(min(len(agent_positions), len(agent_targets)))
            ]
            print(f"  DistToGoal:      {dists}")

        # 4. 奖励组成
        if reward_bd:
            arrival_r = reward_bd.get("arrival", 0)
            distance_r = reward_bd.get("distance", 0)
            step_r = reward_bd.get("step", 0)
            timeout_r = reward_bd.get("timeout", 0)
            collision_r = reward_bd.get("collision", 0)
            total_r = arrival_r + distance_r + step_r + timeout_r + collision_r
            print(f"  RewardBreakdown: arrival={arrival_r:.1f} distance={distance_r:.1f} step={step_r:.1f} "
                  f"collision={collision_r:.1f} timeout={timeout_r:.1f} | total={total_r:.1f}")
        print(f"{'─' * 70}\n")

    def train(self) -> Dict[str, List[float]]:
        """
        完整训练流程

        Returns:
            训练历史记录
        """
        history = {
            "episode_rewards": [],
            "actor_losses": [],
            "critic_losses": [],
            "agent_paths": [],
            "agent_targets": [],
            "eval_rewards": [],
            "eval_stds": [],
            "eval_success_rates": [],
            "eval_episode_srs": [],
            "eval_socs": [],
            "eval_makespans": [],
            "eval_episodes": [],
        }

        for episode in range(self.config.num_episodes):
            start_time = time.time()

            # 收集轨迹
            rollout_stats = self.collect_rollout(episode=episode + 1)

            # 每 100 episode 打印一次 agent-level 诊断
            if (episode + 1) % 100 == 0:
                self._print_detailed_analysis(episode + 1)

            # 策略更新
            update_stats = self.update(rollout_stats["next_values"])

            # 记录
            history["episode_rewards"].append(rollout_stats["episode_reward"])
            history["actor_losses"].append(update_stats["actor_loss"])
            history["critic_losses"].append(update_stats["critic_loss"])
            history["agent_paths"].append(rollout_stats.get("agent_paths", []))
            history["agent_targets"].append(rollout_stats.get("agent_targets", []))

            # 评估
            if (episode + 1) % self.config.eval_interval == 0:
                eval_stats = self.evaluate(self.config.eval_episodes)
                history["eval_rewards"].append(eval_stats["eval_reward_mean"])
                history["eval_stds"].append(eval_stats["eval_reward_std"])
                history["eval_success_rates"].append(eval_stats["eval_success_rate"])
                history["eval_episode_srs"].append(eval_stats["eval_episode_success_rate"])
                history["eval_socs"].append(eval_stats["eval_soc"])
                history["eval_makespans"].append(eval_stats["eval_makespan"])
                history["eval_episodes"].append(episode + 1)
                pct = (episode + 1) / self.config.num_episodes * 100
                soc_str = f"SoC: {eval_stats['eval_soc']:.1f}" if eval_stats['eval_soc'] is not None else "SoC: N/A"
                print(
                    f"Episode {episode + 1}/{self.config.num_episodes} ({pct:.0f}%) | "
                    f"Reward: {rollout_stats['episode_reward']:.2f} | "
                    f"Eval: {eval_stats['eval_reward_mean']:.2f} +/- {eval_stats['eval_reward_std']:.2f} | "
                    f"SR: {eval_stats['eval_success_rate']:.1%} | "
                    f"ESR: {eval_stats['eval_episode_success_rate']:.1%} | "
                    f"{soc_str} | "
                    f"Ms: {eval_stats['eval_makespan']:.1f} | "
                    f"Loss: {update_stats['actor_loss']:.4f}/{update_stats['critic_loss']:.4f} | "
                    f"Time: {time.time() - start_time:.2f}s"
                )

        self._plot_training_curve(history)
        return history

    def _plot_training_curve(self, history):
        plot_training_curve(history, "results/training_curve.png")

    def save(self, path: str) -> None:
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }, path)
        print(f"模型已保存到 {path}")

    def load(self, path: str) -> None:
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        print(f"模型已从 {path} 加载")
