"""
CBS-MAPPO 深度融合训练器

核心功能：
1. 每 episode 开始时用 PA* 生成全局无冲突路径
2. 将 PA* 路径编码嵌入 MAPPO 观测空间
3. 在训练过程中检测永久障碍物，智能触发重规划
4. 增强奖励函数：PA* 路径跟随奖励 + 偏离惩罚

这是本研究的核心方法实现（Week 5）。
"""

import math
import time
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional

from algorithms.mappo.actor_critic import Actor, Critic, batch_obs_to_tensor, build_global_state, obs_to_vector
from algorithms.mappo.trajectory_buffer import TrajectoryBuffer
from algorithms.hybrid.path_encoder import PathEncoder, merge_obs_with_path
from planners import PrioritizedAStarPlanner, ReplanTrigger
from planners.learned_trigger import LearnedReplanTrigger
from configs.mappo_config import MAPPOConfig
from utils.metrics import success_rate, sum_of_costs, makespan
from utils.plotting import plot_training_curve


class HybridMAPPOTrainer:
    """CBS-MAPPO 深度融合训练器"""

    def __init__(
        self,
        env,
        config: MAPPOConfig,
        base_obs_dim: int,
        action_dim: int,
        grid_size: Tuple[int, int],
        planner: PrioritizedAStarPlanner,
        trigger: ReplanTrigger,
        path_encoder: PathEncoder,
        reward_cbs_follow: float = 0.3,
        penalty_deviation: float = 0.1,
        no_path_encoding: bool = False,
        no_replan: bool = False,
        always_replan: bool = False,
    ):
        """
        Args:
            env: 环境实例
            config: MAPPO 配置
            base_obs_dim: 原始观测维度（不含 CBS 嵌入）
            action_dim: 动作空间大小
            grid_size: 地图尺寸
            planner: PA* 全局规划器
            trigger: 重规划触发器
            path_encoder: 路径编码器
            reward_cbs_follow: 沿 CBS 路径移动的奖励
            penalty_deviation: 偏离 CBS 路径的惩罚系数
        """
        self.env = env
        self.config = config
        self.base_obs_dim = base_obs_dim
        self.action_dim = action_dim
        self.grid_size = grid_size
        self.num_agents = env.num_agents

        self.planner = planner
        self.trigger = trigger
        self.path_encoder = path_encoder
        self.reward_cbs_follow = reward_cbs_follow
        self.penalty_deviation = penalty_deviation
        self.no_path_encoding = no_path_encoding
        self.no_replan = no_replan
        self.always_replan = always_replan

        # 增强后的观测维度
        self.enhanced_obs_dim = base_obs_dim + path_encoder.get_extra_dim()
        self.global_state_dim = self.enhanced_obs_dim * self.num_agents

        # 设备
        self.device = torch.device(config.device)

        # 网络（使用增强观测维度）
        self.actor = Actor(
            self.enhanced_obs_dim, action_dim, config.hidden_dim, config.num_layers
        ).to(self.device)
        self.critic = Critic(
            self.global_state_dim, config.hidden_dim, config.num_layers
        ).to(self.device)

        # 优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.lr_critic)

        # 轨迹缓冲区（增强观测）
        self.buffer = TrajectoryBuffer(
            num_agents=self.num_agents,
            obs_dim=self.enhanced_obs_dim,
            global_state_dim=self.global_state_dim,
            capacity=config.buffer_capacity,
            device=self.device,
        )

        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self.replan_count = 0

    def collect_rollout(self, episode: int = 0) -> Dict[str, float]:
        """
        收集一批轨迹数据（含 CBS 引导和增强奖励）
        """
        obs_list = self.env.reset(seed=self.config.seed + episode)
        episode_reward = 0.0
        episode_length = 0
        episode_replan = 0
        episode_replan_time = 0.0

        # === 生成初始 CBS 全局路径 ===
        starts = self.env.agent_positions
        goals = self.env.agent_targets
        cbs_paths = self.planner.plan(starts, goals)

        if cbs_paths is None:
            # PA* 规划失败（极少发生），使用空路径
            cbs_paths = [[] for _ in range(self.num_agents)]

        # 提取空间路径（不含时间维度），用于触发器检查
        spatial_paths = [
            [(x, y) for x, y, t in p] if p else []
            for p in cbs_paths
        ]

        for step in range(self.config.buffer_capacity):
            # === 构建增强观测 ===
            enhanced_obs_list = []
            extra_dim = self.path_encoder.get_extra_dim()
            for i, obs in enumerate(obs_list):
                if self.no_path_encoding:
                    vec = obs_to_vector(obs, self.grid_size)
                    enhanced_vec = np.concatenate([vec, np.zeros(extra_dim)])
                else:
                    enhanced_vec = merge_obs_with_path(
                        obs, cbs_paths[i], self.path_encoder.max_len
                    )
                enhanced_obs_list.append(enhanced_vec)

            enhanced_obs_tensor = torch.FloatTensor(
                np.stack(enhanced_obs_list)
            ).to(self.device)

            # 全局状态（所有增强观测拼接）
            global_state = enhanced_obs_tensor.flatten().unsqueeze(0)

            # === Actor 选择动作 ===
            actions = []
            log_probs = []
            with torch.no_grad():
                for i in range(self.num_agents):
                    action, log_prob = self.actor.get_action(
                        enhanced_obs_tensor[i], deterministic=False
                    )
                    actions.append(action)
                    log_probs.append(log_prob.item())

            actions_np = np.array(actions, dtype=np.int64)
            log_probs_np = np.array(log_probs, dtype=np.float32)

            # === Critic 估计价值 ===
            with torch.no_grad():
                values = self.critic(global_state).squeeze(0)
                values_np = values.cpu().numpy()

            # === 执行动作 ===
            next_obs_list, base_rewards, done, info = self.env.step(actions_np.tolist())
            rewards_np = np.array(base_rewards, dtype=np.float32)
            dones_np = np.array([done] * self.num_agents, dtype=np.float32)

            # === 计算 CBS 增强奖励 ===
            current_positions = self.env.agent_positions
            for i in range(self.num_agents):
                if spatial_paths[i]:
                    current_pos = current_positions[i]
                    # 检查是否沿 CBS 路径移动
                    if current_pos in spatial_paths[i]:
                        rewards_np[i] += self.reward_cbs_follow
                    else:
                        # 偏离惩罚
                        min_dist = min(
                            math.dist(current_pos, p) for p in spatial_paths[i]
                        )
                        rewards_np[i] -= self.penalty_deviation * min_dist

            episode_reward += rewards_np.sum()
            episode_length += 1

            # === 存入缓冲区 ===
            global_state_np = global_state.cpu().numpy().squeeze(0)
            self.buffer.add(
                observations=enhanced_obs_tensor.cpu().numpy(),
                global_state=global_state_np,
                actions=actions_np,
                rewards=rewards_np,
                values=values_np,
                log_probs=log_probs_np,
                dones=dones_np,
            )

            # === 检测永久障碍物并检查重规划 ===
            if self.env.perm_obs_manager and not self.no_replan:
                perm_obs = self.env.perm_obs_manager.obstacles

                if self.always_replan:
                    should_replan = True
                elif isinstance(self.trigger, LearnedReplanTrigger):
                    blockage_ratio, max_dev = self._compute_trigger_features(
                        current_positions, spatial_paths, perm_obs)
                    obs_density = len(perm_obs) / (self.grid_size[0] * self.grid_size[1])
                    should_replan = self.trigger.should_replan(
                        blockage_ratio, max_dev, self.env.episode_step, obs_density)
                else:
                    should_trigger, triggered = self.trigger.check_global_trigger(
                        current_positions, spatial_paths, perm_obs, self.env.episode_step)
                    should_replan = should_trigger

                if should_replan:
                    episode_replan += 1
                    if isinstance(self.trigger, LearnedReplanTrigger):
                        # learned trigger：选偏离最大的 agent 作为受影响者
                        _, devs = self._compute_trigger_features(
                            current_positions, spatial_paths, perm_obs, with_per_agent=True)
                        affected_agent = max(range(self.num_agents),
                                              key=lambda i: devs[i] if i < len(devs) else 0)
                    else:
                        affected_agent = triggered[0][0]
                    current_paths = {
                        i: p for i, p in enumerate(cbs_paths)
                    }
                    # 更新地图（包含最新永久障碍物）
                    self.planner.set_grid(self.env.current_grid)

                    replan_start = time.time()
                    new_paths = self.planner.replan_incremental(
                        affected_agent,
                        current_positions,
                        self.env.agent_targets,
                        current_paths,
                    )
                    if new_paths:
                        cbs_paths = [
                            new_paths.get(i, cbs_paths[i])
                            for i in range(self.num_agents)
                        ]
                        spatial_paths = [
                            [(x, y) for x, y, t in p] if p else []
                            for p in cbs_paths
                        ]
                    episode_replan_time += (time.time() - replan_start) * 1000

            obs_list = next_obs_list
            if done:
                break

        # episode 结束后，更新 learned trigger
        if isinstance(self.trigger, LearnedReplanTrigger):
            sr = sum(self.env.agent_done) / self.num_agents
            trigger_loss = self.trigger.end_episode(sr)
        else:
            trigger_loss = 0.0

        # === 计算下一状态价值（用于 GAE）===
        next_values = np.zeros(self.num_agents, dtype=np.float32)
        if not done:
            # 构建最后状态的增强观测
            final_enhanced = []
            if self.no_path_encoding:
                for obs in obs_list:
                    vec = obs_to_vector(obs, self.grid_size)
                    final_enhanced.append(np.concatenate([vec, np.zeros(extra_dim)]))
            else:
                for i, obs in enumerate(obs_list):
                    enhanced_vec = merge_obs_with_path(
                        obs, cbs_paths[i], self.path_encoder.max_len
                    )
                    final_enhanced.append(enhanced_vec)
            final_tensor = torch.FloatTensor(np.stack(final_enhanced)).to(self.device)
            final_global = final_tensor.flatten().unsqueeze(0)
            with torch.no_grad():
                next_values_tensor = self.critic(final_global).squeeze(0)
                next_values = next_values_tensor.cpu().numpy()

        return {
            "episode_reward": episode_reward,
            "episode_length": episode_length,
            "episode_replan": episode_replan,
            "episode_replan_time": episode_replan_time,
            "next_values": next_values,
            "agent_paths": [list(p) for p in self.env.agent_paths],
            "agent_targets": [list(t) for t in self.env.agent_targets],
            "trigger_loss": trigger_loss,
        }

    def _compute_trigger_features(self, positions, spatial_paths, obstacles, with_per_agent=False):
        blockage_ratios = []
        deviations = []
        for i, path in enumerate(spatial_paths):
            if not path:
                blockage_ratios.append(0.0)
                deviations.append(0.0)
                continue
            blocked = sum(1 for p in path if p in obstacles)
            blockage_ratios.append(blocked / len(path))
            pos = positions[i]
            min_dist = min(math.dist(pos, p) for p in path)
            deviations.append(min_dist)
        if with_per_agent:
            return max(blockage_ratios), deviations
        return max(blockage_ratios), max(deviations)

    def update(self, next_values: np.ndarray) -> Dict[str, float]:
        """
        PPO 策略更新（与 MAPPOTrainer 相同）
        """
        advantages, returns = self.buffer.compute_gae(
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            next_values=next_values,
        )
        self.buffer.set_advantages_and_returns(advantages, returns)
        batches = self.buffer.get_batches(self.config.batch_size)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        num_updates = 0

        for _ in range(self.config.num_epochs):
            for batch in batches:
                obs = batch["obs"]
                global_state = batch["global_state"]
                actions = batch["actions"]
                old_log_probs = batch["old_log_probs"]
                adv = batch["advantages"]
                ret = batch["returns"]

                # Actor 更新
                new_log_probs, entropy = self.actor.evaluate_actions(obs, actions)
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * adv
                surr2 = torch.clamp(
                    ratio, 1.0 - self.config.clip_param, 1.0 + self.config.clip_param
                ) * adv
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -entropy.mean()
                actor_total_loss = actor_loss + self.config.entropy_coef * entropy_loss

                self.actor_optimizer.zero_grad()
                actor_total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()

                # Critic 更新
                values_pred = self.critic(global_state).squeeze(-1)
                critic_loss = nn.MSELoss()(values_pred, ret)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                num_updates += 1

        self.buffer.clear()

        if num_updates > 0:
            return {
                "actor_loss": total_actor_loss / num_updates,
                "critic_loss": total_critic_loss / num_updates,
                "entropy": total_entropy / num_updates,
            }
        return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

    def evaluate(self, num_episodes: int = 10) -> Dict[str, float]:
        """评估当前策略（确定性，无 CBS 重规划触发）"""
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

            # 生成初始 CBS 路径（评估时也使用）
            starts = self.env.agent_positions
            goals = self.env.agent_targets
            cbs_paths = self.planner.plan(starts, goals)
            if cbs_paths is None:
                cbs_paths = [[] for _ in range(self.num_agents)]

            # 提取空间路径（不含时间维度），用于评估时叠加 CBS 奖励
            spatial_paths = [
                [(x, y) for x, y, t in p] if p else []
                for p in cbs_paths
            ]

            while not done and episode_length < self.config.episode_length:
                enhanced_obs_list = []
                extra_dim = self.path_encoder.get_extra_dim()
                for i, obs in enumerate(obs_list):
                    if self.no_path_encoding:
                        vec = obs_to_vector(obs, self.grid_size)
                        enhanced_vec = np.concatenate([vec, np.zeros(extra_dim)])
                    else:
                        enhanced_vec = merge_obs_with_path(
                            obs, cbs_paths[i], self.path_encoder.max_len
                        )
                    enhanced_obs_list.append(enhanced_vec)
                enhanced_tensor = torch.FloatTensor(
                    np.stack(enhanced_obs_list)
                ).to(self.device)

                actions = []
                with torch.no_grad():
                    for i in range(self.num_agents):
                        action, _ = self.actor.get_action(
                            enhanced_tensor[i], deterministic=True
                        )
                        actions.append(action)

                next_obs_list, base_rewards, done, info = self.env.step(actions)

                # 评估时叠加 CBS 跟随奖励，与训练时保持一致
                current_positions = self.env.agent_positions
                enhanced_rewards = list(base_rewards)
                for i in range(self.num_agents):
                    if spatial_paths[i]:
                        current_pos = current_positions[i]
                        if current_pos in spatial_paths[i]:
                            enhanced_rewards[i] += self.reward_cbs_follow
                        else:
                            min_dist = min(
                                math.dist(current_pos, p) for p in spatial_paths[i]
                            )
                            enhanced_rewards[i] -= self.penalty_deviation * min_dist

                episode_reward += sum(enhanced_rewards)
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

    def train(self) -> Dict[str, List[float]]:
        """完整训练流程"""
        history = {
            "episode_rewards": [],
            "actor_losses": [],
            "critic_losses": [],
            "replan_counts": [],
            "agent_paths": [],
            "agent_targets": [],
            "trigger_losses": [],
            "replan_times": [],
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

            rollout_stats = self.collect_rollout(episode=episode + 1)
            update_stats = self.update(rollout_stats["next_values"])

            history["episode_rewards"].append(rollout_stats["episode_reward"])
            history["actor_losses"].append(update_stats["actor_loss"])
            history["critic_losses"].append(update_stats["critic_loss"])
            history["replan_counts"].append(rollout_stats.get("episode_replan", 0))
            history["agent_paths"].append(rollout_stats.get("agent_paths", []))
            history["agent_targets"].append(rollout_stats.get("agent_targets", []))
            history["trigger_losses"].append(rollout_stats.get("trigger_loss", 0.0))
            history["replan_times"].append(rollout_stats.get("episode_replan_time", 0.0))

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
                print(
                    f"Episode {episode + 1}/{self.config.num_episodes} ({pct:.0f}%) | "
                    f"Reward: {rollout_stats['episode_reward']:.2f} | "
                    f"Eval: {eval_stats['eval_reward_mean']:.2f} +/- {eval_stats['eval_reward_std']:.2f} | "
                    f"SR: {eval_stats['eval_success_rate']:.1%} | "
                    f"ESR: {eval_stats['eval_episode_success_rate']:.1%} | "
                    f"SoC: {eval_stats['eval_soc']:.1f}" if eval_stats['eval_soc'] is not None else "SoC: N/A"
                    f" | Ms: {eval_stats['eval_makespan']:.1f} | "
                    f"Replan: {rollout_stats.get('episode_replan', 0)} | "
                    f"Loss: {update_stats['actor_loss']:.4f}/{update_stats['critic_loss']:.4f} | "
                    f"Time: {time.time() - start_time:.2f}s"
                )

        self._plot_training_curve(history)
        return history

    def _plot_training_curve(self, history):
        plot_training_curve(history, "results/training_curve.png")

    def save(self, path: str) -> None:
        """保存模型"""
        import os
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
