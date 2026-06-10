import numpy as np


def plot_training_curve(history, save_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        rewards = history["episode_rewards"]
        axes[0].plot(rewards, alpha=0.2, color="steelblue")
        window = max(5, len(rewards) // 20)
        if len(rewards) >= window:
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            axes[0].plot(range(window - 1, len(rewards)), smoothed, color="steelblue", linewidth=2, label="Train")
        if history["eval_rewards"]:
            axes[0].errorbar(history["eval_episodes"], history["eval_rewards"],
                             yerr=history["eval_stds"], fmt="ro", capsize=3, label="Eval")
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Reward")
        axes[0].legend()
        axes[0].set_title("Reward")

        axes[1].plot(history["actor_losses"], alpha=0.7, label="Actor Loss")
        axes[1].plot(history["critic_losses"], alpha=0.7, label="Critic Loss")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].set_title("Loss")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        print("[图表] training_curve.png 已保存")
    except Exception as e:
        print(f"[图表] 跳过 (matplotlib 异常: {e})")
