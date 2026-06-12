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

        axes[1].set_ylabel("Success Rate")
        axes[1].set_ylim(-0.05, 1.05)
        if history.get("eval_episode_srs"):
            axes[1].plot(history["eval_episodes"], history["eval_success_rates"],
                         "o-", color="steelblue", markersize=4, linewidth=1.5, label="ASR")
            axes[1].plot(history["eval_episodes"], history["eval_episode_srs"],
                         "s-", color="darkorange", markersize=4, linewidth=1.5, label="ESR")
        axes[1].set_xlabel("Episode")
        axes[1].legend()
        axes[1].set_title("Success Rate")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        print("[图表] training_curve.png 已保存")
    except Exception as e:
        print(f"[图表] 跳过 (matplotlib 异常: {e})")
