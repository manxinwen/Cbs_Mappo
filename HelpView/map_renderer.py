import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Tuple, Optional

AGV_COLORS = [
    "#E74C3C", "#2ECC71", "#3498DB", "#F39C12",
    "#9B59B6", "#1ABC9C", "#E67E22", "#34495E",
]
OBSTACLE_COLOR = "#333333"
TARGET_COLOR = "#3498DB"
GRID_LINE_COLOR = "#CCCCCC"


def render_ascii_map(grid: np.ndarray, agent_positions: List[Tuple[int, int]],
                     agent_targets: List[Tuple[int, int]]):
    rows, cols = grid.shape
    display = [["." for _ in range(cols)] for _ in range(rows)]

    for i in range(rows):
        for j in range(cols):
            if grid[i, j] == 1:
                display[i][j] = "#"

    for idx, (r, c) in enumerate(agent_targets):
        if 0 <= r < rows and 0 <= c < cols:
            display[r][c] = chr(ord("a") + idx)

    for idx, (r, c) in enumerate(agent_positions):
        if 0 <= r < rows and 0 <= c < cols:
            display[r][c] = str(idx)

    print()
    print("=" * 60)
    print("  仓储仿真地图")
    print("=" * 60)
    print()
    print("  # = 障碍物 | 0-9 = AGV 起始 | a-j = 目标")
    print()

    top_bar = "   " + "".join(str(j % 10) for j in range(cols))
    print(top_bar)

    for i, row in enumerate(display):
        line = f"{i:2d} " + "".join(row)
        print(line)

    print()


def save_static_map(env, save_path: Optional[str] = None, show: bool = False):
    grid = env.static_grid if env.static_grid is not None else env.current_grid
    if grid is None:
        return
    rows, cols = grid.shape
    positions = env.agent_positions
    targets = env.agent_targets
    num_agents = len(positions)

    fig, ax = plt.subplots(figsize=(cols * 0.5, rows * 0.5), dpi=150)

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    for i in range(rows + 1):
        ax.axhline(y=i - 0.5, color=GRID_LINE_COLOR, linewidth=0.3)
    for j in range(cols + 1):
        ax.axvline(x=j - 0.5, color=GRID_LINE_COLOR, linewidth=0.3)

    for i in range(rows):
        for j in range(cols):
            if grid[i, j] == 1:
                rect = plt.Rectangle(
                    (j - 0.5, rows - 1 - i - 0.5), 1, 1,
                    facecolor=OBSTACLE_COLOR, edgecolor="white", linewidth=0.5,
                )
                ax.add_patch(rect)

    for idx, (r, c) in enumerate(targets):
        plot_y = rows - 1 - r
        ax.text(c, plot_y, f"T{idx}", color=TARGET_COLOR, fontsize=10,
                ha="center", va="center", fontweight="bold")

    for idx, (r, c) in enumerate(positions):
        color = AGV_COLORS[idx % len(AGV_COLORS)]
        plot_y = rows - 1 - r
        ax.plot(c, plot_y, "o", color=color, markersize=10, zorder=5)
        ax.text(c, plot_y, f"A{idx}", color="white", fontsize=7,
                ha="center", va="center", fontweight="bold", zorder=6)

    seed = getattr(env.config, "seed", "?")
    ax.set_title(f"Initial Map | {rows}x{cols} | {num_agents} AGVs | Seed {seed}",
                 fontsize=12, fontweight="bold")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[地图] 静态地图已保存: {os.path.abspath(save_path)}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def save_episode_animation(env, agent_paths: List[List[Tuple[int, int]]],
                           save_path: str, fps: int = 4,
                           agent_targets: Optional[List[Tuple[int, int]]] = None):
    """生成移动路径的帧序列动画（PNG 帧 + 组合 GIF）

    Args:
        env: WarehouseGridEnv 实例
        agent_paths: 每个 agent 的路径列表 [ [(x,y), ...], ... ]
        save_path: 输出路径（.gif）
        fps: 帧率
        agent_targets: 目标位置
    """
    grid = env.static_grid if env.static_grid is not None else env.current_grid
    if grid is None or not agent_paths:
        return

    # 展平所有路径为时间步序列
    max_steps = max(len(p) for p in agent_paths) if agent_paths else 0
    if max_steps <= 1:
        return

    from matplotlib.animation import FuncAnimation

    rows, cols = grid.shape
    targets = agent_targets if agent_targets is not None else env.agent_targets
    num_agents = len(agent_paths)

    fig, ax = plt.subplots(figsize=(cols * 0.6, rows * 0.6), dpi=120)
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # 绘制静态障碍物
    for i in range(rows):
        for j in range(cols):
            if grid[i, j] == 1:
                rect = plt.Rectangle(
                    (j - 0.5, rows - 1 - i - 0.5), 1, 1,
                    facecolor=OBSTACLE_COLOR, edgecolor=GRID_LINE_COLOR, linewidth=0.3,
                )
                ax.add_patch(rect)

    # 绘制目标
    for idx, (r, c) in enumerate(targets):
        plot_y = rows - 1 - r
        ax.text(c, plot_y, f"T{idx}", color=TARGET_COLOR, fontsize=9,
                ha="center", va="center", fontweight="bold", alpha=0.7)

    # 动态元素
    agent_dots = []
    trail_lines = {}
    for idx in range(num_agents):
        color = AGV_COLORS[idx % len(AGV_COLORS)]
        dot, = ax.plot([], [], "o", color=color, markersize=10, zorder=5)
        agent_dots.append(dot)
        trail_lines[idx] = []

    step_text = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                        fontsize=10, va="top", fontweight="bold")

    def update(frame):
        for idx in range(num_agents):
            path = agent_paths[idx]
            if frame < len(path):
                r, c = path[frame]
                plot_y = rows - 1 - r
                agent_dots[idx].set_data([c], [plot_y])
                # 绘制轨迹线
                trail_xs = [p[1] for p in path[:frame+1]]
                trail_ys = [rows - 1 - p[0] for p in path[:frame+1]]
                if len(trail_xs) > 1:
                    if idx in trail_lines:
                        for line in trail_lines[idx]:
                            line.remove()
                        trail_lines[idx] = []
                    line, = ax.plot(trail_xs, trail_ys, color=AGV_COLORS[idx % len(AGV_COLORS)],
                                    linewidth=1.5, alpha=0.6, zorder=3)
                    trail_lines[idx] = [line]
            else:
                agent_dots[idx].set_data([], [])
        step_text.set_text(f"Step {frame}")
        return agent_dots + [step_text]

    anim = FuncAnimation(fig, update, frames=max_steps, interval=1000 // fps, blit=False)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    anim.save(save_path, writer="pillow", fps=fps, dpi=120)
    plt.close(fig)
    print(f"[动画] 已保存: {os.path.abspath(save_path)}")


def save_episode_trajectory(env, agent_paths: List[List[Tuple[int, int]]],
                            save_path: Optional[str] = None, show: bool = False,
                            agent_targets: Optional[List[Tuple[int, int]]] = None):
    grid = env.static_grid if env.static_grid is not None else env.current_grid
    if grid is None or not agent_paths:
        return
    rows, cols = grid.shape
    targets = agent_targets if agent_targets is not None else env.agent_targets
    num_agents = len(agent_paths)

    max_steps = max(len(p) for p in agent_paths) if agent_paths else 0

    fig, ax = plt.subplots(figsize=(cols * 0.6, rows * 0.6), dpi=150)

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    for i in range(rows + 1):
        ax.axhline(y=i - 0.5, color=GRID_LINE_COLOR, linewidth=0.3)
    for j in range(cols + 1):
        ax.axvline(x=j - 0.5, color=GRID_LINE_COLOR, linewidth=0.3)

    for i in range(rows):
        for j in range(cols):
            if grid[i, j] == 1:
                rect = plt.Rectangle(
                    (j - 0.5, rows - 1 - i - 0.5), 1, 1,
                    facecolor=OBSTACLE_COLOR, edgecolor=GRID_LINE_COLOR, linewidth=0.3,
                )
                ax.add_patch(rect)

    for idx, (r, c) in enumerate(targets):
        plot_y = rows - 1 - r
        ax.text(c, plot_y, f"T{idx}", color=TARGET_COLOR, fontsize=9,
                ha="center", va="center", fontweight="bold", alpha=0.7)

    for idx, path in enumerate(agent_paths):
        if len(path) < 2:
            continue
        color = AGV_COLORS[idx % len(AGV_COLORS)]
        xs = [p[1] for p in path]
        ys = [rows - 1 - p[0] for p in path]

        ax.plot(xs, ys, color=color, linewidth=2, alpha=0.8, zorder=3)

        start_x, start_y = xs[0], ys[0]
        ax.plot(start_x, start_y, "o", color=color, markersize=8, zorder=4)

        end_x, end_y = xs[-1], ys[-1]
        ax.plot(end_x, end_y, "*", color=color, markersize=12, zorder=4)

    ax.set_title(f"Trajectories | {num_agents} AGVs | {max_steps} Steps",
                 fontsize=12, fontweight="bold")

    legend_handles = []
    for idx in range(num_agents):
        c = AGV_COLORS[idx % len(AGV_COLORS)]
        legend_handles.append(plt.Line2D([0], [0], color=c, linewidth=2, label=f"AGV-{idx}"))
    ax.legend(handles=legend_handles, loc="lower right", fontsize=7, ncol=2)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[地图] 轨迹图已保存: {os.path.abspath(save_path)}")

    if show:
        plt.show()
    else:
        plt.close(fig)
