"""
统一训练脚本：自动依次/并行运行三个算法

用法:
    python experiments/run_all.py
    python experiments/run_all.py --episodes 200 --seed 1 --parallel
    python experiments/run_all.py --algorithms mappo hybrid --episodes 100
"""

import sys
import os
import argparse
import json
import time
import subprocess
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ALGORITHMS = {
    "mappo": {
        "script": "experiments/train_mappo.py",
        "name": "Pure MAPPO",
        "model": "mappo_baseline.pt",
    },
    "hybrid": {
        "script": "experiments/train_hybrid.py",
        "name": "CBS-Hybrid",
        "model": "hybrid_mappo.pt",
    },
    "cbs": {
        "script": "experiments/train_cbs_only.py",
        "name": "Pure PA*",
        "model": None,
    },
}


def run_algorithm(algo_key, args, base_dir):
    """运行单个算法训练脚本，输出隔离在独立子目录"""
    algo = ALGORITHMS[algo_key]
    algo_dir = os.path.abspath(os.path.join(base_dir, algo_key))
    os.makedirs(algo_dir, exist_ok=True)

    script_abs = os.path.abspath(algo["script"])

    cmd = [
        sys.executable, "-u",
        script_abs,
        "--num_agents", str(args.num_agents),
        "--seed", str(args.seed),
        "--episodes", str(args.episodes),
        "--size", str(args.size),
        "--density", str(args.density),
    ]
    if args.use_warehouse_map:
        cmd += [
            "--use_warehouse_map",
            "--aisle_width", str(args.aisle_width),
            "--shelf_width", str(args.shelf_width),
            "--num_aisles", str(args.num_aisles),
            "--cross_aisles", str(args.cross_aisles),
        ]
    if args.map_file:
        cmd += ["--map_file", os.path.abspath(args.map_file)]
    if args.randomize_start_goal:
        cmd += ["--randomize_start_goal"]
    if args.learned_trigger and algo_key == "hybrid":
        cmd += ["--learned_trigger"]
    if args.enable_obstacles:
        cmd += ["--enable_obstacles"]
    cmd += ["--output_dir", algo_dir]

    log_path = os.path.join(algo_dir, "train.log")

    print(f"\n{'=' * 65}")
    print(f"  开始训练: {algo['name']}")
    print(f"  输出目录: {algo_dir}")
    print(f"  日志文件: {log_path}")
    print(f"{'=' * 65}")

    start = time.time()
    returncode = -1

    # TeeWriter 在子进程内写 train.log，这里只实时输出到终端
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=algo_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")

    proc.wait()
    returncode = proc.returncode
    elapsed = time.time() - start

    print(f"\n  {algo['name']} 完成，耗时: {elapsed / 60:.1f} 分钟，返回码: {returncode}")

    # 从日志解析关键指标
    metrics = parse_log(log_path, algo_key)

    return {
        "algo": algo_key,
        "name": algo["name"],
        "output_dir": algo_dir,
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "metrics": metrics,
    }


def parse_log(log_path, algo_key):
    """从训练日志解析最终指标"""
    metrics = {}
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()

            # 最终奖励
            if "最终平均奖励:" in line or "最终 20ep 平均奖励:" in line:
                try:
                    metrics["final_reward"] = float(line.split(":")[-1].strip())
                except:
                    pass

            # 总重规划次数
            if "总重规划次数:" in line:
                try:
                    metrics["total_replan"] = int(line.split(":")[-1].strip())
                except:
                    pass

            # 评估奖励
            if "评估奖励:" in line and "+/-" in line:
                try:
                    parts = line.split(":")[-1].strip().split("+/-")
                    metrics["eval_reward"] = float(parts[0].strip())
                    metrics["eval_reward_std"] = float(parts[1].strip())
                except:
                    pass

            # 评估步数
            if "评估步数:" in line:
                try:
                    metrics["eval_length"] = float(line.split(":")[-1].strip())
                except:
                    pass

            # 评估碰撞
            if "评估碰撞:" in line:
                try:
                    metrics["eval_collision"] = float(line.split(":")[-1].strip())
                except:
                    pass

            # 评估重规划
            if "评估重规划:" in line:
                try:
                    metrics["eval_replan"] = float(line.split(":")[-1].strip())
                except:
                    pass

            # SR / SoC / Makespan (来自 evaluate() 打印)
            if "SR:" in line and "SoC:" in line and "Ms:" in line:
                try:
                    sr_part = line.split("SR:")[1].split("%")[0].strip()
                    metrics["success_rate"] = float(sr_part)
                    soc_part = line.split("SoC:")[1].split("|")[0].strip()
                    metrics["soc"] = float(soc_part)
                    ms_part = line.split("Ms:")[1].strip()
                    metrics["makespan"] = float(ms_part)
                except:
                    pass
    except Exception as e:
        print(f"  [警告] 解析 {algo_key} 日志失败: {e}")

    return metrics


def print_summary_table(results):
    """打印对比表格"""
    print("\n" + "=" * 90)
    print("  训练汇总")
    print("=" * 90)

    headers = ["指标"] + [r["name"] for r in results]
    col_width = 20

    def fmt_row(label, *vals):
        row = f"{label:<20}"
        for v in vals:
            if v is None:
                row += f"{'—':<{col_width}}"
            elif isinstance(v, float):
                row += f"{v:<{col_width}.2f}"
            elif isinstance(v, int):
                row += f"{v:<{col_width}d}"
            else:
                row += f"{str(v):<{col_width}}"
        return row

    print(fmt_row("指标", *[r["name"] for r in results]))
    print("-" * 90)

    # 耗时
    print(fmt_row("耗时(分钟)", *[r["elapsed_seconds"] / 60 for r in results]))

    # 最终奖励
    print(fmt_row(
        "最终奖励",
        *[r["metrics"].get("final_reward") for r in results]
    ))

    # 评估奖励
    print(fmt_row(
        "评估奖励",
        *[r["metrics"].get("eval_reward") for r in results]
    ))

    # 评估步数
    print(fmt_row(
        "评估步数",
        *[r["metrics"].get("eval_length") for r in results]
    ))

    # 评估碰撞
    print(fmt_row(
        "评估碰撞",
        *[r["metrics"].get("eval_collision") for r in results]
    ))

    # SR
    print(fmt_row(
        "成功率(%)",
        *[r["metrics"].get("success_rate") for r in results]
    ))

    # SoC
    print(fmt_row(
        "SoC",
        *[r["metrics"].get("soc") for r in results]
    ))

    # Makespan
    print(fmt_row(
        "Makespan",
        *[r["metrics"].get("makespan") for r in results]
    ))

    # 重规划
    print(fmt_row(
        "总重规划",
        *[r["metrics"].get("total_replan") for r in results]
    ))

    print("=" * 90)


def generate_comparison_chart(results, save_path):
    """生成对比柱状图"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [跳过] matplotlib 未安装，无法生成对比图")
        return

    names = [r["name"] for r in results]
    colors = ["#e74c3c", "#3498db", "#2ecc71"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        f"Algorithm Comparison ({results[0]['metrics'].get('eval_reward', 'N/A')})",
        fontsize=14,
    )

    def bar_plot(ax, metric_key, title, ylabel):
        vals = [r["metrics"].get(metric_key, 0) for r in results]
        has_data = any(v is not None for v in vals)
        if not has_data:
            ax.set_visible(False)
            return
        vals = [v if v is not None else 0 for v in vals]
        bars = ax.bar(names, vals, color=colors, edgecolor="black", alpha=0.8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=15)
        for bar, val in zip(bars, vals):
            height = bar.get_height()
            ax.annotate(
                f"{val:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=9,
            )

    bar_plot(axes[0, 0], "eval_reward", "Eval Reward", "Reward")
    bar_plot(axes[0, 1], "eval_length", "Eval Length", "Steps")
    bar_plot(axes[0, 2], "eval_collision", "Eval Collision", "Count")
    bar_plot(axes[1, 0], "success_rate", "Success Rate", "%")
    bar_plot(axes[1, 1], "soc", "Sum of Costs", "Cost")
    bar_plot(axes[1, 2], "makespan", "Makespan", "Steps")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  对比图表已保存: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="统一训练脚本：自动运行 MAPF 算法对比实验"
    )
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--density", type=float, default=0.3)
    parser.add_argument("--use_warehouse_map", action="store_true", help="使用真实货架+巷道布局")
    parser.add_argument("--map_file", type=str, default=None, help="数字地图文件路径（None=随机栅格）")
    parser.add_argument("--randomize_start_goal", action="store_true", help="启用方案B: 每episode随机AGV起止点")
    parser.add_argument("--learned_trigger", action="store_true", help="Hybrid使用LearnedReplanTrigger替代手写规则")
    parser.add_argument("--enable_obstacles", action="store_true", help="开启永久障碍物 (Phase 2)")
    parser.add_argument("--aisle_width", type=int, default=2)
    parser.add_argument("--shelf_width", type=int, default=2)
    parser.add_argument("--num_aisles", type=int, default=3)
    parser.add_argument("--cross_aisles", type=int, default=2)
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="并行运行三个算法（慎用，CPU/内存压力大）",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["mappo", "hybrid", "cbs"],
        choices=["mappo", "hybrid", "cbs"],
        help="选择要运行的算法，默认全部",
    )
    parser.add_argument(
        "--output_base",
        type=str,
        default="results/all_experiments",
        help="结果输出根目录",
    )
    args = parser.parse_args()

    if args.map_file:
        base_dir = os.path.join(args.output_base, f"seed{args.seed}_n{args.num_agents}_map")
    else:
        base_dir = os.path.join(args.output_base, f"seed{args.seed}_n{args.num_agents}_s{args.size}_d{args.density}")
    os.makedirs(base_dir, exist_ok=True)

    print(f"\n{'#' * 70}")
    print(f"#  统一训练脚本")
    print(f"#  算法: {', '.join(ALGORITHMS[k]['name'] for k in args.algorithms)}")
    print(f"#  配置: {args.num_agents} agents, {args.size}x{args.size}, density={args.density}")
    print(f"#  训练: {args.episodes} episodes, seed={args.seed}")
    print(f"#  模式: {'并行' if args.parallel else '串行'}")
    print(f"#  输出: {os.path.abspath(base_dir)}")
    print(f"{'#' * 70}")

    # 保存实验配置
    config = vars(args)
    config["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(base_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    results = []

    if args.parallel:
        print("\n[并行模式] 同时启动三个训练进程...")
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=len(args.algorithms)) as executor:
            futures = {
                executor.submit(run_algorithm, algo_key, args, base_dir): algo_key
                for algo_key in args.algorithms
            }
            for future in as_completed(futures):
                algo_key = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f"\n  [错误] {ALGORITHMS[algo_key]['name']} 运行失败: {e}")
                    results.append({
                        "algo": algo_key,
                        "name": ALGORITHMS[algo_key]["name"],
                        "error": str(e),
                    })
    else:
        print("\n[串行模式] 依次运行...")
        for algo_key in args.algorithms:
            result = run_algorithm(algo_key, args, base_dir)
            results.append(result)

    # 按原始顺序排序
    order = {k: i for i, k in enumerate(args.algorithms)}
    results.sort(key=lambda r: order.get(r["algo"], 99))

    # 保存汇总
    with open(os.path.join(base_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    # 打印汇总表格
    print_summary_table(results)

    # 生成对比图
    try:
        chart_path = os.path.join(base_dir, "comparison.png")
        generate_comparison_chart(results, chart_path)
    except Exception as e:
        print(f"  [警告] 生成对比图失败: {e}")

    print(f"\n{'=' * 70}")
    print(f"  全部完成！结果保存在: {os.path.abspath(base_dir)}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
