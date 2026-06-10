"""
仓储环境配置文件
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class WarehouseConfig:
    """仓储环境配置"""

    # ========== 地图配置 ==========
    map_str: Optional[str] = None           # 自定义 ASCII 地图
    size: int = 16                          # 随机地图尺寸（未提供 map_str 时使用）
    density: float = 0.3                    # 随机地图障碍密度
    seed: Optional[int] = 42                # 随机种子
    map_file_path: Optional[str] = None     # 外部数字地图文件路径（0=空地,1=障碍,2=送检点）
    randomize_start_goal: bool = False  # False=方案A(固定起止点), True=方案B(随机起止点)

    # ========== 仓库地图参数 ==========
    use_warehouse_map: bool = False         # True: 用货架+巷道布局, False: 用随机密度地图
    aisle_width: int = 2                    # 巷道宽度
    shelf_width: int = 2                    # 货架宽度
    num_aisles: int = 3                     # 纵向巷道数
    cross_aisles: int = 2                   # 横向主巷道数

    # ========== 智能体配置 ==========
    num_agents: int = 4                     # AGV 数量
    obs_radius: int = 2                     # 观测半径（泡泡圈大小）
    max_episode_steps: int = 128            # 最大 episode 步数

    # ========== 碰撞系统 ==========
    collision_system: str = "soft"          # soft / blocked
    # soft: 碰撞只给惩罚，不终止
    # blocked: 碰撞后无法移动（硬碰撞）

    # ========== 任务配置 ==========
    task_type: str = "single"               # single / two_stage
    # single: 一段式（起点→终点）
    # two_stage: 两段式（起点→取货点→放置点）

    # ========== 永久障碍物配置（可开关） ==========
    enable_permanent_obstacles: bool = True     # 是否启用永久障碍物
    permanent_obs_spawn_prob: float = 0.02        # 每步生成概率
    permanent_obs_density: float = 0.05           # 初始障碍密度（占地图比例）
    permanent_obs_on_path_prob: float = 0.8       # 障碍出现在 CBS 路径上的概率

    # ========== 接口配置 ==========
    integration: Optional[str] = None       # None (Gymnasium API) / PettingZoo / PyMARL

    # ========== 可视化配置 ==========
    render_mode: Optional[str] = None       # human / None

    @property
    def grid_size(self) -> int:
        """返回地图实际尺寸"""
        if self.map_str:
            lines = self.map_str.strip().split("\n")
            return len(lines)
        return self.size
