import math
import torch
import numpy as np

def get_rows_cols(n_envs):
    n = int(math.ceil(math.sqrt(n_envs)))
    return n, n

def get_row_col(n_envs, env_idx):
    sub_col, sub_row = np.unravel_index(env_idx, get_rows_cols(n_envs))
    return sub_row, sub_col

def get_terrain_params(gen_cfg):
    subterrain_cfg = list(gen_cfg.sub_terrains.values())[0]
    subterrain_name = list(gen_cfg.sub_terrains.keys())[0]
    terrain_params = torch.zeros(gen_cfg.num_rows*gen_cfg.num_cols, dtype=torch.long)
    if subterrain_name=="hf_pyramid_stairs":
        l, h = subterrain_cfg.step_height_range
    elif subterrain_name=="hf_pyramid_slope":
        l, h = subterrain_cfg.slope_range
        
    low, high = gen_cfg.difficulty_range  # e.g. (0.0, 1.0)

    indices = torch.arange(gen_cfg.num_rows * gen_cfg.num_cols,
                            dtype=torch.float32)

    # normalized progress (0 → 1)
    progress = indices / max(gen_cfg.num_rows * gen_cfg.num_cols - 1, 1)

    # map to difficulty range
    difficulty = low + progress * (high - low)

    # compute step heights
    terrain_params = l + (h - l) * difficulty
    return (subterrain_name, terrain_params, subterrain_cfg.inverted)


        
def apply_terrain_from_args(env_cfg, args_cli):
    from eval_terrain_generator_cfg import EvalTerrainGeneratorCfg
    from isaaclab.terrains.height_field.hf_terrains_cfg import (
        HfPyramidSlopedTerrainCfg,      # slope
        HfPyramidStairsTerrainCfg,      # stairs
        HfDiscreteObstaclesTerrainCfg,  # discrete obstacles
    )

    base_envs = env_cfg.scene.num_envs or 1
    rows, cols = get_rows_cols(base_envs)
    env_cfg.scene.num_envs = rows * cols

    # ----- flat plane (no generator) -----
    if args_cli.terrain_type == "plane":
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.scene.terrain.max_init_terrain_level = None
        # spawn a bit above the plane
        env_cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.6)
        return rows, cols

    # ----- heightfield generator terrains -----
    inverted = (args_cli.direction == "up")  # for slopes/stairs

    sub_terrains = {}
    if args_cli.terrain_type == "slope":
        sub_terrains["hf_pyramid_slope"] = HfPyramidSlopedTerrainCfg(
            proportion=1.0,
            slope_range=(0.0, 1.73),  # 0.5774
            platform_width=1.0,
            inverted=inverted,
        )
    elif args_cli.terrain_type == "stairs":
        sub_terrains["hf_pyramid_stairs"] = HfPyramidStairsTerrainCfg(
            proportion=1.0,
            step_height_range=(0.03, 0.4),#0.25),
            step_width=0.45,
            platform_width=1.0,
            inverted=inverted,
        )
    else:  # "discrete"
        sub_terrains["hf_discrete_obstacles"] = HfDiscreteObstaclesTerrainCfg(proportion=1.0)

    # ----- terrain generator -----
    gen = EvalTerrainGeneratorCfg(
        size=(6.0, 6.0),          # per-tile size
        num_rows=rows,
        num_cols=cols,
        curriculum=False,          # sweep difficulty across rows
        difficulty_range=(0.0, 1.0),
        color_scheme="none",
        sub_terrains=sub_terrains,
        border_width=1.0
    )

    env_cfg.scene.terrain.terrain_type = "generator"
    env_cfg.scene.terrain.terrain_generator = gen
    env_cfg.scene.terrain.max_init_terrain_level = None  # allow spawn anywhere on grid

    # print(get_height_at_pos(torch.zeros(base_envs, 3), torch.arange(base_envs), torch.ones(base_envs, 1, 2)))
    return gen