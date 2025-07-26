from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
import isaaclab_tasks.manager_based.locomotion_wheeled.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion_wheeled.velocity.fall_recovery_env_cfg import FallRecoveryEnvCfg, RewardsCfg
from isaaclab.managers import SceneEntityCfg
##
# Pre-defined configs
##
from isaaclab_assets import WHEELED_HYBRIPED_CFG  # isort: skip
from isaaclab.sensors import CameraCfg, TiledCameraCfg
from isaaclab.terrains.config.rough import EVAL_ROUGH_TERRAINS_CFG

@configclass
class RoughRecoveryEnvCfg(FallRecoveryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.robot = WHEELED_HYBRIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base_rotated"
        self.scene.height_scanner.debug_vis = False
        self.scene.terrain.terrain_generator = EVAL_ROUGH_TERRAINS_CFG
        self.scene.terrain.terrain_generator.incremental = True
        self.scene.terrain.max_init_terrain_level = None

        # no terrain curriculum
        self.curriculum.terrain_levels = None
        self.observations.policy.height_scan = None
        self.episode_length_s = 7.0
        self.events.reset_base.params["pose_range"] = {
            "x": (-4.0, 4.0),
            "y": (-4.0, 4.0),
            "z": (1.0, 2.0),
            "roll": (-3.14, 3.14),
            "pitch": (-3.14, 3.14),
            "yaw": (-3.14, 3.14),
        }
        
        ###Reduce action scale
        self.actions.joint_pos.scale = 0.5

        #Termination
        params_reached = {
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"), 
            "base_height_target": 0.55, 
            "height_tol": 0.05,
            "vel_term": False,
            "orient_thresh": 0.05
        }
        self.rewards.standing_pose_reached = RewTerm(func=mdp.standing_pose_reached_still_rough, params=params_reached, weight=50.0)
        self.terminations.standing_recovered = DoneTerm(func=mdp.standing_pose_reached_still_rough, params=params_reached)

        self.rewards.standing_pose_reached.params["sensor_cfg"].body_names = ".*_wheel"
        self.terminations.standing_recovered.params["sensor_cfg"].body_names = ".*_wheel"

        ###Event
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_com.params["asset_cfg"].body_names = "base_rotated"
        
@configclass
class RoughRecoveryEnvCfg_PLAY(RoughRecoveryEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        # self.scene.num_envs = 50
        # self.scene.env_spacing = 2.5
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.base_external_force_torque = None
        self.events.push_robot = None