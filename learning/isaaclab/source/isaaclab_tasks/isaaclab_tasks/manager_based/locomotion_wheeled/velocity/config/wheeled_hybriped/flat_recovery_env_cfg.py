from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.managers import RewardTermCfg as RewTerm
import isaaclab_tasks.manager_based.locomotion_wheeled.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion_wheeled.velocity.fall_recovery_env_cfg import FallRecoveryEnvCfg, RewardsCfg
##
# Pre-defined configs
##
from isaaclab_assets import WHEELED_HYBRIPED_CFG  # isort: skip
from isaaclab.sensors import CameraCfg, TiledCameraCfg

@configclass
class FlatRecoveryEnvCfg(FallRecoveryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.robot = WHEELED_HYBRIPED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no height scan
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None

        # no terrain curriculum
        self.curriculum.terrain_levels = None
        
        ###Reduce action scale
        self.actions.joint_pos.scale = 0.5

        #Termination
        self.rewards.standing_pose_reached.params["sensor_cfg"].body_names = ".*_wheel"
        self.rewards.far_from_center = None
        self.terminations.standing_recovered.params["sensor_cfg"].body_names = ".*_wheel"

        ###Event
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base_rotated"
        self.events.base_com.params["asset_cfg"].body_names = "base_rotated"
        
@configclass
class FlatRecoveryEnvCfg_PLAY(FlatRecoveryEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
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