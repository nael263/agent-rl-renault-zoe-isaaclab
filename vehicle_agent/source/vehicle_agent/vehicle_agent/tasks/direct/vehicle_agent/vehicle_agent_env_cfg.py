# env_cfg.py
import math
import gymnasium as gym
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, PhysxCfg
from isaaclab.actuators import ImplicitActuatorCfg 
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.markers import VisualizationMarkersCfg

@configclass
class LimoSceneCfg(InteractiveSceneCfg):
    # 1. SOL
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        ),
    )

    dome_light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    # 2. ROBOT
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Vehicle",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/isaac/3d_model/urdf/limo_ackerman/limo_ackerman1.usd",
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                fix_root_link=False,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.20),
        ),
        actuators={
            "drive_wheels": ImplicitActuatorCfg(
                joint_names_expr=["rear_.*_wheel"], 
                effort_limit=50.0,
                velocity_limit=15.0,
                stiffness=0.0,   
                damping=2.0,
            ),
            "steering_wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*_steering_hinge_wheel"], 
                effort_limit=50.0,
                velocity_limit=5.0,
                stiffness=10.0, 
                damping=2.0,
            ),
        },
    )

@configclass
class LimoEnvCfg(DirectRLEnvCfg):
    decimation = 2
    episode_length_s = 10.0

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=2,
        device="cuda:0",
        physx=PhysxCfg(
            min_position_iteration_count=4,
            min_velocity_iteration_count=1,
        ),
    )

    scene: LimoSceneCfg = LimoSceneCfg(
        num_envs=2000, 
        env_spacing=5.0, 
        replicate_physics=True
    )

    # --- VISUALISATEURS (MARKERS) ---
    # C'est ici qu'on définit l'apparence exacte
    goal_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/GoalMarker",
        markers={
            "arrow": sim_utils.ConeCfg(
                radius=0.05,  # Plus fin
                height=0.3,   # Plus long
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)), # ROUGE
            )
        }
    )

    robot_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/RobotMarker",
        markers={
            "arrow": sim_utils.ConeCfg(
                radius=0.05, 
                height=0.3, 
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)), # BLEU
            )
        }
    )

    # Observations & Actions
    num_observations = 4 
    num_actions = 2
    num_states = 0 

    observation_space = gym.spaces.Box(low=-math.inf, high=math.inf, shape=(num_observations,))
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(num_actions,))
    state_space = gym.spaces.Box(low=-math.inf, high=math.inf, shape=(0,))