import math
import gymnasium as gym
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, PhysxCfg
from isaaclab.actuators import ImplicitActuatorCfg 
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.sensors import ImuCfg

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

    # 2. OBSTACLE (LA STRATEGIE "5 TONNES")
    obstacle: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Obstacle", 
        spawn=sim_utils.CuboidCfg(
            size=(0.5, 0.5, 0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            
            # --- PHYSIQUE DYNAMIQUE LOURDE ---
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False, # VRAIE PHYSIQUE
                disable_gravity=False,   # IL PÈSE SON POIDS
                linear_damping=100.0,    # Frotte énormément
                angular_damping=100.0,   # Ne tourne pas
                max_depenetration_velocity=100.0,
            ),
            # Masse énorme
            mass_props=sim_utils.MassPropertiesCfg(mass=5000.0),
            
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 0.25)), 
    )

    # 3. CIBLE
    target: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Target",
        spawn=sim_utils.SphereCfg(
            radius=0.2,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(8.0, 0.0, 0.25)), 
    )

    # 4. ROBOT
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
            rot=(1.0, 0.0, 0.0, 0.0),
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

    # 5. IMU
    imu: ImuCfg = ImuCfg(
        prim_path="/World/envs/env_.*/Vehicle/limo_ackerman/base_footprint",
        update_period=0.01, 
        offset=ImuCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        debug_vis=False,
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
        num_envs=64, 
        env_spacing=10.0, 
        replicate_physics=True
    )

    num_observations = 12
    num_actions = 2
    num_states = 0

    observation_space = gym.spaces.Box(low=-math.inf, high=math.inf, shape=(12,))
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,))
    state_space = gym.spaces.Box(low=-math.inf, high=math.inf, shape=(0,))


























    import torch
import math
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_inv

class LimoEnv(DirectRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._drive_joint_indices, _ = self.scene["robot"].find_joints("rear_.*_wheel")
        self._steer_joint_indices, _ = self.scene["robot"].find_joints(".*_steering_hinge_wheel")
        
        self.max_velocity = 2.0        
        self.max_steering_angle = 0.5 
        
        self._imu = self.scene.sensors["imu"]
        # Récupération des objets
        self._obstacle = self.scene["obstacle"]
        self._target = self.scene["target"]
        
        # Pour stocker la distance précédente (utile pour récompenser le progrès)
        self.prev_dist_to_target = None

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self._imu = self.scene.sensors["imu"]
        self._obstacle = self.scene["obstacle"]
        self._target = self.scene["target"]
        
        # Mémoire interne des positions
        self.obs_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_pos_w = torch.zeros((self.num_envs, 3), device=self.device)

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        velocity_target = -actions[:, 0] * self.max_velocity 
        steering_target = actions[:, 1] * self.max_steering_angle

        joint_vel_targets = torch.zeros_like(self.robot.data.joint_vel_target)
        for idx in self._drive_joint_indices:
            joint_vel_targets[:, idx] = velocity_target
        self.robot.set_joint_velocity_target(joint_vel_targets)

        joint_pos_targets = torch.zeros_like(self.robot.data.joint_pos_target)
        for idx in self._steer_joint_indices:
            joint_pos_targets[:, idx] = steering_target
        self.robot.set_joint_position_target(joint_pos_targets)
 
    def _apply_action(self):
        pass

    def _get_observations(self) -> dict:
        base_rot = self.robot.data.root_quat_w
        base_lin_vel = self.robot.data.root_lin_vel_b
        base_ang_vel = self.robot.data.root_ang_vel_b

        # 1. Cible Relative
        target_vec_w = self.target_pos_w - self.robot.data.root_pos_w
        inv_rot = quat_inv(base_rot)
        target_vec_b = quat_apply(inv_rot, target_vec_w)
        target_in_robot_frame = target_vec_b[:, :2] # X, Y

        # 2. Obstacle Relatif
        obs_vec_w = self.obs_pos_w - self.robot.data.root_pos_w
        obs_vec_b = quat_apply(inv_rot, obs_vec_w)
        obs_in_robot_frame = obs_vec_b[:, :2] # X, Y

        obs = torch.cat([
            base_lin_vel,   # 3
            base_ang_vel,   # 3
            self.actions,   # 2
            target_in_robot_frame, # 2
            obs_in_robot_frame     # 2
        ], dim=-1)
        
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        robot_pos_w = self.robot.data.root_pos_w
        robot_quat_w = self.robot.data.root_quat_w
        lin_vel = torch.norm(self.robot.data.root_lin_vel_b[:, :2], dim=1)
        
        # --- CALCULS ---
        dist_to_target = torch.norm(self.target_pos_w[:, :2] - robot_pos_w[:, :2], dim=1)
        dist_to_obs = torch.norm(self.obs_pos_w[:, :2] - robot_pos_w[:, :2], dim=1)
        
        # Alignement (Heading)
        target_vec = self.target_pos_w[:, :2] - robot_pos_w[:, :2]
        forward_w = quat_apply(robot_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading = torch.sum(forward_w[:, :2] * (target_vec / (dist_to_target.unsqueeze(1) + 1e-5)), dim=1)
        
        # --- REWARDS "AGRESSIVES" ---
        
        # 1. Progrès PUISSANT
        # On calcule combien de mètres il a gagné vers la cible
        if self.prev_dist_to_target is None:
            self.prev_dist_to_target = dist_to_target.clone()
        progress = (self.prev_dist_to_target - dist_to_target)
        # On multiplie par 150 : Avancer de 1cm rapporte 1.5 points. C'est énorme.
        # Ça rend l'action "Avancer" immédiatement rentable.
        rew_progress = progress * 150.0
        self.prev_dist_to_target = dist_to_target.clone()
        
        # 2. Alignement (Carotte)
        rew_align = torch.clamp(heading, min=0.0) * 0.2
        
        # 3. Pénalité de "Stationnement" (Bâton)
        # Si vitesse < 0.1 m/s, grosse pénalité. "Le sol est de la lave".
        is_stopped = (lin_vel < 0.1).float()
        rew_stopped = is_stopped * -0.5
        
        # 4. Bonus de Vitesse (Carotte)
        # On le paye pour rouler vite, peu importe où (le Heading corrigera la direction)
        rew_speed = lin_vel * 0.5

        # 5. Zone de Danger (Esquive)
        # Si < 0.45m, pénalité progressive
        safe_margin = 0.25
        in_danger = (dist_to_obs < safe_margin).float()
        # La pénalité augmente exponentiellement si on s'approche de 0
        rew_danger = in_danger * -5.0

        # 6. Victoire / Défaite
        rew_win = (dist_to_target < 0.4).float() * 500.0
        rew_crash = (dist_to_obs < 0.6).float() * -500.0
        
        # 7. Coût de vie (pression constante)
        rew_alive = -0.05

        return rew_progress + rew_align + rew_stopped + rew_speed + rew_danger + rew_win + rew_crash + rew_alive

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died = self.robot.data.root_pos_w[:, 2] < -1.0
        
        # Victoire (Cercle de 40cm autour de la cible)
        dist_to_target = torch.norm(self.target_pos_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=1)
        success = dist_to_target < 0.4
        
        # Crash (Cercle de 60cm autour de l'obstacle)
        dist_to_obs = torch.norm(self.obs_pos_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=1)
        crashed = dist_to_obs < 0.5 
        
        # Laisse (Si trop loin, reset)
        dist_origin = torch.norm(self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2], dim=1)
        too_far = dist_origin > 8.0
        
        return died | success | crashed | too_far, torch.zeros_like(died)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        
        # Reset Robot
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        default_root_state[:, 7:] = 0.0 
        self.robot.write_root_state_to_sim(default_root_state, env_ids)

        default_joint_vel = self.robot.data.default_joint_vel[env_ids].clone()
        default_joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)

        # Reset Mémoire Progrès
        if self.prev_dist_to_target is not None:
            self.prev_dist_to_target[env_ids] = 10.0 # Valeur haute pour init

        # --- GENERATION ALEATOIRE DE LA SCENE ---
        # 1. Obstacle (Toujours devant, entre 2m et 3m)
        obs_x = (torch.rand(len(env_ids), device=self.device) * 1.0) + 2.0
        obs_y = (torch.rand(len(env_ids), device=self.device) * 2.0) - 1.0 
        
        # 2. Cible (Derrière l'obstacle, entre 4m et 5m)
        tgt_x = obs_x + 2.0 + (torch.rand(len(env_ids), device=self.device) * 1.0)
        # La cible peut être un peu à gauche ou à droite, forçant une courbe
        tgt_y = (torch.rand(len(env_ids), device=self.device) * 4.0) - 2.0

        # --- MISE A JOUR PHYSIQUE & MEMOIRE ---
        env_origins = self.scene.env_origins[env_ids]
        
        # Obstacle
        self.obs_pos_w[env_ids, 0] = env_origins[:, 0] + obs_x
        self.obs_pos_w[env_ids, 1] = env_origins[:, 1] + obs_y
        self.obs_pos_w[env_ids, 2] = 0.25
        obs_state = self._obstacle.data.default_root_state[env_ids].clone()
        obs_state[:, 0] = self.obs_pos_w[env_ids, 0]
        obs_state[:, 1] = self.obs_pos_w[env_ids, 1]
        obs_state[:, 2] = 0.25
        self._obstacle.write_root_state_to_sim(obs_state, env_ids)

        # Target (EN HAUTEUR 1.0m)
        self.target_pos_w[env_ids, 0] = env_origins[:, 0] + tgt_x
        self.target_pos_w[env_ids, 1] = env_origins[:, 1] + tgt_y
        self.target_pos_w[env_ids, 2] = 1.0 # <--- EN L'AIR
        tgt_state = self._target.data.default_root_state[env_ids].clone()
        tgt_state[:, 0] = self.target_pos_w[env_ids, 0]
        tgt_state[:, 1] = self.target_pos_w[env_ids, 1]
        tgt_state[:, 2] = 1.0
        self._target.write_root_state_to_sim(tgt_state, env_ids)





























        import torch
import math
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_inv

class LimoEnv(DirectRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._drive_joint_indices, _ = self.scene["robot"].find_joints("rear_.*_wheel")
        self._steer_joint_indices, _ = self.scene["robot"].find_joints(".*_steering_hinge_wheel")
        
        self.max_velocity = 2.0        
        self.max_steering_angle = 0.5 
        
        self._imu = self.scene.sensors["imu"]
        # Récupération des objets
        self._obstacle = self.scene["obstacle"]
        self._target = self.scene["target"]
        
        # Pour stocker la distance précédente (utile pour récompenser le progrès)
        self.prev_dist_to_target = None

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self._imu = self.scene.sensors["imu"]
        self._obstacle = self.scene["obstacle"]
        self._target = self.scene["target"]
        
        # Mémoire interne des positions
        self.obs_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_pos_w = torch.zeros((self.num_envs, 3), device=self.device)

        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        velocity_target = -actions[:, 0] * self.max_velocity 
        steering_target = actions[:, 1] * self.max_steering_angle

        joint_vel_targets = torch.zeros_like(self.robot.data.joint_vel_target)
        for idx in self._drive_joint_indices:
            joint_vel_targets[:, idx] = velocity_target
        self.robot.set_joint_velocity_target(joint_vel_targets)

        joint_pos_targets = torch.zeros_like(self.robot.data.joint_pos_target)
        for idx in self._steer_joint_indices:
            joint_pos_targets[:, idx] = steering_target
        self.robot.set_joint_position_target(joint_pos_targets)
 
    def _apply_action(self):
        pass

    def _get_observations(self) -> dict:
        base_rot = self.robot.data.root_quat_w
        base_lin_vel = self.robot.data.root_lin_vel_b
        base_ang_vel = self.robot.data.root_ang_vel_b

        # 1. Cible Relative
        target_vec_w = self.target_pos_w - self.robot.data.root_pos_w
        inv_rot = quat_inv(base_rot)
        target_vec_b = quat_apply(inv_rot, target_vec_w)
        target_in_robot_frame = target_vec_b[:, :2] # X, Y

        # 2. Obstacle Relatif
        obs_vec_w = self.obs_pos_w - self.robot.data.root_pos_w
        obs_vec_b = quat_apply(inv_rot, obs_vec_w)
        obs_in_robot_frame = obs_vec_b[:, :2] # X, Y

        obs = torch.cat([
            base_lin_vel,   # 3
            base_ang_vel,   # 3
            self.actions,   # 2
            target_in_robot_frame, # 2
            obs_in_robot_frame     # 2
        ], dim=-1)
        
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        robot_pos_w = self.robot.data.root_pos_w
        robot_quat_w = self.robot.data.root_quat_w
        lin_vel = torch.norm(self.robot.data.root_lin_vel_b[:, :2], dim=1)
        
        # --- CALCULS ---
        dist_to_target = torch.norm(self.target_pos_w[:, :2] - robot_pos_w[:, :2], dim=1)
        dist_to_obs = torch.norm(self.obs_pos_w[:, :2] - robot_pos_w[:, :2], dim=1)
        
        # Alignement (Heading)
        target_vec = self.target_pos_w[:, :2] - robot_pos_w[:, :2]
        forward_w = quat_apply(robot_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading = torch.sum(forward_w[:, :2] * (target_vec / (dist_to_target.unsqueeze(1) + 1e-5)), dim=1)
        
        # --- REWARDS "AGRESSIVES" ---
        
        # 1. Progrès PUISSANT
        # On calcule combien de mètres il a gagné vers la cible
        if self.prev_dist_to_target is None:
            self.prev_dist_to_target = dist_to_target.clone()
        progress = (self.prev_dist_to_target - dist_to_target)
        # On multiplie par 150 : Avancer de 1cm rapporte 1.0 points.
        rew_progress = progress * 100.0
        self.prev_dist_to_target = dist_to_target.clone()
        
        # 3. Pénalité de "Stationnement" (Bâton)
        # Si vitesse < 0.1 m/s, grosse pénalité. "Le sol est de la lave".
        is_stopped = (lin_vel < 0.1).float()
        rew_stopped = is_stopped * -0.5
        
        # 4. Bonus de Vitesse (Carotte)
        # On le paye pour rouler vite, peu importe où (le Heading corrigera la direction)
        rew_speed = lin_vel * 0.5

        # 5. Zone de Danger (Esquive)
        # Si < 0.45m, pénalité progressive
        safe_margin = 0.25
        in_danger = (dist_to_obs < safe_margin).float()
        # La pénalité augmente exponentiellement si on s'approche de 0
        rew_danger = in_danger * -5.0

        # 6. Victoire / Défaite
        rew_win = (dist_to_target < 0.4).float() * 500.0
        rew_crash = (dist_to_obs < 0.6).float() * -500.0
        
        # 7. Coût de vie (pression constante)
        rew_alive = -0.05

        return rew_progress + rew_align + rew_stopped + rew_speed + rew_danger + rew_win + rew_crash + rew_alive

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died = self.robot.data.root_pos_w[:, 2] < -1.0
        
        # Victoire (Cercle de 40cm autour de la cible)
        dist_to_target = torch.norm(self.target_pos_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=1)
        success = dist_to_target < 0.4
        
        # Crash (Cercle de 60cm autour de l'obstacle)
        dist_to_obs = torch.norm(self.obs_pos_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=1)
        crashed = dist_to_obs < 0.5 
        
        # Laisse (Si trop loin, reset)
        dist_origin = torch.norm(self.robot.data.root_pos_w[:, :2] - self.scene.env_origins[:, :2], dim=1)
        too_far = dist_origin > 8.0
        
        return died | success | crashed | too_far, torch.zeros_like(died)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        
        # Reset Robot
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        default_root_state[:, 7:] = 0.0 
        self.robot.write_root_state_to_sim(default_root_state, env_ids)

        default_joint_vel = self.robot.data.default_joint_vel[env_ids].clone()
        default_joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)

        # Reset Mémoire Progrès
        if self.prev_dist_to_target is not None:
            self.prev_dist_to_target[env_ids] = 10.0 # Valeur haute pour init

        # --- GENERATION ALEATOIRE DE LA SCENE ---
        # 1. Obstacle (Toujours devant, entre 2m et 3m)
        obs_x = (torch.rand(len(env_ids), device=self.device) * 1.0) + 2.0
        obs_y = (torch.rand(len(env_ids), device=self.device) * 2.0) - 1.0 
        
        # 2. Cible (Derrière l'obstacle, entre 4m et 5m)
        tgt_x = obs_x + 2.0 + (torch.rand(len(env_ids), device=self.device) * 1.0)
        # La cible peut être un peu à gauche ou à droite, forçant une courbe
        tgt_y = (torch.rand(len(env_ids), device=self.device) * 4.0) - 2.0

        # --- MISE A JOUR PHYSIQUE & MEMOIRE ---
        env_origins = self.scene.env_origins[env_ids]
        
        # Obstacle
        self.obs_pos_w[env_ids, 0] = env_origins[:, 0] + obs_x
        self.obs_pos_w[env_ids, 1] = env_origins[:, 1] + obs_y
        self.obs_pos_w[env_ids, 2] = 0.25
        obs_state = self._obstacle.data.default_root_state[env_ids].clone()
        obs_state[:, 0] = self.obs_pos_w[env_ids, 0]
        obs_state[:, 1] = self.obs_pos_w[env_ids, 1]
        obs_state[:, 2] = 0.25
        self._obstacle.write_root_state_to_sim(obs_state, env_ids)

        # Target 
        self.target_pos_w[env_ids, 0] = env_origins[:, 0] + tgt_x
        self.target_pos_w[env_ids, 1] = env_origins[:, 1] + tgt_y
        self.target_pos_w[env_ids, 2] = 0.0 #sol
        tgt_state = self._target.data.default_root_state[env_ids].clone()
        tgt_state[:, 0] = self.target_pos_w[env_ids, 0]
        tgt_state[:, 1] = self.target_pos_w[env_ids, 1]
        tgt_state[:, 2] = 0.005
        self._target.write_root_state_to_sim(tgt_state, env_ids)




















play.py
"""
Script pour jouer (Play) un checkpoint SKRL avec Isaac Lab.
VERSION CORRIGÉE (Fix 'bool object is not callable')
"""

import argparse
from isaaclab.app import AppLauncher

# --- 1. CONFIGURATION ET LANCEMENT DE L'APP ---
parser = argparse.ArgumentParser(description="Joue un agent entraine.")
parser.add_argument("--task", type=str, default="Limo-Direct-v0", help="Nom de la tache")
parser.add_argument("--checkpoint", type=str, required=True, help="Chemin vers le fichier .pt")
parser.add_argument("--num_envs", type=int, default=1, help="Nombre de robots")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- 2. IMPORTS (APRES L'APP) ---
import os
import torch
import torch.nn as nn
import gymnasium as gym

from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import IsaacLabWrapper
# IMPORT CRUCIAL AJOUTÉ :
from skrl.resources.preprocessors.torch import RunningStandardScaler

import vehicle_agent.tasks
from vehicle_agent.tasks.direct.vehicle_agent.vehicle_agent_env_cfg import LimoEnvCfg

# --- 3. MODELE ---
class SharedModel(GaussianMixin, DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0, reduction="sum", role="policy")
        DeterministicMixin.__init__(self, clip_actions=False, role="value")

        self.net_container = nn.Sequential(
            nn.LazyLinear(out_features=32),
            nn.ELU(),
            nn.LazyLinear(out_features=32),
            nn.ELU(),
        )
        self.policy_layer = nn.LazyLinear(out_features=self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.full(size=(self.num_actions,), fill_value=0.0), requires_grad=True)
        self.value_layer = nn.LazyLinear(out_features=1)

    def act(self, inputs, role):
        if role == "policy":
            return GaussianMixin.act(self, inputs, role)
        elif role == "value":
            return DeterministicMixin.act(self, inputs, role)

    def compute(self, inputs, role=""):
        if role == "policy":
            return self.policy_layer(self.net_container(inputs["states"])), self.log_std_parameter, {}
        elif role == "value":
            return self.value_layer(self.net_container(inputs["states"])), {}

def main():
    # --- 4. CHARGEMENT ENVIRONNEMENT ---
    env_cfg = LimoEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # render_mode="human" est important pour forcer l'affichage si possible, 
    # mais avec Isaac Lab AppLauncher, l'affichage est géré par l'App.
    # On garde rgb_array pour éviter les erreurs de compatibilité gym.
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    
    env = IsaacLabWrapper(env) 
    device = env.device

    print(f"[INFO] Environnement chargé. Observations: {env.observation_space.shape[0]}")

    # --- 5. AGENT ---
    models = {}
    models["policy"] = SharedModel(env.observation_space, env.action_space, device)
    models["value"] = models["policy"]

    cfg = PPO_DEFAULT_CONFIG.copy()
    
    # --- CORRECTION DE L'ERREUR ICI ---
    # Au lieu de True, on donne la CLASSE du processeur
    cfg["state_preprocessor"] = RunningStandardScaler 
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    
    agent = PPO(models=models, 
                memory=None, 
                cfg=cfg, 
                observation_space=env.observation_space, 
                action_space=env.action_space, 
                device=device)

    print(f"[INFO] Chargement du checkpoint : {args_cli.checkpoint}")
    agent.load(args_cli.checkpoint)

    # --- 6. JOUER ---
    print("[INFO] Lancement de la démo... (Ctrl+C pour quitter)")
    obs, _ = env.reset()
    agent.set_running_mode("eval")
    
    while simulation_app.is_running():
        with torch.no_grad():
            actions = agent.act(obs, timestep=0, timesteps=0)[0]
        
        obs, reward, terminated, truncated, info = env.step(actions)
        
        if terminated.any() or truncated.any():
            obs, _ = env.reset()

    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()


playv3.py 
"""
Script pour jouer (Play) un checkpoint SKRL avec Isaac Lab.
VERSION V3 (Avec Obstacles)
"""

import argparse
from isaaclab.app import AppLauncher

# --- 1. CONFIGURATION ET LANCEMENT DE L'APP ---
parser = argparse.ArgumentParser(description="Joue un agent entraine.")
# On met la tache V3 par défaut
parser.add_argument("--task", type=str, default="Isaac-Limo-RewardV3-Direct-v0", help="Nom de la tache")
parser.add_argument("--checkpoint", type=str, required=True, help="Chemin vers le fichier .pt")
parser.add_argument("--num_envs", type=int, default=1, help="Nombre de robots")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- 2. IMPORTS (APRES L'APP) ---
import os
import torch
import torch.nn as nn
import gymnasium as gym

from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.envs.wrappers.torch import IsaacLabWrapper
from skrl.resources.preprocessors.torch import RunningStandardScaler

import vehicle_agent.tasks
# --- CORRECTION ICI : IMPORT DE LA CONFIG V3 ---
from vehicle_agent.tasks.direct.limo_v3.limo_env_v3_cfg import LimoEnvV3Cfg

# --- 3. MODELE ---
class SharedModel(GaussianMixin, DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0, reduction="sum", role="policy")
        DeterministicMixin.__init__(self, clip_actions=False, role="value")

        self.net_container = nn.Sequential(
            nn.LazyLinear(out_features=32),
            nn.ELU(),
            nn.LazyLinear(out_features=32),
            nn.ELU(),
        )
        self.policy_layer = nn.LazyLinear(out_features=self.num_actions)
        self.log_std_parameter = nn.Parameter(torch.full(size=(self.num_actions,), fill_value=0.0), requires_grad=True)
        self.value_layer = nn.LazyLinear(out_features=1)

    def act(self, inputs, role):
        if role == "policy":
            return GaussianMixin.act(self, inputs, role)
        elif role == "value":
            return DeterministicMixin.act(self, inputs, role)

    def compute(self, inputs, role=""):
        if role == "policy":
            return self.policy_layer(self.net_container(inputs["states"])), self.log_std_parameter, {}
        elif role == "value":
            return self.value_layer(self.net_container(inputs["states"])), {}

def main():
    # --- 4. CHARGEMENT ENVIRONNEMENT ---
    # On instancie la config V3
    env_cfg = LimoEnvV3Cfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    
    env = IsaacLabWrapper(env) 
    device = env.device

    print(f"[INFO] Environnement chargé. Observations: {env.observation_space.shape[0]}")

    # --- 5. AGENT ---
    models = {}
    models["policy"] = SharedModel(env.observation_space, env.action_space, device)
    models["value"] = models["policy"]

    cfg = PPO_DEFAULT_CONFIG.copy()
    
    cfg["state_preprocessor"] = RunningStandardScaler 
    cfg["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    
    agent = PPO(models=models, 
                memory=None, 
                cfg=cfg, 
                observation_space=env.observation_space, 
                action_space=env.action_space, 
                device=device)

    print(f"[INFO] Chargement du checkpoint : {args_cli.checkpoint}")
    agent.load(args_cli.checkpoint)

    # --- 6. JOUER ---
    print("[INFO] Lancement de la démo... (Ctrl+C pour quitter)")
    obs, _ = env.reset()
    agent.set_running_mode("eval")
    
    while simulation_app.is_running():
        with torch.no_grad():
            actions = agent.act(obs, timestep=0, timesteps=0)[0]
        
        obs, reward, terminated, truncated, info = env.step(actions)
        
        if terminated.any() or truncated.any():
            obs, _ = env.reset()

    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()





play2.py