# env.py
import torch
import math
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_inv, wrap_to_pi, quat_from_angle_axis, quat_mul
from isaaclab.markers import VisualizationMarkers

class LimoEnv(DirectRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._drive_joint_indices, _ = self.scene["robot"].find_joints("rear_.*_wheel")
        self._steer_joint_indices, _ = self.scene["robot"].find_joints(".*_steering_hinge_wheel")
        
        self.max_velocity = 2.0        
        self.max_steering_angle = 0.5 
        
        # --- INITIALISATION MARKERS ---
        self._goal_marker = VisualizationMarkers(self.cfg.goal_marker_cfg)
        self._robot_marker = VisualizationMarkers(self.cfg.robot_marker_cfg)
        self._goal_marker.set_visibility(True)
        self._robot_marker.set_visibility(True)

        # Cible (Angle Heading)
        self.target_heading = torch.zeros(self.num_envs, device=self.device)
        self._marker_offset_rot = torch.tensor([0.7071068, 0.0, -0.7071068, 0.0], device=self.device).repeat(self.num_envs, 1)


    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        velocity_target = actions[:, 0] * self.max_velocity 
        steering_target = actions[:, 1] * self.max_steering_angle

        # Roues arrières
        joint_vel_targets = torch.zeros_like(self.robot.data.joint_vel_target)
        for idx in self._drive_joint_indices:
            joint_vel_targets[:, idx] = velocity_target
        self.robot.set_joint_velocity_target(joint_vel_targets)

        # Roues avants
        joint_pos_targets = torch.zeros_like(self.robot.data.joint_pos_target)
        for idx in self._steer_joint_indices:
            joint_pos_targets[:, idx] = steering_target
        self.robot.set_joint_position_target(joint_pos_targets)
 
    def _apply_action(self):
        pass

    def _get_observations(self) -> dict:
        # 1. Heading Robot (Angle actuel)
        # On projette le quaternion du robot pour avoir son angle sur le plan 2D
        forward_w = quat_apply(self.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading_robot = torch.atan2(forward_w[:, 1], forward_w[:, 0])

        # 2. Erreur
        heading_error = wrap_to_pi(self.target_heading - heading_robot)

        obs = torch.cat([
            torch.cos(heading_error).unsqueeze(1),
            torch.sin(heading_error).unsqueeze(1),
            self.robot.data.root_lin_vel_b[:, 0].unsqueeze(1),
            self.robot.data.root_ang_vel_b[:, 2].unsqueeze(1)
        ], dim=-1)
        
        # MISE A JOUR VISUELLE
        if self.sim.has_gui():
            self._update_markers(heading_robot)

        return {"policy": obs}

    def _update_markers(self, current_robot_heading):
        """
        Met à jour les flèches ROUGE et BLEUE.
        """
        # Position : 50cm au dessus du robot
        marker_pos = self.robot.data.root_pos_w.clone()
        marker_pos[:, 2] += 0.5 

        # --- 1. FLECHE ROUGE (CIBLE) --
        zeros = torch.zeros_like(self.target_heading)
        half_angle_tgt = self.target_heading * 0.5
        target_quat_z = torch.stack([torch.cos(half_angle_tgt), zeros, zeros, torch.sin(half_angle_tgt)], dim=-1)
        
        # On applique la correction (Z -> X)
        # Formule: q_final = q_rotation_z * q_correction_cone
        target_rot_final = quat_mul(target_quat_z, self._marker_offset_rot)
        
        self._goal_marker.visualize(translations=marker_pos, orientations=target_rot_final)


        # --- 2. FLECHE BLEUE (ROBOT) ---
        # On crée le quaternion qui correspond à l'angle du ROBOT
        half_angle_rob = current_robot_heading * 0.5
        robot_quat_z = torch.stack([torch.cos(half_angle_rob), zeros, zeros, torch.sin(half_angle_rob)], dim=-1)

        # On applique la correction (Z -> X)
        robot_rot_final = quat_mul(robot_quat_z, self._marker_offset_rot)

        self._robot_marker.visualize(translations=marker_pos, orientations=robot_rot_final)


    def _get_rewards(self) -> torch.Tensor:
        forward_w = quat_apply(self.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading_robot = torch.atan2(forward_w[:, 1], forward_w[:, 0])
        error = torch.abs(wrap_to_pi(self.target_heading - heading_robot))
        
        rew_align = 1.0 - (error / math.pi)
    
        is_aligned = (error < 0.5).float()
        linear_velocity = self.robot.data.root_lin_vel_b[:, 0]
        
        rew_forward = is_aligned * linear_velocity
        return rew_align + rew_forward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return died, torch.zeros_like(died)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        
        # Reset Robot
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_state_to_sim(default_root_state, env_ids)
        
        default_pos = self.robot.data.default_joint_pos[env_ids].clone()
        default_vel = self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_pos, default_vel, env_ids=env_ids)

        # Nouvelle Cible Aléatoire
        self.target_heading[env_ids] = (torch.rand(len(env_ids), device=self.device) * 2 * math.pi) - math.pi