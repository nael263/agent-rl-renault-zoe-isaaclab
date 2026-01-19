# env.py
import torch
import math
import csv
import os
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_inv, wrap_to_pi, quat_from_angle_axis, quat_mul
from isaaclab.markers import VisualizationMarkers

class LimoEnvV3(DirectRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.TRAJECTORY_MODE = False 
        self.EXPORT_DATA = False   # Active l'enregistrement CSV
        self.CYCLE_TIME = 20.0
        self.NB_TOURS = 1

        self._drive_joint_indices, _ = self.scene["robot"].find_joints("front_.*_wheel_joint")
        self._steer_joint_indices, _ = self.scene["robot"].find_joints("front_.*_steer_joint")
        
        self.max_velocity = 8.0        
        self.max_steering_angle = 0.87 #d'apres le urdf 
        
        # --- INITIALISATION MARKERS ---
        self._goal_marker = VisualizationMarkers(self.cfg.goal_marker_cfg)
        self._robot_marker = VisualizationMarkers(self.cfg.robot_marker_cfg)
        self._goal_marker.set_visibility(True)
        self._robot_marker.set_visibility(True)

        # Cible 
        self.target_heading = torch.zeros(self.num_envs, device=self.device)
        self._marker_offset_rot = torch.tensor([0.7071068, 0.0, -0.7071068, 0.0], device=self.device).repeat(self.num_envs, 1)
        
        self.sim_time = 0.0
        self.data_log = []

    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clone()
        self.sim_time += self.cfg.sim.dt

        if self.TRAJECTORY_MODE:
            # On divise le temps total (20s) par 4 étapes
            cycle_timer = self.sim_time % self.CYCLE_TIME
            step_duration = self.CYCLE_TIME / 4.0 
            
            if cycle_timer < step_duration:
                new_heading = 0.0             # Tout droit
            elif cycle_timer < step_duration * 2:
                new_heading = math.pi / 4.0   # Gauche
            elif cycle_timer < step_duration * 3:
                new_heading = math.pi / 8.0        # Demi-tour
            else:
                new_heading = math.pi / 16.0  # Droite

            self.target_heading[:] = new_heading


        velocity_target = actions[:, 0] * self.max_velocity 
        wheel_radius = 0.274
        angular_velocity_target = velocity_target / wheel_radius
        steering_target = actions[:, 1] * self.max_steering_angle

        # Roues arrières
        joint_vel_targets = torch.zeros_like(self.robot.data.joint_vel_target)
        for idx in self._drive_joint_indices:
            joint_vel_targets[:, idx] = angular_velocity_target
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
        forward_w = quat_apply(self.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading_robot = torch.atan2(forward_w[:, 1], forward_w[:, 0])
        heading_error = wrap_to_pi(self.target_heading - heading_robot)

        obs = torch.cat([
            torch.cos(heading_error).unsqueeze(1),
            torch.sin(heading_error).unsqueeze(1),
            self.robot.data.root_lin_vel_b[:, 0].unsqueeze(1),
            self.robot.data.root_ang_vel_b[:, 2].unsqueeze(1)
        ], dim=-1)
        
        # --- LOGGING (Export CSV) ---
        if self.EXPORT_DATA and len(self.data_log) < 20000:
            real_val = wrap_to_pi(heading_robot[0]).item()
            target_val = self.target_heading[0].item()
            self.data_log.append([self.sim_time, target_val, real_val])

        # MISE A JOUR VISUELLE
        if self.sim.has_gui():
            self._update_markers(heading_robot)

        return {"policy": obs}

    def _update_markers(self, current_robot_heading):
        """
        Met à jour les flèches ROUGE et BLEUE.
        """
        
        marker_pos = self.robot.data.root_pos_w.clone()
        marker_pos[:, 2] += 2.5 # hauteur des marqueurs

        # --- 1. FLECHE ROUGE (CIBLE) --
        zeros = torch.zeros_like(self.target_heading)
        half_angle_tgt = self.target_heading * 0.5
        target_quat_z = torch.stack([torch.cos(half_angle_tgt), zeros, zeros, torch.sin(half_angle_tgt)], dim=-1)
        target_rot_final = quat_mul(target_quat_z, self._marker_offset_rot)
        self._goal_marker.visualize(translations=marker_pos, orientations=target_rot_final)

        # --- 2. FLECHE BLEUE (ROBOT) ---
        half_angle_rob = current_robot_heading * 0.5
        robot_quat_z = torch.stack([torch.cos(half_angle_rob), zeros, zeros, torch.sin(half_angle_rob)], dim=-1)
        robot_rot_final = quat_mul(robot_quat_z, self._marker_offset_rot)
        self._robot_marker.visualize(translations=marker_pos, orientations=robot_rot_final)

    def _get_rewards(self) -> torch.Tensor:
        forward_w = quat_apply(self.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading_robot = torch.atan2(forward_w[:, 1], forward_w[:, 0])
        error = torch.abs(wrap_to_pi(self.target_heading - heading_robot))
        
        rew_align = 1.0 - (error / math.pi)

        is_aligned = (1.0 + torch.cos(error)) * 0.5 #(error < 0.5).float()
        linear_velocity = self.robot.data.root_lin_vel_b[:, 0]
        
        rew_forward = is_aligned * linear_velocity
        return rew_align + rew_forward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.sim_time >= (self.CYCLE_TIME*self.NB_TOURS)
        died = torch.full((self.num_envs,), time_out, dtype=torch.bool, device=self.device)
        return died, torch.zeros_like(died)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        
        # --- SAUVEGARDE CSV AU MOMENT DU RESET (Environment 0) ---
        if 0 in env_ids and self.EXPORT_DATA and len(self.data_log) > 0:
            print(f"--- SAUVEGARDE CSV ZOE ---")
            try:
                with open("trajectoire_zoe.csv", mode='w', newline='', encoding='utf-8') as file:
                    writer = csv.writer(file)
                    writer.writerow(["Time_s", "Consigne_rad", "Reel_rad"])
                    writer.writerows(self.data_log)
                    file.flush()
                    os.fsync(file.fileno())
                print("--> SUCCES : trajectoire_zoe.csv créé.")
            except Exception as e:
                print(f"ERREUR CSV: {e}")

            # On vide le log et on remet le temps à 0
            self.data_log = []
            self.sim_time = 0.0

        # Reset Robot
        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_state_to_sim(default_root_state, env_ids)
        
        default_pos = self.robot.data.default_joint_pos[env_ids].clone()
        default_vel = self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_pos, default_vel, env_ids=env_ids)
        
        # Reset de la Cible
        if self.TRAJECTORY_MODE:
            # En mode trajectoire, on repart toujours de 0
            self.target_heading[env_ids] = 0.0
        else:
            # En mode entrainement normal, cible aléatoire
            self.target_heading[env_ids] = (torch.rand(len(env_ids), device=self.device) * 2 * math.pi) - math.pi

