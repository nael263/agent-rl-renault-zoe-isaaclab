import torch
import math
import csv
import os
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, wrap_to_pi, quat_mul
from isaaclab.markers import VisualizationMarkers

class LimoEnvV2(DirectRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # --- PARAMETRES ---
        self.TRAJECTORY_MODE = False  # False pour TRAIN
        self.EXPORT_DATA = True      # False pour TRAIN
        self.CYCLE_TIME = 20.0        
 

        self._drive_joint_indices, _ = self.scene["robot"].find_joints("rear_.*_wheel")
        self._steer_joint_indices, _ = self.scene["robot"].find_joints(".*_steering_hinge_wheel")
        
        self.max_velocity = 2.0        
        self.max_steering_angle = 0.5 
        
        # Markers
        self._goal_marker = VisualizationMarkers(self.cfg.goal_marker_cfg)
        self._robot_marker = VisualizationMarkers(self.cfg.robot_marker_cfg)
        self._goal_marker.set_visibility(True)
        self._robot_marker.set_visibility(True)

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

        # 1. TRAJECTOIRE
        if self.TRAJECTORY_MODE:
            new_heading = 1.5 * math.sin(self.sim_time * 0.5)
            self.target_heading[:] = new_heading

        # 2. PHYSIQUE : BRIDAGE MARCHE AVANT UNIQUEMENT
        raw_throttle = self.actions[:, 0]
        throttle_0_to_1 = (raw_throttle + 1.0) / 2.0
        velocity_target = throttle_0_to_1 * self.max_velocity 
        steering_target = self.actions[:, 1] * self.max_steering_angle

        # Moteurs
        joint_vel_targets = torch.zeros_like(self.robot.data.joint_vel_target)
        for idx in self._drive_joint_indices:
            joint_vel_targets[:, idx] = velocity_target
        self.robot.set_joint_velocity_target(joint_vel_targets)

        # Direction
        joint_pos_targets = torch.zeros_like(self.robot.data.joint_pos_target)
        for idx in self._steer_joint_indices:
            joint_pos_targets[:, idx] = steering_target
        self.robot.set_joint_position_target(joint_pos_targets)
 
    def _apply_action(self):
        pass

    def _get_observations(self) -> dict:

        forward_w_raw = quat_apply(self.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading_raw = torch.atan2(forward_w_raw[:, 1], forward_w_raw[:, 0])
 
        heading_robot = wrap_to_pi(heading_raw + math.pi)
        heading_error = wrap_to_pi(self.target_heading - heading_robot)

        obs = torch.cat([
            torch.cos(heading_error).unsqueeze(1),
            torch.sin(heading_error).unsqueeze(1),
            self.robot.data.root_lin_vel_b[:, 0].unsqueeze(1),
            self.robot.data.root_ang_vel_b[:, 2].unsqueeze(1)
        ], dim=-1)
        
        # LOGGING
        if self.EXPORT_DATA and len(self.data_log) < 20000:
            real_val_tensor = wrap_to_pi(heading_robot)
            real_val = real_val_tensor.item()
            self.data_log.append([self.sim_time, self.target_heading[0].item(), real_val])
        
        if self.sim.has_gui():
            self._update_markers(heading_robot)

        return {"policy": obs}

    def _update_markers(self, current_robot_heading):
        marker_pos = self.robot.data.root_pos_w.clone()
        marker_pos[:, 2] += 0.5 

        zeros = torch.zeros_like(self.target_heading)
        half_angle_tgt = self.target_heading * 0.5
        target_quat_z = torch.stack([torch.cos(half_angle_tgt), zeros, zeros, torch.sin(half_angle_tgt)], dim=-1)
        target_rot_final = quat_mul(target_quat_z, self._marker_offset_rot)
        self._goal_marker.visualize(translations=marker_pos, orientations=target_rot_final)

        visual_heading = current_robot_heading 
        half_angle_rob = visual_heading * 0.5
        robot_quat_z = torch.stack([torch.cos(half_angle_rob), zeros, zeros, torch.sin(half_angle_rob)], dim=-1)
        robot_rot_final = quat_mul(robot_quat_z, self._marker_offset_rot)
        self._robot_marker.visualize(translations=marker_pos, orientations=robot_rot_final)

    def _get_rewards(self) -> torch.Tensor:
        forward_w_raw = quat_apply(self.robot.data.root_quat_w, torch.tensor([1.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1))
        heading_raw = torch.atan2(forward_w_raw[:, 1], forward_w_raw[:, 0])
        heading_robot = wrap_to_pi(heading_raw + math.pi)

        error = torch.abs(wrap_to_pi(self.target_heading - heading_robot))
        
        rew_align = 1.0 - (error / math.pi)
        
        # Reward Vitesse POSITIVE
        lin_vel = self.robot.data.root_lin_vel_b[:, 0]
        rew_forward = lin_vel * 2.0 
        rew_off_track = (error > 1.0).float() * -0.5
        
        return rew_align + rew_forward + rew_off_track

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.sim_time >= self.CYCLE_TIME
        dones = torch.full((self.num_envs,), time_out, dtype=torch.bool, device=self.device)
        return dones, torch.zeros_like(dones)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        
        if 0 in env_ids and self.EXPORT_DATA and len(self.data_log) > 0:
            print(f"--- SAUVEGARDE CSV ---")
            try:
                with open("trajectoire_limo.csv", mode='w', newline='', encoding='utf-8') as file:
                    writer = csv.writer(file)
                    writer.writerow(["Time_s", "Consigne_rad", "Reel_rad"])
                    writer.writerows(self.data_log)
                    file.flush()
                    os.fsync(file.fileno())
                print("--> SUCCES.")
            except Exception as e:
                print(e)
            self.data_log = []
            self.sim_time = 0.0

        default_root_state = self.robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_state_to_sim(default_root_state, env_ids)
        
        default_pos = self.robot.data.default_joint_pos[env_ids].clone()
        default_vel = self.robot.data.default_joint_vel[env_ids].clone()
        self.robot.write_joint_state_to_sim(default_pos, default_vel, env_ids=env_ids)

        if self.TRAJECTORY_MODE:
            self.target_heading[env_ids] = 0.0
        else:
            self.target_heading[env_ids] = (torch.rand(len(env_ids), device=self.device) * 2 * math.pi) - math.pi