"""
Script pour jouer (Play) un checkpoint SKRL avec Isaac Lab.
VERSION V3 
"""

import argparse
from isaaclab.app import AppLauncher

# --- 1. CONFIGURATION ET LANCEMENT DE L'APP ---
parser = argparse.ArgumentParser(description="Joue un agent entraine.")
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
