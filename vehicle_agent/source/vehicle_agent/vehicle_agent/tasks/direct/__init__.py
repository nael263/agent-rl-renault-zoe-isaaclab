import gymnasium as gym

from .vehicle_agent.vehicle_agent_env import LimoEnv
from .vehicle_agent.vehicle_agent_env_cfg import LimoEnvCfg
# Import V2 
from .limo_new_reward.limo_env_v2 import LimoEnvV2 
from .limo_new_reward.limo_env_v2_cfg import LimoEnvV2Cfg
# Import v3
from .limo_v3.limo_env_v3 import LimoEnvV3
from .limo_v3.limo_env_v3_cfg import LimoEnvV3Cfg

gym.register(
    id="Limo-Direct-v0",
    entry_point="vehicle_agent.tasks.direct.vehicle_agent.vehicle_agent_env:LimoEnv",
    
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": LimoEnvCfg,
        "skrl_cfg_entry_point": f"{__name__}:vehicle_agent/agents/skrl_ppo_cfg.yaml",
    },
)

# Registration V2 
gym.register(
    id="Isaac-Limo-RewardV2-Direct-v0",
    entry_point="vehicle_agent.tasks.direct.limo_new_reward.limo_env_v2:LimoEnvV2",
    
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": LimoEnvV2Cfg, # Pointe vers la V2
        "skrl_cfg_entry_point": f"{__name__}:vehicle_agent/agents/skrl_ppo_cfg.yaml",
    },
)

# REGISTRATION V3
gym.register(
    id="Isaac-Limo-RewardV3-Direct-v0",
    entry_point="vehicle_agent.tasks.direct.limo_v3.limo_env_v3:LimoEnvV3",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": LimoEnvV3Cfg,
        "skrl_cfg_entry_point": f"{__name__}:vehicle_agent/agents/skrl_ppo_cfg.yaml",
    },
)