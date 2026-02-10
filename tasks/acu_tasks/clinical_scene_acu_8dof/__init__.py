
# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0  

import gymnasium as gym
import os

from . import clinical_scene_acu_8dof_joint_env_cfg


gym.register(
    id="Isaac-Clinical-Scene-Acupuncture-acu8-Joint",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": clinical_scene_acu_8dof_joint_env_cfg.ClinicalAcu8DoFJointEnvCfg,
    },
    disable_env_checker=True,
)

