import numpy as np
import gymnasium as gym
from abc import ABC, abstractmethod

class BaseEnv(gym.envs.mujoco.MujocoEnv, gym.utils.EzPickle, ABC):
    """
    Base class for all environments.
    """
    
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 50
    }
    
    def __init__(self, 
                 xml_model_path: str,
                 observation_space: gym.spaces.Box,
                 default_camera_config,
                 render_mode: str = "rgb_array",
                 **kwargs):

        self.observation_space = observation_space
        self.default_camera_config = default_camera_config
        self.render_mode = render_mode
        # import IPython; IPython.embed(); exit()
        gym.envs.mujoco.MujocoEnv.__init__(
            self,
            model_path=xml_model_path,
            observation_space=observation_space,
            render_mode=render_mode,
            default_camera_config=default_camera_config,
            frame_skip=10,
            **kwargs
        )
        
        gym.utils.EzPickle.__init__(self, default_camera_config, render_mode, **kwargs)
        
    def reset(self, seed=None, **kwargs):
        """
        Reset the environment, optionally setting a seed.
        
        Args:
            seed (int, optional): The random seed to use for this reset.
            **kwargs: Additional arguments for reset logic.
        
        Returns:
            observation: The initial observation after reset.
            info: Additional reset information.
        """
        # Handle the seed using the base class method
        if seed is not None:
            super().reset(seed=seed)
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        
        # Call your custom reset logic here
        observation = self.reset_model()  # Reset model-specific logic
        info = {}  # Add any additional reset info if needed
        
        return observation, info
    
    @abstractmethod
    def reset_model(self):
        raise NotImplementedError
    
    @abstractmethod
    def compute_reward(self, prev_state, next_state):
        """Abstract method for reward calculation."""
        raise NotImplementedError

    @abstractmethod
    def compute_termination(self, next_state):
        """Abstract method for termination condition."""
        raise NotImplementedError

    @abstractmethod
    def step(self, action):
        """Abstract method for step logic."""
        raise NotImplementedError