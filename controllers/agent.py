import abc
import numpy as np
import gymnasium as gym
import omegaconf
import jax
import jax.numpy as jnp
from jax import debug
from typing import Tuple

class BaseAgent(abc.ABC):
    """Abstract class for all agents."""
    
    @abc.abstractmethod
    def act(self, obs: np.ndarray, **kwargs) -> np.ndarray:
        """Issues an action given an observation.
        
        Args:
            obs (np.ndarray): the observation for which the action is needed.
            
        Returns:
            (np.ndarray): the action.
        
        """
        pass
    
    @abc.abstractmethod
    def reset(self):
        pass
    
class RandomAgent(BaseAgent):
    """An agent that samples action from the environments action space.

    Args:
        env (gym.Env): the real environment on which the agent will act.
    """

    def __init__(self, env: gym.Env):
        self.env = env
        self.env.action_space.seed(42)

    def act(self, *_args, **_kwargs) -> np.ndarray:
        """Issues an action given an observation.

        Returns:
            (np.ndarray): an action sampled from the environment's action space.
        """
        return self.env.action_space.sample(), None
    
    def reset(self):
        pass
    
class TrajectoryPlanningAgent(BaseAgent):
    def __init__(self, controller, reference_class, key=None):
        
        """
        Wraps a JAX-based controller for compatibility with step_env_and_add_to_buffer.

        Args:
            controller: The JAX-based controller (e.g., CEMController).
            key (jax.random.PRNGKey, optional): Random key for JAX operations.
        """
        self.controller = controller
        self.reference_class = reference_class
        self.reference_func = reference_class.get_ref_state
        self.state_dim = self.controller.model.state_dim
        self.action_dim = self.controller.model.action_dim
        self.key = key if key is not None else jax.random.PRNGKey(0)

        # Initialize the controller state
        self.previous_solution = self.controller.previous_solution        
        
    def set_reference(self, ref_class):
        self.reference_class = ref_class
        self.reference_func = self.reference_class.get_ref_state
    
    def act(self, t: float, obs: np.ndarray, **kwargs) -> np.ndarray:
        """
        Generates an action using the wrapped controller.

        Args:
            t (float): Current time step.
            obs (np.ndarray): Current state of the environment.
            **kwargs: Additional arguments, including 'reference'.

        Returns:
            np.ndarray: Action to take in the environment.
        """
        state = jnp.array(obs, dtype=jnp.float32)
        reference = jnp.array(self.reference_func(t), dtype=jnp.float32)
        # Call the controller's act function
        action, self.key, self.previous_solution = self.controller.act(
            state, reference, self.key, self.previous_solution
        )
        return np.array(action, dtype=np.float32), np.array(reference, dtype=np.float32)
    
    def reset(self):
        """
        Resets the controller state.
        """
        self.controller.reset()
        self.previous_solution = self.controller.previous_solution
        

def complete_agent_cfg(
    env, agent_cfg: omegaconf.DictConfig
):
    """Completes an agent's configuration given information from the environment.

    The goal of this function is to completed information about state and action shapes and ranges,
    without requiring the user to manually enter this into the Omegaconf configuration object.

    It will check for and complete any of the following keys:

        - "obs_dim": set to env.observation_space.shape
        - "action_dim": set to env.action_space.shape
        - "action_range": set to max(env.action_space.high) - min(env.action_space.low)
        - "action_lb": set to env.action_space.low
        - "action_ub": set to env.action_space.high

    Note:
        If the user provides any of these values in the Omegaconf configuration object, these
        *will not* be overridden by this function.

    """
    obs_shape = env.observation_space.shape
    act_shape = env.action_space.shape


    def _check_and_replace(key: str, value, cfg: omegaconf.DictConfig):
        if key in cfg.keys() and key not in cfg:
            setattr(cfg, key, value)

    _check_and_replace("num_inputs", obs_shape[0], agent_cfg)
    if "action_space" in agent_cfg.keys() and isinstance(
        agent_cfg.action_space, omegaconf.DictConfig
    ):
        _check_and_replace("low", env.action_space.low.tolist(), agent_cfg.action_space)
        _check_and_replace(
            "high", env.action_space.high.tolist(), agent_cfg.action_space
        )
        _check_and_replace("shape", env.action_space.shape, agent_cfg.action_space)

    if "obs_dim" in agent_cfg.keys() and "obs_dim" not in agent_cfg:
        agent_cfg.obs_dim = obs_shape[0]
    if "action_dim" in agent_cfg.keys() and "action_dim" not in agent_cfg:
        agent_cfg.action_dim = act_shape[0]
    if "action_range" in agent_cfg.keys() and "action_range" not in agent_cfg:
        agent_cfg.action_range = [
            float(env.action_space.low.min()),
            float(env.action_space.high.max()),
        ]

    if "action_lb" in agent_cfg.keys() and "action_lb" not in agent_cfg:
        agent_cfg.action_lb = env.action_space.low.tolist()
    if "action_ub" in agent_cfg.keys() and "action_ub" not in agent_cfg:
        agent_cfg.action_ub = env.action_space.high.tolist()

    return agent_cfg