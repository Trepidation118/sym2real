import numpy as np
import jax
import jax.numpy as jnp
from jax import random
from jax.nn import softmax
import time
from sym2real.controllers.mpc.base_controller import BaseController

dtype_general='float32'

class MPPIController(BaseController):
    """This is a small class that implements a sampling-based control law."""

    def __init__(self, env, horizon, dt, lam, num_samples, model, device="gpu", seed=None):
        super().__init__(env, horizon, dt, num_samples, model, device)
        """
        Args:
            horizon (int): How much to look into the future for optimizing the gains.
            dt (float): Desired sampling time.
            num_samples (int): Number of samples to use for each step.
            model (object): Dynamics model.
        """
        self.model = model
        self.env = env
        self.seed = seed if seed is not None else 0  # Default seed
        # Initialize random key
        self.key = random.PRNGKey(self.seed)

        # Controller-specific parameters
        self.lam = 0.05
        self.state_dim = self.model.state_dim
        self.control_dim = self.model.action_dim
        
        # Action bounds
        self.min_action_bounds = self.env.action_space.low
        self.max_action_bounds = self.env.action_space.high
        
        # Initialize solutions
        self.initial_solution = (
            (self.min_action_bounds + self.max_action_bounds) / 2
        ).astype(dtype_general)
        
        ################## Initial solution set to be same as DATT ##################
        
        def get_unwrapped_env(env):
            while hasattr(env, 'env'):
                env = env.env
            return env

        env_core = get_unwrapped_env(self.env)
        env_name = env_core.__class__.__name__
        
        if "Car" in env_name:
            # Car-specific initialization
            self.sampling_std = jnp.array([0.2, 0.2], dtype=dtype_general)

        elif "Cf2" in env_name:
            # Drone-specific initialization
            self.initial_thrust = env_core.mass * -env_core.gravity[2]
            self.initial_solution[0] = self.initial_thrust

            action_type = model.model.action_type
            if action_type == "thrust_torque":
                self.sampling_std = jnp.array([self.initial_thrust * 0.25, 0.25, 0.25, 0.25], dtype=dtype_general)
            elif action_type == "attitude_rate":
                self.sampling_std = jnp.array([self.initial_thrust * 0.25, 1.0, 1.0, 1.0], dtype=dtype_general)
            elif action_type == "pwm":
                self.sampling_std = jnp.array([0.7, 0.7, 0.7, 0.7], dtype=dtype_general)
            else:
                raise ValueError(f"Unknown action_type: {action_type}")

        else:
            raise ValueError(f"Unrecognized environment type: {env_name}")


        self.previous_solution = jnp.tile(self.initial_solution, (self.horizon, 1))
        
        # JIT-compiled functions
        self.act = jax.jit(self.compute_best_action)
        self.vectorized_rollout = jax.vmap(self.compute_rollout, in_axes=(None, 0), out_axes=0)
        self.jit_vectorized_rollout = jax.jit(self.vectorized_rollout)
        
    def compute_best_action(self, state, reference, key, previous_solution):
        """
        Compute the best action using the Cross-Entropy Method (CEM).

        Args:
            state (jnp.array): Current state of the system.
            reference (jnp.array): Target trajectory/reference.
            key (jax.random.PRNGKey): Random key for sampling.
            previous_solution (jnp.array): Previous solution (horizon, action_dim).

        Returns:
            tuple: (action, updated_key, updated_solution)
        """
        # Generate samples
        mu = previous_solution
        actions, key = self._sample_actions(mu, key)
        
        
        # Rollout trajectories and compute costs
        next_states = self.jit_vectorized_rollout(state, actions)
        costs = self.compute_cost(next_states, reference, actions)
        costs *= self.dt
        
        best_cost = jnp.min(costs)
        costs -= best_cost
        
        # Compute weights using the numerically stable softmax
        Weight = softmax(-costs / self.lam, axis=0)  # Shape: (num_samples,)
        
        best_action = jnp.sum(actions * Weight[:, None, None], axis=0)  # Shape: (horizon, action_dim)
        updated_solution = self._update_solution(best_action)
    
        return best_action[0], key, updated_solution

    def _sample_actions(self, mu, key):
        """Sample actions using normal distribution."""
        key, subkey = random.split(key)
        noise = random.normal(subkey, shape=(self.num_samples, *mu.shape))
        samples = mu[None, ...] + self.sampling_std * noise
        return samples, key

    def _select_elites(self, actions, costs):
        """Select the top elite actions based on costs."""
        _, top_indices = jax.lax.top_k(-costs, self.num_elites)  # Negative costs for minimization
        return actions[top_indices]

    def _update_solution(self, best_action):
        """Update the solution by rolling and replacing the last action."""
        updated_solution = jnp.roll(best_action, shift=-1, axis=0)
        # return updated_solution
        return updated_solution.at[-1, :].set(self.initial_solution)
    
    def reset(self):
        """
        Reset the initial solution and previous solution.
        """
        self.previous_solution = jnp.tile(self.initial_solution, (self.horizon, 1))
        self.key = random.PRNGKey(self.seed)  # Reset the random key
