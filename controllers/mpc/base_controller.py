import jax
import jax.numpy as jnp
from abc import ABC, abstractmethod
from interpax import Interpolator1D

from jax import random

class BaseController:
    def __init__(self, env, horizon, dt, num_samples, model, device="gpu"):
        """
        Base controller for optimization-based control.

        Args:
            horizon (int): Planning horizon.
            dt (float): Time step.
            num_samples (int): Number of samples.
            model (object): Dynamics model.
            device (str): "cpu" or "gpu".
        """
        self.horizon = horizon
        self.dt = dt
        self.num_samples = num_samples
        self.model = model
        self.device = self._set_device(device)
        
        def unwrap_env(env):
            """Recursively unwraps a Gym environment to access the base environment."""
            while hasattr(env, "env"):
                env = env.env
            return env

        # Unwrap the environment
        base_env = unwrap_env(env)

        # self.termination_fn = getattr(base_env, "compute_termination", None)
        self.cost_fn = getattr(base_env, "cost_fn", None)
        
        # JIT-compiled function
        self.act = jax.jit(self.compute_best_action)
        self.vectorized_rollout = jax.vmap(self.compute_rollout, in_axes=(None, 0), out_axes=0)
        self.jit_vectorized_rollout = jax.jit(self.vectorized_rollout)
    
    @abstractmethod
    def compute_best_action(self, 
                            state, 
                            reference, 
                            key, 
                            previous_solution):
        """To be implemented by subclasses.
        Args:
            state (jnp.array): Current state of the system.
            reference (jnp.array): Target trajectory/reference.
            key (jax.random.PRNGKey): Random key for sampling.
            previous_solution (jnp.array): Previous solution (horizon, action_dim).

        Returns:
            tuple: (action, updated_key, updated_solution)
        """
        
        raise NotImplementedError("Subclasses must implement this method.")
    
    def _set_device(self, device):
        """Set computation device."""
        if device == "gpu":
            try:
                return jax.devices("gpu")[0]
            except:
                print("GPU not available, using CPU")
        return jax.devices("cpu")[0]

    def compute_rollout(self, initial_state, actions):
        """
        Propagate states over the horizon.

        Args:
            initial_state (jnp.array): Shape (state_dim,).
            actions (jnp.array): Shape (horizon, action_dim).

        Returns:
            jnp.array: States (horizon, state_dim).
        """

        def step(state, action):
            next_state = self.model.predict(state, action)
            return next_state, next_state

        _, states = jax.lax.scan(step, initial_state, actions)
        return states

    def compute_cost(self, states, reference, actions):
        """
        Compute cost for states.

        Args:
            states (jnp.array): Shape (batch_size, horizon, state_dim).
            reference (jnp.array): Shape (state_dim, ).
            actions (jnp.array): Shape (num_samples, n_horizon, action_dim).

        Returns:
            jnp.array: Cost (num_samples,).
        """
        costs = self.cost_fn(states, reference, actions)
        costs = jnp.where(jnp.isnan(costs) | jnp.isinf(costs), 1_000_000, costs)
        return costs

    def reset(self):
        """
        Reset the initial solution and previous solution.
        """
        self.previous_solution = jnp.tile(self.initial_solution, (self.horizon, 1))
        self.key = random.PRNGKey(self.seed)  # Reset the random key
        
    def update_model(self, new_model):
        """
        Update the internal dynamics model and recompile JIT functions that depend on it.
        """
        self.model = new_model

        # Recompile all JAX functions that depend on self.model
        self.act = jax.jit(self.compute_best_action)
        self.vectorized_rollout = jax.vmap(self.compute_rollout, in_axes=(None, 0), out_axes=0)
        self.jit_vectorized_rollout = jax.jit(self.vectorized_rollout)
        
    @staticmethod
    def actions_to_knots(spline_order, actions, n_knots):
        """
        Convert a full action sequence into spline knots.
        
        Args:
            spline_order: Spline interpolation order (0, 1, or 3).
            actions: Action sequence (T x n_action).
            n_knots: Number of spline knots to extract.

        Returns:
            Reduced set of action knots.
        """
        t = jnp.linspace(0, 1, actions.shape[0])
        t_sample = jnp.linspace(0, 1, n_knots)
        if spline_order == 0:
            return actions
        elif spline_order == 1:
            spline = Interpolator1D(t, actions, method="linear")
            return spline(t_sample)
        elif spline_order == 3:
            spline = Interpolator1D(t, actions, method="cubic")
            return spline(t_sample)
        else:
            raise ValueError(f"Unknown spline order: {spline_order}")
        
    @staticmethod
    def knots_to_actions(spline_order, knots, horizon):
        """
        Convert spline knots back to a full action sequence.
        
        Args:
            spline_order: Spline interpolation order (0, 1, or 3).
            knots: Knot points (n_knots x n_action).
            horizon: Desired output sequence length.

        Returns:
            Full interpolated action sequence (horizon x n_action).
        """

        t = jnp.linspace(0, 1, knots.shape[0])
        t_sample = jnp.linspace(0, 1, horizon)
        if spline_order == 0:
            return knots
        elif spline_order == 1:
            spline = Interpolator1D(t, knots, method="linear")
            return spline(t_sample)
        elif spline_order == 3:
            spline = Interpolator1D(t, knots, method="cubic")
            return spline(t_sample)
        else:
            raise ValueError(f"Unknown spline order: {spline_order}")