import jax
import jax.numpy as jnp
from jax import random
from jax.nn import softmax
import time
from sym2real.controllers.mpc.base_controller import BaseController

dtype_general='float32'

class SplineMPPIController(BaseController):
    """This is a small class that implements a sampling-based control law."""

    def __init__(self, env, horizon, dt, num_samples, model, device="gpu", seed=None, n_knots=6, spline_order=3, n_iters=5, lam=None):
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
        self.state_dim = self.model.state_dim
        self.control_dim = self.model.action_dim

        self.n_knots = n_knots
        self.spline_order = spline_order
        self.n_iters = n_iters

        assert spline_order in [1, 3], "Spline order must be 1, or 3."
        
        # Action bounds
        self.min_action_bounds = self.env.action_space.low
        self.max_action_bounds = self.env.action_space.high
        
        # Initialize solutions
        self.initial_solution = (
            (self.min_action_bounds + self.max_action_bounds) / 2
        ).astype(dtype_general)
        
        def get_unwrapped_env(env):
            while hasattr(env, 'env'):
                env = env.env
            return env

        env_core = get_unwrapped_env(self.env)
        env_name = env_core.__class__.__name__
        
        if "Car" in env_name:
            # Car-specific initialization
            self.lam = lam if lam is not None else 0.05
            self.sampling_std = jnp.array([0.2, 0.5], dtype=dtype_general)

        elif "Cf2" in env_name:
            self.lam = lam if lam is not None else 0.035
            # Drone-specific initialization
            self.initial_thrust = env_core.mass * -env_core.gravity[2]
            self.initial_solution[0] = self.initial_thrust

            action_type = model.action_type
            if action_type == "thrust_torque":
                self.sampling_std = jnp.array([self.initial_thrust * 0.25, 0.25, 0.25, 0.25], dtype=dtype_general)
            elif action_type == "attitude_rate":
                self.sampling_std = jnp.array([self.initial_thrust * 0.35, 1.0, 1.0, 1.0], dtype=dtype_general)
            elif action_type == "pwm":
                self.sampling_std = jnp.array([0.7, 0.7, 0.7, 0.7], dtype=dtype_general)
            else:
                raise ValueError(f"Unknown action_type: {action_type}")

        else:
            raise ValueError(f"Unrecognized environment type: {env_name}")


        self.previous_solution = jnp.tile(self.initial_solution, (self.horizon, 1))
        
        # JIT-compiled functions
        self.update_model(self.model)
        
    def compute_best_action(self, state, reference, key, previous_solution, n_iters=5):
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

        def _mppi_step(carry, _):
                # Generate samples
                mu, key, i = carry
                key, subkey = random.split(key)
                knots = jax.vmap(self.actions_to_knots, in_axes=(None, -1, None), out_axes=-1)(self.spline_order, mu, self.n_knots)  # (n_knots, action_dim )
                knots, key = self._sample_actions(knots, subkey, iter=i)
                knots = jnp.clip(knots, self.min_action_bounds, self.max_action_bounds) # (num_samples, n_knots, action_dim)
                
                actions = jax.vmap(jax.vmap(self.knots_to_actions, in_axes=(None, -1, None), out_axes=-1), in_axes=(None, 0, None), out_axes=0)(self.spline_order, knots, self.horizon) # (num_samples, horizon, action_dim)
                # Rollout trajectories and compute costs
                next_states = self.jit_vectorized_rollout(state, actions)
                total_cost = self.compute_cost(next_states, reference, actions)
                total_cost *= self.dt

                min_cost = jnp.min(total_cost)
                max_cost = jnp.max(total_cost)
                denom = jnp.maximum(max_cost - min_cost, 1e-8)
                exp_weights = jnp.exp(-1 / self.lam * ((total_cost - min_cost) / denom))
                mu_knots = jnp.sum(exp_weights[:, None, None] * knots, axis=0) / jnp.sum(exp_weights)
                mu_knots = jnp.clip(mu_knots, self.min_action_bounds, self.max_action_bounds)
                mu = jax.vmap(self.knots_to_actions, in_axes=(None, -1, None), out_axes=-1)(self.spline_order, mu_knots, self.horizon)  
                mu = jnp.clip(mu, self.min_action_bounds, self.max_action_bounds)
            
                return [mu, key, i+1], None

        init_scan_state = [previous_solution, key, 0]
        final_scan_state, _ = jax.lax.scan(_mppi_step, init_scan_state, None, length=n_iters)
        mu = final_scan_state[0]
        updated_solution = self._update_solution(mu)
        updated_key = final_scan_state[1]
        
        return mu[0], updated_key, updated_solution

    def _sample_actions(self, mu, key, iter=0):
        """Sample actions using normal distribution."""
        key, subkey = random.split(key)
        noise = random.normal(subkey, shape=(self.num_samples, *mu.shape))
        samples = mu[None, ...] + (self.sampling_std * noise) / (iter + 1)
        return samples, key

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
        
    def update_model(self, new_model):
        """
        Update the internal dynamics model and recompile JIT functions that depend on it.
        """
        self.model = new_model

        # Recompile all JAX functions that depend on self.model
        self.act = jax.jit(lambda *args, **kwargs: self.compute_best_action(*args, **kwargs, n_iters=self.n_iters))
        self.vectorized_rollout = jax.vmap(self.compute_rollout, in_axes=(None, 0), out_axes=0)
        self.jit_vectorized_rollout = jax.jit(self.vectorized_rollout)