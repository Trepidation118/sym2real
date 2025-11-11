

import jax
import jax.numpy as jnp
from jax import random
from jax import debug
from sym2real.controllers.mpc.base_controller import BaseController
from scipy.interpolate import CubicSpline

dtype_general='float32'

class CEMController(BaseController):
    def __init__(self, env, horizon, dt, num_samples, model, device="gpu", alpha=0.01, params=None, seed=None):
        super().__init__(env, horizon, dt, num_samples, model, device)
        
        self.env = env
        self.model = model
        self.alpha = alpha
        self.params = params
        self.seed = seed if seed is not None else 0  # Default seed
        # Initialize random key
        self.key = random.PRNGKey(self.seed)
        
        # Controller-specific parameters
        self.num_elites = int(jnp.minimum(10, self.num_samples * self.alpha))
        self.state_dim = self.model.state_dim
        self.control_dim = self.model.action_dim
        
        # Action bounds
        self.min_action_bounds = self.env.action_space.low
        self.max_action_bounds = self.env.action_space.high
        
        # Initialize solutions
        self.initial_solution = (
            (self.min_action_bounds + self.max_action_bounds) / 2
        ).astype(dtype_general)

        self.previous_solution = jnp.tile(self.initial_solution, (self.horizon, 1))
        
        self.n_knots = 5  # Number of knots for cubic spline interpolation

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
        dispersion = ((self.max_action_bounds - self.min_action_bounds) ** 2) / 16
        actions, self.key = self._sample_actions(mu, dispersion, self.key)

        # Rollout trajectories and compute costs
        next_states = self.jit_vectorized_rollout(state, actions)
        costs = self.compute_cost(next_states, reference, actions)

        # Select elite actions
        elite_actions, elite_costs = self._select_elites(actions, costs)

        # Update best action and solution
        best_action = jnp.mean(elite_actions, axis=0)
        best_cost = jnp.mean(elite_costs)  # Average cost of the elite actions
        updated_solution = self._update_solution(best_action)

        return best_action[0], key, updated_solution

    def _sample_actions(self, mu, dispersion, key):
        """Sample actions using truncated normal distribution."""
        lb_dist = mu - self.min_action_bounds
        ub_dist = self.max_action_bounds - mu
        mv = jnp.minimum(jnp.square(lb_dist / 2), jnp.square(ub_dist / 2))
        constrained_var = jnp.minimum(dispersion, mv)
        # Split the random key for sampling
        key, subkey = random.split(key)
        self.key = key  # Update the controller's key for reproducibility
        population = jax.random.truncated_normal(
            subkey, lower=-2.0, upper=2.0, shape=(self.num_samples, self.horizon, self.control_dim)
        )
        return population * jnp.sqrt(constrained_var) + mu, key

    def _select_elites(self, actions, costs):
        """Select the top elite actions based on costs."""
        _, top_indices = jax.lax.top_k(-costs, self.num_elites)  # Negative costs for minimization
        return actions[top_indices], costs[top_indices]

    def _update_solution(self, best_action):
        """Update the solution by rolling and replacing the last action."""
        updated_solution = jnp.roll(best_action, shift=-1, axis=0)
        return updated_solution.at[-1, :].set(self.initial_solution)

    def _sample_cubic_actions(self, mu, dispersion, key):
        pass