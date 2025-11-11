from abc import ABC, abstractmethod
import jax
import jax.numpy as jnp
from dynamics_model.nominal_jax.base_model import BaseModel

# Class that defines the prediction model for the mushr car dynamics

class CarModelJAX(BaseModel):
    def __init__(self, dt, device):
        super().__init__(state_dim=6, # position (x, y), heading angle 
                         control_dim=2, # steering angle and acceleration
                         dt=dt, 
                         device=device)
        self._initialize_mushr_constants()
        
    @property
    def min_action_bounds(self):
        return jnp.array([-0.3, -1])

    @property
    def max_action_bounds(self):
        return jnp.array([0.3, 1])

    def cost_fn(self, states, reference):
        """
        Compute the cost for the given states and reference.

        Args:
            states (jnp.ndarray): Current states, shape (batch_size, horizon, state_dim).
            reference (jnp.ndarray): Reference states, shape (batch_size, horizon, state_dim).

        Returns:
            jnp.ndarray: Computed cost, shape (batch_size,).
        """
        pass

    def forward(self, states_inputs):
        # Extracting variables for clarity
        x, y = states_inputs[:2] # world position from vicon
        yaw = states_inputs[2]
        steering_angle = states_inputs[3]
        velocity = states_inputs[4]

        sin2beta = jnp.sin(2.0 * jnp.arctan(0.5 * jnp.tan(velocity))) + self.EPSILON
        
        deltaTheta = (steering_angle / self.wheelbase) * sin2beta * self.dt
        
        sin_val = jnp.sin(yaw)
        cos_val = jnp.cos(yaw)
        
        delta_x = ((jnp.sin(yaw + deltaTheta) - sin_val) * self.wheelbase) / sin2beta
        delta_y = ((-jnp.cos(yaw + deltaTheta) + cos_val) * self.wheelbase) / sin2beta
        
        # next state
        
        next_x = x + delta_x
        next_y = y + delta_y
        next_yaw = yaw + deltaTheta
        
        return jnp.array([next_x, next_y, next_yaw])

    def _initialize_mushr_constants(self):
        self.wheelbase = 0.29
        self.EPSILON = 1e-5
        
        self.cost2goal_w = 1.0
        self.smoothing_discount_rate = 0.04