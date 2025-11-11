from abc import ABC, abstractmethod
import jax
import jax.numpy as jnp


class BaseModel(ABC):
    def __init__(self, state_dim, control_dim, dt, device="gpu"):
        """
        Abstract base class for robot dynamics models.

        Args:
            state_dim (int): Dimension of the state space.
            control_dim (int): Dimension of the control/input space.
            dt (float): Time step for integration.
            device (str): Device for computation ("cpu" or "gpu").
        """
        
        self.state_dim = state_dim
        self.control_dim = self.action_dim = control_dim
        self.dt = dt
        self.device = self._set_device(device)
        
    @property
    @abstractmethod
    def min_action_bounds(self):
        """
        Abstract property for minimum action bounds.

        Returns:
            jnp.ndarray: Minimum action bounds for the robot.
        """
        raise NotImplementedError("min_action_bounds property must be implemented in subclass.")
    
    @property
    @abstractmethod
    def max_action_bounds(self):
        """
        Abstract property for maximum action bounds.

        Returns:
            jnp.ndarray: Maximum action bounds for the robot.
        """
        raise NotImplementedError("max_action_bounds property must be implemented in subclass.")

    @abstractmethod
    def forward(self, states_inputs):
        """
        Compute the next state using forward dynamics.

        Args:
            states (jnp.ndarray): Current states, shape (state_dim,).
            inputs (jnp.ndarray): Control inputs, shape (control_dim,).

        Returns:
            jnp.ndarray: Next state, shape (state_dim,).
        """
        
        raise NotImplementedError("Subclasses must implement this method.")
    
    def _set_device(self, device):
        """Set computation device."""
        
        if device == "gpu":
            try:
                return jax.devices('gpu')[0]
            except:
                print("GPU not available, using CPU")
        return jax.devices('cpu')[0]
