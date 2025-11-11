import abc
import jax
import jax.numpy as jnp
import optax
from typing import Any, Dict, Optional, Sequence, Tuple, Union
from flax import nnx
import numpy as np

# Force single GPU usage before any JAX imports
import os
if "XLA_PYTHON_CLIENT_DEVICE_COUNT" not in os.environ:
    os.environ["XLA_PYTHON_CLIENT_DEVICE_COUNT"] = "1"

class Model(nnx.Module, abc.ABC):
    """Base abstract class for all dynamics models in JAX."""

    def __init__(self):
        super().__init__()

    # @abc.abstractmethod
    def forward(self, x: jnp.ndarray, *args, **kwargs) -> Tuple[jnp.ndarray, ...]:
        """Computes the output of the dynamics model."""
        pass

    @abc.abstractmethod
    def loss(
        self,
        model_in: jnp.ndarray,
        target: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        """Computes a loss tensor for backpropagation."""
        pass
    
    @abc.abstractmethod
    def update(
        self,
        model_in: jnp.ndarray,
        target: Optional[jnp.ndarray],
        optimizer: Optional[optax.GradientTransformation],
    ) -> Tuple[Any, Optional[optax.OptState], float, Dict[str, Any]]:
        pass

    
    @abc.abstractmethod
    def eval_score(
        self, model_in: jnp.ndarray, target: Optional[jnp.ndarray] = None
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        """Computes an evaluation score for the model."""
        pass
    
    @abc.abstractmethod
    def save(self, path: str):
        """Saves the model parameters."""
        pass

    @abc.abstractmethod
    def load(self, path: str) -> Dict[str, Any]:
        """Loads the model parameters."""
        pass

    def sample(
        self,
        act: jnp.ndarray,
        model_state: Dict[str, jnp.ndarray],
        deterministic: bool = False,
        rng: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray], Optional[Dict[str, jnp.ndarray]]]:
        """Samples transitions using the model."""
        pass
    
    def __len__(self):
        return 1


class Ensemble(Model):
    """Base abstract class for ensembles of dynamics models."""

    def __init__(
        self,
        num_members: int,
        propagation_method: Optional[str] = None,
        deterministic: bool = False,
    ):
        super().__init__()
        self.num_members = num_members
        self.propagation_method = propagation_method
        self.deterministic = deterministic

    @abc.abstractmethod
    def sample_propagation_indices(
        self, batch_size: int, rng: jax.random.PRNGKey
    ) -> jnp.ndarray:
        """Samples propagation indices."""
        pass

    def reset_1d(
        self, obs: jnp.ndarray, rng: Optional[jax.random.PRNGKey] = None
    ) -> Dict[str, jnp.ndarray]:
        """Initializes the model for simulation."""
        assert rng is not None
        if self.propagation_method == "fixed_model":
            propagation_indices = self.sample_propagation_indices(obs.shape[0], rng)
        else:
            propagation_indices = None
        return {"obs": obs, "propagation_indices": propagation_indices}
    
    def __len__(self):
        return self.num_members

    def sample_1d(
        self,
        model_input: jnp.ndarray,
        model_state: Dict[str, jnp.ndarray],
        deterministic: bool = False,
        rng: Optional[jax.random.PRNGKey] = None,
    ) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        """Samples predictions."""
        if deterministic or self.deterministic:
            return (
                self.forward(
                    model_input,
                    propagation_indices=model_state.get("propagation_indices"),
                )[0],
                model_state,
            )
        assert rng is not None
        means, logvars = self.forward(
            model_input, propagation_indices=model_state.get("propagation_indices")
        )
        stds = jnp.sqrt(jnp.exp(logvars))
        sampled = means + stds * jax.random.normal(rng, means.shape)
        return sampled, model_state
