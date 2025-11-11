import pathlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from sym2real.dynamics_model.base import Ensemble, Model
from sym2real.dynamics_model.utils import Normalizer


class OneDTransitionRewardModel(Model):
    """Wrapper class for 1-D dynamics models in JAX."""

    def __init__(
        self,
        model: Model,
        normalize: bool = False,
        normalize_double_precision: bool = False,
        obs_process_fn: Optional[Callable] = None,
        num_elites: Optional[int] = None,
    ):
        super().__init__()
        self.model = model
        self.obs_process_fn = obs_process_fn
        self.num_elites = num_elites
        
        self.action_dim = self.model.in_size - self.model.out_size
        self.state_dim = self.model.in_size - self.action_dim
        self.action_type = self.model.action_type

        self.input_normalizer = None
        self.output_normalizer = None
        if normalize:
            self.model.normalize = True
            dtype = jnp.float64 if normalize_double_precision else jnp.float32
            self.input_normalizer = Normalizer(model.in_size, dtype=dtype)
            self.output_normalizer = Normalizer(model.out_size, dtype=dtype)
            
            if self.model.name == "Residual":
                self.model.normalize = True
                self.model.input_normalizer = self.input_normalizer

        if not num_elites and isinstance(model, Ensemble):
            self.num_elites = model.num_members

    def _get_model_input(self, obs: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        if self.obs_process_fn:
            obs = self.obs_process_fn(obs)
        model_in = jnp.concatenate([obs, action], axis=-1)
        if self.input_normalizer and not self.model.name == "Residual":
            model_in = self.input_normalizer.normalize(model_in)
        return model_in
    
    def update(
        self,
        batch,
        optimizer,
        target = None,
    ):
        """Updates the model given a batch of transitions and an optimizer.

        Args:
            batch (transition batch): a batch of transition to train the model.
            optimizer (torch optimizer): the optimizer to use to update the model.

        Returns:
            (tensor and optional dict): as returned by `model.loss().`
        """
        assert target is None
        model_in, target = self._process_batch(batch)
        return self.model.update(model_in=model_in, 
                                 optimizer=optimizer, 
                                 target=target)

    def update_normalizer(self, batch: Dict[str, jnp.ndarray]):
        """Updates the normalizer statistics using a batch of data."""
        if self.input_normalizer is None:
            return
        obs, action = batch.obs, batch.action
        model_in = jnp.concatenate([obs, action], axis=-1)
        self.input_normalizer.update_stats(model_in)
        
        # Update output normalizer statistics
        if self.output_normalizer:
            next_obs = batch.next_obs
            actual_next_obs = next_obs
                
            # calculate the residual
            if self.model.name == "Residual":
                residual = actual_next_obs - self.model._get_model_a_output(model_in)[0]
            else:
                residual = actual_next_obs
            self.output_normalizer.update_stats(residual)

    def forward(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """Forward pass through the model."""
        # if inputs is 1 dim, expand it to 2 dim

        if inputs.ndim == 1:
            inputs = jnp.expand_dims(inputs, axis=0)
        mlp_mean = self.model.forward(inputs)

        if mlp_mean[0].ndim == 2:
            next_obs = jnp.mean(mlp_mean[0], axis=(0))
        elif mlp_mean[0].ndim == 3:
            next_obs = jnp.mean(mlp_mean[0], axis=(0, 1))
        else:
            next_obs = mlp_mean[0]
            
        return next_obs

    def loss(self, batch: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        """Computes the model loss over a batch of transitions."""
        model_in, target = self._process_batch(batch)
        return self.model.loss(model_in, target)

    def eval_score(
        self, batch: Dict[str, jnp.ndarray]
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        """Evaluates the model score over a batch of transitions."""
        model_in, target = self._process_batch(batch)
        return self.model.eval_score(model_in, target)

    def _process_batch(
        self, batch: Dict[str, jnp.ndarray]
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        obs, action, next_obs, reward = (
            batch.obs,
            batch.action,
            batch.next_obs,
            batch.reward,
        )
        target_obs = next_obs

        model_in = self._get_model_input(obs, action)
        target = target_obs
            
        if self.output_normalizer and not self.model.name == "Residual":
            target = self.output_normalizer.normalize(target)
            
        return model_in, target
    
    def get_output_and_targets(
        self, batch: Dict[str, jnp.ndarray]
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Returns the model output and the target tensors given a batch of transitions.

        This method constructs input and targets from the information in the batch,
        then calls `self.model.forward()` on them and returns the value.
        No gradient information will be kept.

        Args:
            batch (transition batch): a batch of transition to train the model.

        Returns:
            (tuple(tensor), tensor): the model outputs and the target for this batch.
        """
        model_in, target = self._process_batch(batch)
        output = self.model.forward(model_in)
        return output, target

    def predict(self, obs: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        """Predict the next observation and rewards."""
        model_in = self._get_model_input(obs, action)
        # preds = self.model.forward(model_in)[0].mean(axis=0)
        preds = self.forward(model_in)
        next_obs = preds
            
        # Denormalize the output if output normalizer exists
        if self.output_normalizer and not self.model.name == "Residual":
            next_obs = self.output_normalizer.denormalize(next_obs)[0]
            
        return next_obs

    def sample(
        self, act: jnp.ndarray, model_state: Dict[str, jnp.ndarray], deterministic: bool
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray], Optional[jnp.ndarray], Dict]:
        """Samples the next observation and reward."""
        obs = model_state["obs"]
        next_obs, rewards = self.predict(obs, act)
        next_model_state = {"obs": next_obs}
        return next_obs, rewards, None, next_model_state

    def reset(self, obs: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Resets the model state."""
        return {"obs": obs}

    def save(self, save_dir: Union[str, pathlib.Path],
             params=None):
        if params is None:
            self.model.save(save_dir)
        else:
            self.model.save(params, save_dir)
        
        # Save normalizers if they exist
        if self.input_normalizer or self.output_normalizer:
            import os
            normalizer_dir = os.path.join(save_dir, "normalizers")
            
            # Save input normalizer
            if self.input_normalizer:
                input_norm_dir = os.path.join(normalizer_dir, "input_normalizer")
                os.makedirs(input_norm_dir, exist_ok=True)
                self.input_normalizer.save(input_norm_dir)
            
            # Save output normalizer
            if self.output_normalizer:
                output_norm_dir = os.path.join(normalizer_dir, "output_normalizer")
                os.makedirs(output_norm_dir, exist_ok=True)
                self.output_normalizer.save(output_norm_dir)

    def load(self, load_dir: Union[str, pathlib.Path]):
        self.model = self.model.load(load_dir)
        
        # Load normalizers if they exist
        if self.input_normalizer or self.output_normalizer:
            import os
            normalizer_dir = os.path.join(load_dir, "normalizers")
            
            # Load input normalizer
            if self.input_normalizer:
                input_norm_dir = os.path.join(normalizer_dir, "input_normalizer")
                if os.path.exists(input_norm_dir):
                    self.input_normalizer.load(input_norm_dir)
            
            # Load output normalizer
            if self.output_normalizer:
                output_norm_dir = os.path.join(normalizer_dir, "output_normalizer")
                if os.path.exists(output_norm_dir):
                    self.output_normalizer.load(output_norm_dir)

    def __len__(self):
        return len(self.model)