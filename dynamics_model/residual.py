from omegaconf import OmegaConf, DictConfig
import hydra
from sym2real.dynamics_model.base import Ensemble
import jax.numpy as jnp
from typing import Any, Dict, Optional, Tuple
import jax
import time
import os

from sym2real.dynamics_model.utils import Normalizer
"""
Given models A and B, this module is used to fit B after a frozen A to the data.
"""
def load_config(yaml_path):
    yaml_path = f"conf/dynamics_model/{yaml_path}.yaml"
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yaml_path = os.path.join(project_root, yaml_path)
    
    return OmegaConf.load(yaml_path)

class Residual(Ensemble):
    def __init__(self, 
                 model_a, 
                 model_b, 
                 model_a_path,
                 deterministic=True,
                 in_size=1,
                 out_size=1,
                 ensemble_size=1, 
                 seed=1,
                 input_normalizer=None,
                 target_normalizer=None,
                #  normalize=False,
                 enable_spearman=False,
                 sr_maxsize=None):
        
        # a and b are *not* model instances yet — they are config nodes
        self.model_a_config = load_config(model_a)

        self.model_a_config.in_size = in_size
        self.model_a_config.out_size = out_size
        self.model_a_config.seed = seed
        if model_a == "symbolic_regression":
            self.model_a_config.sr_maxsize = sr_maxsize

        self.model_A = hydra.utils.instantiate(self.model_a_config)
        self.model_B = model_b
        self.model_A = self.model_A.load(model_a_path)
        
        # check if there is normalizer folder inside model_a_path
        normalizer_dir = os.path.join(model_a_path, "normalizers")
        self.model_A.input_normalizer = None
        self.model_A.target_normalizer = None
        if os.path.exists(normalizer_dir):
            # check if there is input_normalizer and target_normalizer folder inside normalizer_dir
            input_normalizer_dir = os.path.join(normalizer_dir, "input_normalizer")
            target_normalizer_dir = os.path.join(normalizer_dir, "output_normalizer")
            if os.path.exists(input_normalizer_dir):
                self.model_A.input_normalizer = Normalizer(in_size)
                self.model_A.input_normalizer.load(input_normalizer_dir)
            if os.path.exists(target_normalizer_dir):
                self.model_A.target_normalizer = Normalizer(out_size)
                self.model_A.target_normalizer.load(target_normalizer_dir)
        
        self.in_size = in_size
        self.out_size = out_size
        self.num_members = ensemble_size
        
        self.initial_update = False
        self.action_type = self.model_A.action_type
        self.model_type = None
        
        # Initialize normalizer for residual targets
        self.normalize = False
        self.b_is_symbolic = self.model_B.name == "SymbolicRegression"
        
        self.target_normalizer = None
        self.input_normalizer = None

        self.enable_spearman = enable_spearman
        
        self.name = "Residual"

        if self.normalize and not self.b_is_symbolic:
            self.target_normalizer = Normalizer(out_size)
            self.input_normalizer = Normalizer(in_size)
            
    def _get_model_a_output(self, X):
        """
        if self.model_A has normalizer, then we normalize the input and denormalize the output.
        """
        if self.model_A.input_normalizer:
            X = self.model_A.input_normalizer.normalize(X)
        result = self.model_A.forward(X)
        if self.model_A.target_normalizer:
            result = self.model_A.target_normalizer.denormalize(result[0])
            return result.mean(axis=0)
        return result[0].mean(axis=0) if result[0].ndim == 3 else result
        
    def update(self, model_in, optimizer=None, target=None):
        if optimizer is None:
            # symbolic model B (no optimizer)
            next_states = model_in[:, self.in_size:]

            next_states_after_A = self._get_model_a_output(model_in[:, :self.in_size])
            res_target = next_states[:, :-1] - next_states_after_A

            # # Add small noise to final dim of reward
            # key = jax.random.PRNGKey(0)
            # noise = jax.random.normal(key, shape=next_states[:, -1].shape) * 0.01
            # next_states = next_states.at[:, -1].add(noise)

            data = jnp.concatenate(( model_in[:, :self.in_size], res_target), axis=1)
            self.model_B.update(data)
            self.initial_update = True
            return

        # MLP case (optimizer provided)
        self.initial_update = True
        next_states_after_A = self._get_model_a_output(model_in)
        res_target = target - next_states_after_A

        if self.normalize and not self.b_is_symbolic:
            # Normalize inputs
            normalized_model_in = self.input_normalizer.normalize(model_in)
            # self.input_normalizer.update_stats(model_in)
            
            # Normalize residual targets
            normalized_res_target = self.target_normalizer.normalize(res_target)      
            model_in_for_B = normalized_model_in
            target_for_B = normalized_res_target
        else:
            model_in_for_B = model_in
            target_for_B = res_target
    

        return self.model_B.update(model_in=model_in_for_B, optimizer=optimizer, target=target_for_B)
    
    def forward_res_sr(self, X):
        next_states_after_A = self._get_model_a_output(X)
        
        if self.initial_update == False:
            return (next_states_after_A,)
        
        sym_res_input = jnp.concatenate((next_states_after_A, X[:, self.out_size:self.in_size]), axis=1)
        residual_pred = self.model_B.forward(X)
        
        return residual_pred + next_states_after_A
        
    def forward_res_mlp(self, X):
        next_states_after_A = self._get_model_a_output(X)
        
        # Normalize inputs if enabled
        if self.normalize and not self.b_is_symbolic:
            normalized_X = self.input_normalizer.normalize(X)
            residual_pred = self.model_B.forward(normalized_X)
        else:
            residual_pred = self.model_B.forward(X)
        
        if self.normalize and self.target_normalizer:
            if isinstance(residual_pred, tuple):
                residual_pred = list(residual_pred)
                if residual_pred[0].ndim == 3:
                    for i in range(self.model_B.num_members):
                        residual_pred[0] = residual_pred[0].at[i].set(
                            self.target_normalizer.denormalize(residual_pred[0][i])
                        )
                else:
                    residual_pred[0] = self.target_normalizer.denormalize(residual_pred[0])
                    # pass
                residual_pred = tuple(residual_pred)
            else:
                residual_pred = self.target_normalizer.denormalize(residual_pred)
                # pass

        final_next_states = list(residual_pred)
        
        if self.initial_update == False:
            for i in range(self.out_size):
                final_next_states[0] = final_next_states[0].at[i].set(next_states_after_A)
            return tuple(final_next_states)

        # Add residual to A's output
        if final_next_states[0].ndim == 1:
            final_next_states[0] = final_next_states[0] + next_states_after_A
        else:
            for i in range(self.model_B.num_members):
                for k in range(self.out_size):
                    final_next_states[0] = final_next_states[0].at[i, :, k].add(next_states_after_A[:, k])
            
        # # Normalize quaternion part of the output 
        if self.out_size == 13: # only if drone
            if final_next_states[0].ndim == 1:
                quat = final_next_states[0][3:7]
                quat_normalized = quat / jnp.linalg.norm(quat)
                final_next_states[0] = final_next_states[0].at[3:7].set(quat_normalized)
            else:
                new_array = final_next_states[0]
                for i in range(self.model_B.num_members):
                    quat = new_array[i, :, 3:7]
                    quat_normalized = quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)
                    new_array = new_array.at[i, :, 3:7].set(quat_normalized)
                final_next_states[0] = new_array

        return tuple(final_next_states)
    
    def forward(self, X):
        if self.b_is_symbolic:
            return self.forward_res_sr(X)
        else:
            return self.forward_res_mlp(X)

    def eval_score(self, model_in, target = None):
        assert model_in.ndim == 2 and target.ndim == 2
        pred_mean, _ = self.forward(model_in)
        target_repeated = jnp.tile(target, (self.num_members, 1, 1))
        # Compute MSE loss per member
        mse_loss = (pred_mean - target_repeated) ** 2  # Per member
        return mse_loss, {}
        
    def loss(self, model, model_in, target):
        pass
    
    def save(self, ckpt_dir: str):
        """Saves the model parameters and normalizers."""
        self.model_B.save(ckpt_dir)
        
        # Save normalizers if they exist
        if self.normalize and not self.b_is_symbolic:
            import os
            normalizer_dir = os.path.join(ckpt_dir, "normalizers")
            
            # Save target normalizer
            target_norm_dir = os.path.join(normalizer_dir, "target_normalizer")
            os.makedirs(target_norm_dir, exist_ok=True)
            self.target_normalizer.save(target_norm_dir)
            
            # Save input normalizer
            input_norm_dir = os.path.join(normalizer_dir, "input_normalizer")
            os.makedirs(input_norm_dir, exist_ok=True)
            self.input_normalizer.save(input_norm_dir)

    def load(self, ckpt_dir: str):
        """Loads the model parameters and normalizers."""
        self.model_B = self.model_B.load(ckpt_dir)
        
        # Load normalizers if they exist
        if self.normalize and not self.b_is_symbolic:
            import os
            normalizer_dir = os.path.join(ckpt_dir, "normalizers")
            
            # Load target normalizer
            target_norm_dir = os.path.join(normalizer_dir, "target_normalizer")
            if os.path.exists(target_norm_dir):
                self.target_normalizer.load(target_norm_dir)
            
            # Load input normalizer
            input_norm_dir = os.path.join(normalizer_dir, "input_normalizer")
            if os.path.exists(input_norm_dir):
                self.input_normalizer.load(input_norm_dir)
        
        self.initial_update = True
        return self
    
    def sample_propagation_indices(batch_size: int, model_len: int, rng_key: jax.random.PRNGKey) -> jnp.ndarray:
        pass