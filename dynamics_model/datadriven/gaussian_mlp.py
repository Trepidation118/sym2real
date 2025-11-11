import jax
import jax.numpy as jnp
from flax import nnx
from typing import Optional, Sequence, List, Any, Dict, Tuple
import optax
from sym2real.dynamics_model.base import Ensemble
from pathlib import Path
import os

import cloudpickle
import IPython; e = IPython.embed

class EnsembleLinearLayer(nnx.Module):
    def __init__(self, 
                 num_members: int, 
                 in_size: int, 
                 out_size: int, 
                 bias: bool = False,
                 key = jax.random.PRNGKey(0),
                 ):
        self.num_members = num_members
        self.in_size = in_size
        self.out_size = out_size
        
        # We do random init by splitting "key" once here
        key, wkey = jax.random.split(key, 2)

        # Initialize weight
        stddev = 1 / (2 * jnp.sqrt(200))
        initializer = jax.nn.initializers.truncated_normal(stddev=stddev)
        self.weight = nnx.Param(
            initializer(wkey, (self.num_members, self.in_size, self.out_size))
        )

        if bias:
            # Another split if you want a separate distribution
            key, bkey = jax.random.split(key, 2)
            self.bias = nnx.Param(
                jax.random.uniform(bkey, (self.num_members, 1, self.out_size))
            )
            self.use_bias = True
        else:
            self.use_bias = False

        self.elite_models: Optional[List[int]] = None
        self.use_only_elite = False

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        if self.use_only_elite:
            xw = x @ self.weight[self.elite_models, ...]
            if self.use_bias:
                return xw + self.bias[self.elite_models, ...]
            return xw
        else:
            xw = x @ self.weight
            if self.use_bias:
                return xw + self.bias
            return xw

    def set_elite(self, elite_models: Sequence[int]):
        """Set the elite models to use."""
        self.elite_models = list(elite_models)

    def toggle_use_only_elite(self):
        """Toggle whether to use only elite models."""
        self.use_only_elite = not self.use_only_elite

    def __repr__(self) -> str:
        """Extra representation of the layer."""
        return (
            f"EnsembleLinearLayer(num_members={self.num_members}, "
            f"in_size={self.in_size}, out_size={self.out_size}, "
            f"bias={self.use_bias})"
        )
        
class GaussianMLP(Ensemble):
    def __init__(self, 
                 action_type: str,
                 in_size: int, 
                 out_size: int, 
                 num_layers: int = 4,
                 hid_size: int = 200,
                 deterministic: bool = True,
                 activation_fn: Any = nnx.relu,
                 ensemble_size: int = 1,
                 propagation_method: Optional[str] = None,
                 seed: int = 1,
                 ):
      
        self.in_size = in_size
        self.out_size = out_size
        self.num_layers = num_layers
        self.hid_size = hid_size
        self.action_type = action_type  
        self.model_type = "None"
        self.name = "GaussianMLP"
        
        self.seed = seed
    
        super().__init__(num_members=ensemble_size,
                         propagation_method=propagation_method,
                         deterministic=deterministic,
        )
        
        # Generate keys on-demand during layer creation
        def create_activation():
          return activation_fn

        def create_linear_layer(in_size, out_size, layer_idx):
          layer_key = jax.random.PRNGKey(seed + layer_idx)
          return EnsembleLinearLayer(ensemble_size, in_size, out_size, bias=False, key=layer_key)
        
        hidden_layers = [
          nnx.Sequential(
            create_linear_layer(in_size, hid_size, 0),
            create_activation(),
          )
        ]
        
        for i in range(num_layers - 1):
          hidden_layers.append(
            nnx.Sequential(
              create_linear_layer(hid_size, hid_size, i + 1),
              create_activation(),
            )
          )
          
        self.hidden_layers = nnx.Sequential(*hidden_layers)
        
        if deterministic:
            self.mean_and_logvar = create_linear_layer(hid_size, out_size, num_layers)
        else:
            self.mean_and_logvar = create_linear_layer(hid_size, out_size * 2, num_layers)
            self.min_logvar = nnx.Param(
                -10 * jnp.ones((1, out_size))
            )
            self.max_logvar = nnx.Param(
                0.5 * jnp.ones((1, out_size))
            )
                    
    def __call__(self, x):
        x = self.hidden_layers(x)
        mean_and_logvar = self.mean_and_logvar(x)
        return mean_and_logvar, None
    
    def _default_forward(self, x):
        
        x = self.hidden_layers(x)
        mean_and_logvar = self.mean_and_logvar(x)
        if self.deterministic:
            return mean_and_logvar, None
        else:
            mean = mean_and_logvar[..., : self.out_size]
            logvar = mean_and_logvar[..., self.out_size:]
            logvar = self.max_logvar - jax.nn.softplus(self.max_logvar - logvar)
            logvar = self.min_logvar + jax.nn.softplus(logvar - self.min_logvar)
            return mean, logvar
        
    def _forward_from_indices(
        self, x: jnp.ndarray, model_indices: jnp.ndarray
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        _, batch_size, _ = x.shape
        shuffled_x = x[:, model_indices, :]  # (1, batch_size, D)
        shuffled_x = shuffled_x.reshape(self.num_members, batch_size // self.num_members, -1) # (E, B/E, D)
        
        mean, logvar = self._default_forward(shuffled_x)
        
        
        mean = mean.reshape(batch_size, -1)
            
        inv_indices = jnp.argsort(model_indices)
        mean = mean[inv_indices]
        
        if logvar is not None:
            logvar = logvar.reshape(batch_size, -1)
            logvar = logvar[inv_indices]

        return mean, logvar


    def forward(self, x, propagation_indices = None, use_propagation: bool = True):
        if x.ndim == 1:
            x = x[None, ...] # Add batch dimension to be same as num models 
        if use_propagation:
            return self._forward_ensemble(
                x, propagation_indices=propagation_indices
            )
        else:
          return self._default_forward(x)
            
    def _forward_ensemble(
        self,
        x: jnp.ndarray,
        propagation_indices: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        """Applies ensemble propagation (random, fixed, or expectation) on the batch."""
        
        if self.propagation_method is None:
            return self._default_forward(x)

        assert x.ndim == 2
        model_len = self.num_members
        
        if x.shape[0] % model_len != 0:
            raise ValueError(
                f"GaussianMLP ensemble requires batch size to be a multiple of the "
                f"number of models. Current batch size is {x.shape[0]} for "
                f"{model_len} models."
            )
    
        # Expand dims to simulate ensemble batch
        x = jnp.expand_dims(x, axis=0)  # [1, B, D]

        if self.propagation_method == "random_model":
            # Sample random model indices for each sample
            model_indices = jax.random.permutation(jax.random.PRNGKey(self.seed), x.shape[1])
            return self._forward_from_indices(x, model_indices)

        elif self.propagation_method == "fixed_model":
            if propagation_indices is None:
                raise ValueError("`propagation_indices` must be provided for fixed_model propagation.")
            return self._forward_from_indices(x, propagation_indices)

        elif self.propagation_method == "expectation":
            mean, logvar = self._default_forward(x)
            return mean, logvar

        raise ValueError(f"Invalid propagation method {self.propagation_method}.")


    def save(self, ckpt_dir: str):
        path = f'{Path(ckpt_dir)}/model.pkl'
        with open(path, 'wb') as f:
            cloudpickle.dump(self, f)

    def load(self, ckpt_dir: str):
        """Load model parameters from a file."""
        path = f'{Path(ckpt_dir)}/model.pkl'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at {path}")
        
        try:
            with open(path, 'rb') as f:
                model = cloudpickle.load(f)
            return model
        except AttributeError as e:
            if "'ObjectState' object has no attribute '_is_setup'" in str(e):
                print(f"Warning: Loading model from {ckpt_dir} failed due to version incompatibility.")
                print("This model was saved with a different version of the codebase.")
                print("Please retrain the model or use a compatible version.")
                raise RuntimeError(f"Cannot load model from {ckpt_dir}: version incompatibility") from e
            else:
                raise
    
    def sample_propagation_indices(self, batch_size: int, rng: jax.random.PRNGKey) -> jnp.ndarray:
        """Samples propagation indices for random model propagation."""
        model_len = self.num_members
        if batch_size % model_len != 0:
            raise ValueError(
                "Batch size must be a multiple of the ensemble size for propagation."
            )
        indices = jax.random.randint(rng, shape=(batch_size,), minval=0, maxval=model_len)
        return indices
      
    def eval_score(self, model_in, target=None):
        assert model_in.ndim == 2 and target is not None and target.ndim == 2
        # import IPython; IPython.embed(); exit()
        pred_mean, _ = self.forward(model_in)
        target_repeated = jnp.tile(target, (self.num_members, 1, 1))
        # Compute MSE loss per member
        mse_loss = (pred_mean - target_repeated) ** 2  # Per member
        return mse_loss, {}
        
    def _mse_loss(self, model, model_in, target):
        pred_mean, _ = model.forward(model_in, use_propagation=False)
        if target.shape[0] != self.num_members:
            target = jnp.tile(target, (self.num_members, 1, 1))

        squared_error = (pred_mean - target) ** 2
        zero_reg = (pred_mean ** 2).sum(axis=(1, 2)).sum()

        total_loss = squared_error.sum(axis=(1, 2)).sum() 
        # + 0.1 *zero_reg
        return total_loss
    
    def _nll_loss(self, model, model_in, target):
        assert model_in.ndim == target.ndim
        pred_mean, pred_logvar = model.forward(model_in, use_propagation=False)
        if target.shape[0] != self.num_members:
            target = jnp.tile(target, (self.num_members, 1, 1))
        nll = (
            gaussian_nll(pred_mean, pred_logvar, target, reduce=False)
            .mean(axis=(1, 2))
            .sum()
        )
        nll += 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
        return nll
    
    def loss(self, model, model_in, target):
        if self.deterministic:
            return self._mse_loss(model, model_in, target), {}
        else:
            return self._nll_loss(model, model_in, target), {}
        
    def multi_step_loss(self, model, model_in, target):
        obs_dim = 6
        act_dim = 2
        horizon = 3
        num_members = self.num_members
        max_j = model_in.shape[0] - horizon

        def body_j(j, carry):
            total_loss, _ = carry
            state = jax.lax.dynamic_slice(model_in, (j, 0), (1, obs_dim))

            def body_i(i, state_loss):
                state, loss = state_loss
                action = jax.lax.dynamic_slice(model_in, (j, obs_dim), (1, act_dim))
                sa = jnp.concatenate([state, action], axis=1)
                pred_mean, _ = model.forward(sa)
                eachtarget = jax.lax.dynamic_slice(target, (j, 0), (1, obs_dim))
                eachtarget = jnp.tile(eachtarget, (num_members, 1, 1))
                step_loss = ((pred_mean - eachtarget) ** 2).sum()
                new_state = pred_mean.mean(axis=0)
                return new_state, loss + step_loss

            init_state = state
            _, inner_loss = jax.lax.fori_loop(0, horizon, body_i, (init_state, 0.0))
            return total_loss + inner_loss, None

        total_loss, _ = jax.lax.fori_loop(0, max_j, body_j, (0.0, None))
        return total_loss, {}
                    
    @nnx.jit
    def multi_step_loss_update(
        self,
        optimizer,
        model_in: jnp.ndarray,
        target: jnp.ndarray,
    ) -> Tuple[Dict[str, Any], optax.OptState, float, Dict[str, Any]]:
        """Update model parameters."""
        def loss_fn(model):
            loss, meta = self.multi_step_loss(model, model_in, target)
            return loss
        loss, grads = nnx.value_and_grad(loss_fn)(self)
        optimizer.update(grads)  # In place updates.
        return loss
    
    @nnx.jit
    def update(
        self,
        optimizer,
        model_in: jnp.ndarray,
        target: jnp.ndarray,
    ) -> Tuple[Dict[str, Any], optax.OptState, float, Dict[str, Any]]:
        """Update model parameters."""
        def loss_fn(model):
            model_loss, meta = self.loss(model, model_in, target)
            return model_loss
        loss, grads = nnx.value_and_grad(loss_fn)(self)
        optimizer.update(grads)  # In place updates.
        return loss
    
def gaussian_nll(
    pred_mean: jnp.ndarray,
    pred_logvar: jnp.ndarray,
    target: jnp.ndarray,
    reduce: bool = True,
) -> jnp.ndarray:
    """
    Negative log-likelihood for Gaussian distribution in JAX.

    Args:
        pred_mean (jnp.ndarray): Predicted mean.
        pred_logvar (jnp.ndarray): Predicted log variance.
        target (jnp.ndarray): Target values.
        reduce (bool): If True, reduce the loss to a scalar by summing and averaging.

    Returns:
        jnp.ndarray: Negative log-likelihood loss.
    """
    # Compute squared error
    l2 = jnp.square(pred_mean - target)
    
    # Compute inverse variance and loss components
    inv_var = jnp.exp(-pred_logvar)
    losses = l2 * inv_var + pred_logvar
    
    if reduce:
        # Reduce the losses by summing over the last axis and taking the mean
        return jnp.mean(jnp.sum(losses, axis=1))
    return losses

if __name__ == "__main__":
    # Example usage
    in_size = 4
    out_size = 2

    model = GaussianMLP(
        action_type="continuous",
        in_size=in_size,
        out_size=out_size,
        ensemble_size=7,
        # deterministic=True
    )

    # Input batch of size 4
    batch_size=14
    # random input

    key = jax.random.PRNGKey(0)

    # Create a random array with values between 0 and 1
    x = jax.random.uniform(key, shape=(in_size,))

    # Perform the forward pass
    import time
    mean, logvar = model.forward(x)
    print(mean.shape);  # Output shape: (5, 4, 3)

    for i in range(100):
        start = time.time()
        y, _ = model(x)
        end = time.time()
        print(end - start)

    nnx.display(model)

    # Optimizer and TrainState Setup
    tx = optax.adam(learning_rate=0.001)
    optimizer = nnx.Optimizer(model, tx)

    # Dummy Data
    key_x, key_y = jax.random.split(jax.random.PRNGKey(0))
    x_train = jax.random.uniform(key_x, shape=(batch_size, in_size), minval=-1.0, maxval=1.0)
    y_train = jax.random.normal(key_y, shape=(batch_size, out_size))  # Standard normal distribution

    # Training Loop
    for epoch in range(100):
        loss = model.update(
            model_in=x_train,
            target=y_train,
            optimizer=optimizer,
        )
        print(f"Epoch {epoch + 1}, Loss: {loss:.4f}")
        
    # Evaluation
    score, _ = model.eval_score(x_train, y_train)
    print(f"Score: {score}")
    import IPython; IPython.embed(); exit()

    # save
    model.save("./")
    
    # load
    model = model.load("./")
    
    
    # forward time
    for i in range(100):
        start = time.time()
        y, _ = model(x)
        end = time.time()
        print(end - start)
    import IPython; IPython.embed(); exit()