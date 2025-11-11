import os
import numpy as np
import pathlib
from typing import Tuple, Optional, Union
import jax
import jax.numpy as jnp
import time

# Configure Julia threading to prevent deadlocks
os.environ["JULIA_NUM_THREADS"] = "1"
os.environ["JULIA_THREADS"] = "1"

from pysr import PySRRegressor

from sym2real.dynamics_model.base import Ensemble

# Cache for lazy-loaded functions
_preprocess_functions = {}

def _get_preprocess_function(name):
    """Lazy load and cache preprocess functions."""
    if name not in _preprocess_functions:
        from sym2real.util.model_utils import (
            preprocess_nominal_eqns_pwm,
            preprocess_nominal_eqns_thrust_torque,
            preprocess_nominal_eqns_attitude_rate,
            preprocess_nominal_eqns_attitude_rate_1d,
            preprocess_nominal_eqns_thrust_torque_1d,
            preprocess_nominal_eqns_pwm_1d,
        )
        _preprocess_functions.update({
            'pwm': preprocess_nominal_eqns_pwm,
            'thrust_torque': preprocess_nominal_eqns_thrust_torque,
            'attitude_rate': preprocess_nominal_eqns_attitude_rate,
            'pwm_1d': preprocess_nominal_eqns_pwm_1d,
            'thrust_torque_1d': preprocess_nominal_eqns_thrust_torque_1d,
            'attitude_rate_1d': preprocess_nominal_eqns_attitude_rate_1d,
        })
    return _preprocess_functions[name]

import IPython; e = IPython.embed;

class SRDynamicsModel(Ensemble):
    def __init__(self, 
                 model_type: str,
                 action_type: str,
                 deterministic=True,
                 in_size: int =1,
                 out_size: int =1,
                 equation_file="./dynamics_model/curr",
                 ensemble_size=1,
                 seed: int =1,
                 sr_maxsize: int = 35,
                 ):
        super().__init__(ensemble_size, 
                         propagation_method=None, 
                         deterministic=True)
        
        if os.path.exists(equation_file) is False:
            os.makedirs(equation_file)

        self.in_size = in_size
        self.out_size = out_size
        default_pysr_params = dict(
            populations=30,
            model_selection="accuracy"
        )
        self.model_type = model_type
        self.action_type = action_type  

        self.pysr_reg = PySRRegressor(
            # Reproducibility
            # ----------------
            random_state=seed,
            deterministic=True,
            procs=0,
            multithreading=False,
            # ----------------
            binary_operators=["+", "-", "*"],
            unary_operators=["sin", "cos"],
            elementwise_loss = "f(x, y) = abs(x - y)",
            constraints={
                **dict(
                    sin=9,
                ),
                **{"/": (-1, 9)}
            },
            nested_constraints=dict(
                sin=dict(
                    sin=1,
                    cos=1,
                ),
                cos=dict(
                    cos=1,
                    sin=1
                ),
            ),
            niterations=3,  
            maxsize=sr_maxsize,
            parsimony=1e-4,
            warm_start=True,
            equation_file=os.path.join(equation_file,"equations.csv"),
            early_stop_condition=(
                                  "stop_if(loss, complexity) = loss < 1e-12"
                                  ), # stop early if the error is less than this threshold
            complexity_of_constants=2,
            verbosity=True,
            progress=True,
            turbo=True,
            batching=True,
            ncycles_per_iteration=50,
            weight_optimize=0.001,
            **default_pysr_params
        )

        self.forward = jax.vmap(self.forward_single, in_axes=0, out_axes=0)
        
        self.inference_all_symbolic_eqns = None
        self.name = "SymbolicRegression"

    def _create_ensemble(self, X, y, num_members, initial_solution):
        ensemble_models = []
        for _ in range(num_members):
            X_train, y_train = np.array(X), np.array(y)
            if initial_solution is not None:
                self.pysr_reg.fit(X_train, y_train, initial_solution=initial_solution)
            else:
                self.pysr_reg.fit(X_train, y_train)
            ensemble_models.append(self.pysr_reg)
        
        # Update jax_callables and parameters_list
        self.jax_callables = [jax_model["callable"] for jax_model in self.pysr_reg.jax()]
        self.parameters_list = [jax_model["parameters"] for jax_model in self.pysr_reg.jax()]
        
        # Re-JIT the compute_all function
        self.rejit_inference_all(self.jax_callables, self.parameters_list)
        
        return ensemble_models


    def rejit_inference_all(self, jax_callables, parameters_list):
        """Re-JIT the compute_all function with updated jax_callables and parameters."""
        if jax_callables and parameters_list:
            self.inference_all_symbolic_eqns = jax.jit(
                lambda X: jnp.array([
                    jnp.expand_dims(fn(X, params), axis=0) if fn(X, params).shape == () else fn(X, params)
                    for fn, params in zip(jax_callables, parameters_list)
                ])
            )

    def update(self, X, initial_solution=None):
        x, y = X[:, :self.in_size], X[:, self.in_size:] # X = state, actions, next_states: (n, state_dim, action_dim)
        
        if self.model_type == "analytical_only" or self.model_type == "asym":
            if self.action_type == "pwm":
                preprocess_func = _get_preprocess_function('pwm')
                x_after_nominal = preprocess_func(x[:, :self.out_size], 
                                                        x[:, self.out_size:self.in_size])
            elif self.action_type == "thrust_torque":
                preprocess_func = _get_preprocess_function('thrust_torque')
                x_after_nominal = preprocess_func(x[:, :self.out_size], 
                                                        x[:, self.out_size:self.in_size])
            elif self.action_type == "attitude_rate":
                preprocess_func = _get_preprocess_function('attitude_rate')
                x_after_nominal = preprocess_func(x[:, :self.out_size], 
                                                        x[:, self.out_size:self.in_size])
            x = x_after_nominal
            
        elif self.model_type == "sym_only":
            pass

            
        if self.model_type == "analytical_only":
            return
        elif self.model_type == "asym":
            x = np.concatenate((x, X[:, self.out_size:self.in_size]), axis=1)
            self._create_ensemble(x, y, self.num_members, initial_solution=initial_solution)
        elif self.model_type == "sym_only":
            self._create_ensemble(x, y, self.num_members, initial_solution=initial_solution)

    def forward_single(self, X, rng=None, propagation_indices=None):
        x = X
        if self.model_type == "analytical_only" or self.model_type == "asym":
            if self.action_type == "pwm":
                preprocess_func = _get_preprocess_function('pwm_1d')
                x_after_nominal = preprocess_func(x[:self.out_size], x[self.out_size:self.in_size])
            elif self.action_type == "thrust_torque":
                preprocess_func = _get_preprocess_function('thrust_torque_1d')
                x_after_nominal = preprocess_func(x[:self.out_size], x[self.out_size:self.in_size])
            elif self.action_type == "attitude_rate":
                preprocess_func = _get_preprocess_function('attitude_rate_1d')
                x_after_nominal = preprocess_func(x[:self.out_size], x[self.out_size:self.in_size])
            x = x_after_nominal
        elif self.model_type == "sym_only":
            pass
        
        if self.model_type == "analytical_only":
            return x_after_nominal
        elif self.model_type == "asym" or self.model_type == "sym_only":
            state_action_after_nominal = jnp.concatenate((x, X[self.out_size:self.in_size]), axis=0).reshape(1, -1)
            predictions = self.inference_all_symbolic_eqns(state_action_after_nominal)
            return predictions[:self.out_size, 0]
    
    def sample_propagation_indices(batch_size: int, model_len: int, rng_key: jax.random.PRNGKey) -> jnp.ndarray:
        pass
    
    def eval_score(self, model_in, target = None):
        pass
    
    def save(self, path):
        pass
    
    def initialize_from_file(self, equation_file):
        self.pysr_reg = self.pysr_reg.from_file(equation_file)
        
        self.jax_callables = [jax_model["callable"] for jax_model in self.pysr_reg.jax()]
        self.parameters_list = [jax_model["parameters"] for jax_model in self.pysr_reg.jax()]

        for i in range(len(self.pysr_reg.jax())-1): # - reward prediction
            self.jax_callables[i] = self.pysr_reg.equations_[i].values[-1][6]["callable"]
            self.parameters_list[i] = self.pysr_reg.equations_[i].values[-1][6]["parameters"]
            
        self.rejit_inference_all(self.jax_callables, self.parameters_list)
    
    def load(self, load_dir: Union[str, pathlib.Path]):
        """Load model from saved equations file."""
        full_model_eq_path = os.path.join(load_dir, "dynamics_model/curr/equations.pkl")
        self.initialize_from_file(full_model_eq_path)
        
        return self
    
    def loss(self, model_in, target = None):
        # Symbolic regression does not use this form of loss. Might implement a custom evaluation or leave it.
        pass
    
if __name__ == "__main__":
    model = SRDynamicsModel(model_type="sym_only", action_type="pwm", in_size=17, out_size=13)
    state = jnp.ones((1000, 13))
    action = jnp.ones((1000, 4))
    next_state = jnp.ones((1000, 13)) * 19 + jnp.sin(state) * 3
    X = jnp.concatenate((state, action, next_state), axis=1)
    
    model.update(X)
    inputed = jnp.concatenate((state, action), axis=1)
    
    for _ in range(10):
        start = time.time()
        predictions, _ = model.forward(inputed)
        print(f"Time taken for symbolic inference: {time.time() - start}")