import jax
from sym2real.dynamics_model.nominal_jax.drone_model_cf2 import (
    PWMDroneModelJAX,
    ThrustTorqueDroneModelJAX,
    ThrustOmegaDroneModelJAX,
)

# Lazy model initialization
_pwm_model = None
_thrust_torque_model = None
_attitude_rate_model = None

def _get_pwm_model():
    global _pwm_model
    if _pwm_model is None:
        _pwm_model = PWMDroneModelJAX(dt=0.02)
    return _pwm_model

def _get_thrust_torque_model():
    global _thrust_torque_model
    if _thrust_torque_model is None:
        _thrust_torque_model = ThrustTorqueDroneModelJAX(dt=0.02)
    return _thrust_torque_model

def _get_attitude_rate_model():
    global _attitude_rate_model
    if _attitude_rate_model is None:
        _attitude_rate_model = ThrustOmegaDroneModelJAX(dt=0.02)
    return _attitude_rate_model

# Lazy JIT compilation
_pwm_jitted = None
_thrust_torque_jitted = None
_attitude_rate_jitted = None
_pwm_1d_jitted = None
_thrust_torque_1d_jitted = None
_attitude_rate_1d_jitted = None

def preprocess_nominal_eqns_pwm(states, actions):
    global _pwm_jitted
    if _pwm_jitted is None:
        def _pwm_func(states, actions):
            states_actions = jax.numpy.concatenate([states, actions], axis=-1) 
            return _get_pwm_model().vectorized_fd(states_actions)
        _pwm_jitted = jax.jit(_pwm_func)
    return _pwm_jitted(states, actions)

def preprocess_nominal_eqns_thrust_torque(states, actions):
    global _thrust_torque_jitted
    if _thrust_torque_jitted is None:
        def _thrust_torque_func(states, actions):
            states_actions = jax.numpy.concatenate([states, actions], axis=-1)
            return _get_thrust_torque_model().vectorized_fd(states_actions)
        _thrust_torque_jitted = jax.jit(_thrust_torque_func)
    return _thrust_torque_jitted(states, actions)

def preprocess_nominal_eqns_attitude_rate(states, actions):
    global _attitude_rate_jitted
    if _attitude_rate_jitted is None:
        def _attitude_rate_func(states, actions):
            states_actions = jax.numpy.concatenate([states, actions], axis=-1)
            return _get_attitude_rate_model().vectorized_fd(states_actions)
        _attitude_rate_jitted = jax.jit(_attitude_rate_func)
    return _attitude_rate_jitted(states, actions)

def preprocess_nominal_eqns_pwm_1d(states, actions):
    global _pwm_1d_jitted
    if _pwm_1d_jitted is None:
        def _pwm_1d_func(states, actions):
            states_actions = jax.numpy.concatenate([states, actions], axis=-1)
            return _get_pwm_model().forward(states_actions)
        _pwm_1d_jitted = jax.jit(_pwm_1d_func)
    return _pwm_1d_jitted(states, actions)

def preprocess_nominal_eqns_thrust_torque_1d(states, actions):
    global _thrust_torque_1d_jitted
    if _thrust_torque_1d_jitted is None:
        def _thrust_torque_1d_func(states, actions):
            states_actions = jax.numpy.concatenate([states, actions], axis=-1)
            return _get_thrust_torque_model().forward(states_actions)
        _thrust_torque_1d_jitted = jax.jit(_thrust_torque_1d_func)
    return _thrust_torque_1d_jitted(states, actions)

def preprocess_nominal_eqns_attitude_rate_1d(states, actions):
    global _attitude_rate_1d_jitted
    if _attitude_rate_1d_jitted is None:
        def _attitude_rate_1d_func(states, actions):
            states_actions = jax.numpy.concatenate([states, actions], axis=-1)
            return _get_attitude_rate_model().forward(states_actions)
        _attitude_rate_1d_jitted = jax.jit(_attitude_rate_1d_func)
    return _attitude_rate_1d_jitted(states, actions)