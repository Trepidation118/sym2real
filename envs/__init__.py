from gymnasium.envs.registration import register

# Register the Torque Thrust environment
register(
    id="CF2HoverMujocoEnvThrustTorque-v0",
    entry_point="sym2real.envs.quadrotor.cf_hover:Cf2Hover",
    kwargs={
        "action_type": "thrust_torque",
        "observation_noise": False,
        "render_mode": "rgb_array",
        "dynamics_type": "mujoco",
    },
)

# Register the PWM environment
register(
    id="CF2HoverMujocoEnvPWM-v0",
    entry_point="sym2real.envs.quadrotor.cf_hover:Cf2Hover",
    kwargs={
        "action_type": "pwm",
        "observation_noise": False,
        "render_mode": "rgb_array",
        "dynamics_type": "mujoco",
    },
)

# Register the Thrust Omega environment
register(
    id="CF2HoverMujocoEnvAttitudeRate-v0",
    entry_point="sym2real.envs.quadrotor.cf_hover:Cf2Hover",
    kwargs={
        "action_type": "attitude_rate",
        "observation_noise": False,
        "render_mode": "rgb_array",
        "dynamics_type": "mujoco",
    },
)

# Register the Car environment
register(
    id="MushrCar-v0",
    entry_point="sym2real.envs.car.mushr_car_v0:MushrCarEnv",
    kwargs={
        "render_mode": "rgb_array",
    },
)

