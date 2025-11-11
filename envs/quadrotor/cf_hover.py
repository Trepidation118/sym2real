
import numpy as np
from sym2real.envs.quadrotor.quad_base import QuadrotorBase
import gymnasium as gym
from sym2real.util import *
from sym2real.controllers.reference_trajectories.cf_circle_ref import CrazyflieCircleReference
from sym2real.controllers.reference_trajectories.cf_lemniscate_ref import CrazyflieLemniscateReference
from scipy.spatial.transform import Rotation as R   
import mujoco

class Cf2Hover(QuadrotorBase):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ],
        "render_fps": 50,
    }
    def __init__(
        self,
        goal_position: np.ndarray = np.array([0., 0, 1.0]),
        render_mode: str = "rgb_array",
        observation_noise: bool = True,
        action_noise: bool = False,
        dynamics_type: str = "mujoco",
        action_type: str = "pwm", # action types ["pwm", "thrust_torque", "attitude_rate"]
        seed: int = None,  # Add seed parameter
        **kwargs,
    ):
        cfg = kwargs.pop("cfg", None)  # extract cfg from kwargs
        
        super().__init__(
            quadrotor_name="cf2",
            render_mode=render_mode,
            observation_noise=observation_noise,
            **kwargs,
        )
    
        if cfg is None:
            self.wind = np.array([0, 0, 0])
            self.mass = 0.027
            self.com = np.array([0.0, 0.0, 0.0])
            self.reference_type = "hover"
        else:
            env_params = cfg.env_params
            self.wind = np.array([env_params.wind_x, env_params.wind_y, env_params.wind_z])
            self.mass = env_params.mass
            self.com = np.array([env_params.com_x, env_params.com_y, 0])
            self.reference_type = cfg.overrides.reference_type
            
        if self.reference_type == "circle":
            self.ref_class = CrazyflieCircleReference()
        elif self.reference_type == "lemniscate":
            self.ref_class = CrazyflieLemniscateReference()

        print("set wind to:", self.wind)
        print("set center of mass to:", self.com)

        self.goal_position = goal_position
        self.action_noise = action_noise
        self.dynamics_type = dynamics_type
        self.action_type = action_type
        self.max_steps = 400

        if self.action_type == "pwm":
            self.action_space = gym.spaces.Box(
                low=-1.0, high=1.0, shape=(4,), dtype=np.float64
            )
        elif self.action_type == "attitude_rate":
            self.action_space = gym.spaces.Box(
                low=np.array([0.0, -6.0, -6.0, -6.0], dtype=np.float64),
                high=np.array([0.35, 6.0, 6.0, 6.0], dtype=np.float64),
                dtype=np.float64
            )
        self.rendered_env = False
        
        self.np_random = None  # Random generator placeholder
        
        # Set reset ranges from config if available, otherwise use defaults
        if cfg and hasattr(cfg.overrides, 'reset_x_range'):
            self.xmin_range, self.xmax_range = cfg.overrides.reset_x_range
            self.ymin_range, self.ymax_range = cfg.overrides.reset_y_range  
            self.zmin_range, self.zmax_range = cfg.overrides.reset_z_range
            print(f"Using configured position ranges: X{cfg.overrides.reset_x_range}, Y{cfg.overrides.reset_y_range}, Z{cfg.overrides.reset_z_range}")
        else:
            # Default position ranges
            self.xmin_range, self.xmax_range = -0.3, 0.3
            self.ymin_range, self.ymax_range = -0.3, 0.3
            self.zmin_range, self.zmax_range = 0.2, 1.4
            print("Using default position ranges: X[-0.3, 0.3], Y[-0.3, 0.3], Z[0.2, 1.4]")
        
        # Set orientation ranges (convert degrees to radians)
        if cfg and hasattr(cfg.overrides, 'reset_roll_range'):
            self.roll_min, self.roll_max = np.deg2rad(cfg.overrides.reset_roll_range)
            self.pitch_min, self.pitch_max = np.deg2rad(cfg.overrides.reset_pitch_range)
            self.yaw_min, self.yaw_max = np.deg2rad(cfg.overrides.reset_yaw_range)
            print(f"Using configured orientation ranges: Roll{cfg.overrides.reset_roll_range}°, Pitch{cfg.overrides.reset_pitch_range}°, Yaw{cfg.overrides.reset_yaw_range}°")
        else:
            # Default orientation ranges (±30 degrees)
            self.roll_min, self.roll_max = np.deg2rad([-30.0, 30.0])
            self.pitch_min, self.pitch_max = np.deg2rad([-30.0, 30.0])
            self.yaw_min, self.yaw_max = np.deg2rad([-30.0, 30.0])
            print("Using default orientation ranges: Roll[-30°, 30°], Pitch[-30°, 30°], Yaw[-30°, 30°]")
        
    def reset_model(self):
        """Task-specific reset logic for hover task."""
        model_pose = self.init_qpos
        
        model_pose = self.init_qpos.copy()
        model_vel = self.init_qvel.copy()

        model_pose[:3] = self.np_random.uniform(
            low=np.array([self.xmin_range, self.ymin_range, self.zmin_range]),
            high=np.array([self.xmax_range, self.ymax_range, self.zmax_range])
        )
        
        rpy_dist = self.np_random.uniform(
            low=np.array([self.roll_min, self.pitch_min, self.yaw_min]),
            high=np.array([self.roll_max, self.pitch_max, self.yaw_max])
        )
        
        # Convert to quaternion
        quat = R.from_euler('xyz', rpy_dist).as_quat()
        quat = np.roll(quat, 1) 
        model_pose[3:7] = quat
        
        
        model_vel = self.init_qvel + self.np_random.uniform(
            low=-0.1, high=0.1, size=self.model.nv
        ) 
        
        self.set_state(model_pose, model_vel)
        self.state = self._get_obs()
        
        self.current_step = 0
        
        if self.dynamics_type == "mujoco":
            self.model.opt.wind = self.wind
            cf2_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
            self.model.body_mass[cf2_id] = self.mass # Set mass of the drone
            self.model.body_ipos[cf2_id] = self.com # Set center of mass of the drone   
        
        return self.state
    
    def step(self, action):
        self.current_step += 1
        pre_physics_observation = self._get_obs().copy()

        if self.action_type == "pwm":
            action = self._convert_pwm_to_torque_thrust(action)
            if self.dynamics_type == "mujoco":
                self.do_simulation(action, self.frame_skip)
            if self.dynamics_type == "explicit":
                self._dynamics(action)
        elif self.action_type == "thrust_torque":
            action = np.array(action)
            action[1:] *= 0.01 # Scale down the action from -0.01 to 0.01 Nm
            if self.dynamics_type == "mujoco":
                self.do_simulation(action, self.frame_skip)
            if self.dynamics_type == "explicit":
                self._dynamics(action)
        elif self.action_type == "attitude_rate":
            if self.dynamics_type == "explicit":
                self._dynamics_torque_thrust(action)
            elif self.dynamics_type == "mujoco":
                # here we need to convert the attitude rate to thrust and torque
                action = self.convert_attitude_rate_to_thrust_torque(action)
                self.do_simulation(action, self.frame_skip)
        else:
            # throw error
            raise ValueError(f"Invalid action_type: {self.action_type}. Supported types are 'pwm', 'thrust_torque', and 'attitude_rate'.")
            
        post_physics_observation = self._get_obs().copy()
        
        reward = self.compute_reward(pre_physics_observation, post_physics_observation)
        
        terminated = self.compute_termination(post_physics_observation)
        
        info = {
            "x_position": post_physics_observation[0],
            "y_position": post_physics_observation[1],
            "z_position": post_physics_observation[2],
        }
        
        if self.render_mode == "human":
            self.render()
        if self.current_step >= self.max_steps:
            truncated = True
        else:
            truncated = False
            
        return post_physics_observation, reward, terminated, truncated, info
    
    # ╔════════════════════════════════════════════════════════════════════╗
    # ║                        Dynamics Functions Below                    ║
    # ╚════════════════════════════════════════════════════════════════════╝

    def _dynamics(self, action):
        """ Explicit dynamics calculation.
        
            action: np.array of shape (4,)
            - action[0]: thrust, range: [0, 1], body frame
            - action[1]: roll moment, range: [-1, 1], body frame
            - action[2]: pitch moment, range: [-1, 1], body frame
            - action[3]: yaw moment, range: [-1, 1], body frame
        """
        #### Constants #################################################
        gravity = np.array([0, 0, 9.81])  # gravity in world frame
        self.ixx = 2.3951e-5
        self.iyy = 2.3951e-5 
        self.izz = 3.2347e-5
        self.J = np.diag([self.ixx, self.iyy, self.izz])
        self.J_INV = np.linalg.inv(self.J)
        self.M = 0.027
        
        #### Current state #########################################
        xyz = self.data.qpos.flat[:3]
        quat = self.data.qpos.flat[3:7] # quaternion in w,x,y,z order
        xyz_dot = self.data.qvel.flat[:3]
        rpy_dot = self.data.qvel.flat[3:]
        
        #### Compute forces and torques ############################
        thrust_body_frame = np.array([0, 0, action[0]])  # thrust is along z-axis in body frame
        thrust_world_frame = self._quat_to_world(quat=self.data.qpos.flat[3:7], vector=thrust_body_frame) - self.M * gravity
        no_mujoco_dyn_accs = thrust_world_frame / self.M  # no mujoco dynamics acceleration
        
        roll_moment = action[1] 
        pitch_moment = action[2]
        yaw_moment = action[3] 
        
        torques = np.array([roll_moment, pitch_moment, yaw_moment])
        torques -=  np.cross(rpy_dot, np.dot(self.J, rpy_dot))
        
        rpy_dot_dot = np.dot(self.J_INV, torques)
        #### Update state ##########################################
        timestep = self.model.opt.timestep * self.frame_skip # 100 Hz
        next_xyz_dot = xyz_dot + no_mujoco_dyn_accs * timestep
        next_rpy_dot = rpy_dot + rpy_dot_dot * timestep
        next_xyz = xyz + next_xyz_dot * timestep
        next_quat = self._integrateQ(quat, next_rpy_dot,timestep)
        # print("next_quat:", next_quat)
        
        #### Set Mujoco's state ##################################
        self.data.qpos[:3] = next_xyz  # Update position
        self.data.qpos[3:7] = next_quat  # Update orientation (quaternion)

        self.data.qvel[:3] = next_xyz_dot  # Update linear velocity
        self.data.qvel[3:] = next_rpy_dot  # Update angular velocity
        
        self.set_state(self.data.qpos, self.data.qvel)

    def _convert_pwm_to_torque_thrust(self, PWMs):
        """
        Convert PWM values to thrust and torque values.
        """
        self.ixx = 2.3951e-5
        self.iyy = 2.3951e-5 
        self.izz = 3.2347e-5
        self.J = np.diag([self.ixx, self.iyy, self.izz])
        self.J_INV = np.linalg.inv(self.J)

        clipped_action = np.clip(PWMs, -1, 1)
        PWMs = 30000 + clipped_action * 30000  # PWM in [0, 60000]
        thrust_normed = PWMs / 60000  # cast into [0, 1]
        maxThrust = 0.35 / 4
        current_motor_forces = maxThrust * thrust_normed
        
        # Parameters from Julian Förster:
        self.force_torque_factor_0 = 1.56e-5
        self.force_torque_factor_1 = 5.96e-3
        self.L = 0.0397  # arm length
        # Calculate total thrust acting vertically from the CoM
        body_thrust = np.sum(current_motor_forces)
        torques = self.force_torque_factor_1 * current_motor_forces \
                        + self.force_torque_factor_0
                        
        torque_x = (current_motor_forces[2] + current_motor_forces[3] - current_motor_forces[0] - current_motor_forces[1]) * self.L / np.sqrt(2).astype(np.float32)
        torque_y = (current_motor_forces[1] + current_motor_forces[2] - current_motor_forces[0] - current_motor_forces[3]) * self.L / np.sqrt(2).astype(np.float32)
        torque_z = (-torques[0] + torques[1] - torques[2] + torques[3])
        
        return np.array([body_thrust, torque_x, torque_y, torque_z])
    
    def convert_attitude_rate_to_thrust_torque(self, action):
        thrust = action[0]
        omega_des = action[1:]
        
        #### Current state #########################################
        xyz = self.data.qpos.flat[:3]
        quat = self.data.qpos.flat[3:7]
        xyz_dot = self.data.qvel.flat[:3]
        omega_curr = self.data.qvel.flat[3:]
        
        self.ixx = 2.3951e-5
        self.iyy = 2.3951e-5 
        self.izz = 3.2347e-5
        self.J = np.diag([self.ixx, self.iyy, self.izz])
        
        omega_dot = (omega_des - omega_curr) / self.dt
        torque = self.J @ omega_dot + np.cross(omega_curr, self.J @ omega_curr)
        
        return np.array([thrust, *torque])
        
    def _dynamics_torque_thrust(self, action):
        """
        Convert thrust and angular velocities to torques and thrusts.
        a = [thrust (N), omega_des (rad/s)]
        """
        self.M = 0.027
        gravity = np.array([0, 0, 9.81])
        
        thrust = action[0] 
        angvel = action[1:] 
        
        next_angvel = angvel # instantaneous change in angular velocity
        
        ###################### To calculate how the angular velocity changes the orientation of the drone ######################
        dang = angvel * self.model.opt.timestep * self.frame_skip # delta theta over timestep
        angnorm = np.linalg.norm(dang) # magnitude of delta theta
        hangnorm = 0.5 * angnorm

        if angnorm < 1e-8:
            axisfactor = 0.5 + angnorm ** 2 / 48
        else:
            axisfactor = np.sin(hangnorm) / angnorm

        rotquat = np.concatenate((np.cos(hangnorm).reshape(1), axisfactor * dang)) # cos(theta/2), sin(theta/2)/||theta|| * theta
        
        quat = self.data.qpos.flat[3:7]
        next_quat = qmultiply(quat, rotquat) # rotquat is applied to quat
        
        ########################################################################################################################      
        
        #### Current state #########################################
        xyz = self.data.qpos.flat[:3]
        xyz_dot = self.data.qvel.flat[:3]
        
        #### Compute forces and torques ############################
        thrust_body_frame = np.array([0, 0, thrust])  # thrust is along z-axis in body frame
        thrust_world_frame = self._quat_to_world(quat=self.data.qpos.flat[3:7], vector=thrust_body_frame) - self.M * gravity
        no_mujoco_dyn_accs = thrust_world_frame / self.M  # no mujoco dynamics acceleration
        
        #### Update state ##########################################
        timestep = self.model.opt.timestep * self.frame_skip # 100 Hz
        next_xyz_dot = xyz_dot + no_mujoco_dyn_accs * timestep
        next_xyz = xyz + next_xyz_dot * timestep

        #### Set Mujoco's state ##################################
        self.data.qpos[:3] = next_xyz  # Update position
        self.data.qpos[3:7] = next_quat  # Update orientation (quaternion)

        self.data.qvel[:3] = next_xyz_dot  # Update linear velocity
        self.data.qvel[3:] = next_angvel  # Update angular velocity
        
        self.set_state(self.data.qpos, self.data.qvel)
        
    def _quat_to_world(self, quat, vector):
        """ Convert a vector from body frame to world frame using quaternion.
        
            quat: np.array of shape (4,), quaternion representing orientation
            vector: np.array of shape (3,), vector in body frame to transform
        """
        # Normalize quaternion
        quat = quat / np.linalg.norm(quat)
        qw, qx, qy, qz = quat
        # Create rotation matrix from quaternion
        R = np.array([
            [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
            [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
            [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
        ])
        # Transform vector to world frame
        return np.dot(R, vector)
    
    def _integrateQ(self, quat, omega, dt):
        # convert quaternion to x,y,z,w order
        quat = np.array([quat[1], quat[2], quat[3], quat[0]])
        omega_norm = np.linalg.norm(omega)
        p, q, r = omega
        if np.isclose(omega_norm, 0):
            quat = np.array([quat[3], quat[0], quat[1], quat[2]])
            return quat
        lambda_ = np.array([
            [ 0,  r, -q, p],
            [-r,  0,  p, q],
            [ q, -p,  0, r],
            [-p, -q, -r, 0]
        ]) * .5
        theta = omega_norm * dt / 2
        quat = np.dot(np.eye(4) * np.cos(theta) + 2 / omega_norm * lambda_ * np.sin(theta), quat)
        # convert back to w,x,y,z order
        quat = np.array([quat[3], quat[0], quat[1], quat[2]])
        return quat