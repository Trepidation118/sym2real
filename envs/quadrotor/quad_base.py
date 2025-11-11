import os
from typing import Dict, Tuple, Union
from scipy.spatial.transform import Rotation as R

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import mujoco
import jax
import jax.numpy as jnp

from sym2real.envs.base import BaseEnv

DEFAULT_CAMERA_CONFIG = {
    "distance": 0.7,          # Distance from the camera to the target
    "azimuth": 30,            # Horizontal rotation angle in degrees (e.g., 45 degrees)
    "elevation": 0,          # Vertical angle above the horizon (e.g., 30 degrees)
    "lookat": [-0.95, -0.5, 0.8],    # Coordinates the camera looks at (target position)
}
 
class QuadrotorBase(BaseEnv):
    def __init__(
        self,
        quadrotor_name,
        render_mode: str = "rgb_array",
        observation_noise: bool = False,
        **kwargs,
    ):
        
        xml_path = os.path.join(
                os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')),
                "assets/bitcraze_crazyflie_2/scene.xml"
            )
            
        observation_space = Box(
            low=-np.inf, high=np.inf, shape=(13,), dtype=np.float64
        )
        # import IPython; IPython.embed(); exit()

        super().__init__(
            xml_model_path=xml_path,
            observation_space=observation_space,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            render_mode=render_mode,
            # render_fps=50,
            **kwargs,
        )
        # Set render FPS to match effective dt
        self.metadata["render_fps"] = int(np.round(1.0 / (self.model.opt.timestep * self.frame_skip)))
        self.quadrotor_name = quadrotor_name
        
        self.observation_noise = observation_noise

        self._parse_xml_params()
        # self.sensor_noise = SensorNoise()
        
    def _parse_xml_params(self):
        """Parse relevant simulation parameters."""
        self.wind = self.model.opt.wind
        self.timestep = self.model.opt.timestep
        self.gravity = self.model.opt.gravity
        self.mass = self.model.body_mass[1]  # Mass of the quadrotor
    
    def compute_reward(self, prev_state, next_state):
        distance_before = np.linalg.norm(prev_state[:3] - self.goal_position)
        distance_after = np.linalg.norm(next_state[:3] - self.goal_position)
        
        reward = 1 / (distance_after + 0.1) - 1 / (distance_before + 0.1)
        
        rewards = 20 * reward 
        
        rewards += 2 * (distance_after < 0.1)
        return rewards

    def compute_termination(self, next_state):
        """Task-specific termination condition."""
        absolute_position = next_state[:3]
        position_outside_bounds = np.any(np.abs(absolute_position) > 3.0)
        too_low = absolute_position[2] < 0.06  # If altitude drops below a threshold
        quat = next_state[3:7]        # Current orientation quaternion
        quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]])
        rp = R.from_quat(quat_xyzw).as_euler('xyz', degrees=False)[:2]
        
        def deg2rad(x):
            r"""Converts degrees to radians."""
            return np.pi*x/180
        def rad2deg(x):
            r"""Converts radians to degrees."""
            return 180*x/np.pi
        d = deg2rad(60)
        
        rpy_limit = np.array([d, d])
        
        terminated = position_outside_bounds or too_low 

        return terminated
    
    def render(self, mode=None):
        mode = mode or self.render_mode  # Default to the render_mode passed during initialization
        if mode == "human":
            super().render()
            self.add_goal_marker()

        elif mode == "rgb_array":

            if not self.rendered_env:
                super().render()
                if self.reference_type == "hover":
                    self.add_goal_marker()
                elif self.reference_type == "circle" or self.reference_type == "lemniscate":
                    self.add_trajectory(self.state)
                self.add_shaded_area()
                self.rendered_env = True
            img = self.mujoco_renderer.render(render_mode="rgb_array", 
                                              )
  
            return img
        
        
    def add_trajectory(self, center_point):
        """Add a goal marker in the viewer."""
        if self.mujoco_renderer.viewer is not None:
            # make a trajectory markers
            self.ref_class.set_center(center_point[:3])
            ref_points = [self.ref_class.get_ref_state(i) for i in range(0, 400, 5)]
            for i, ref in enumerate(ref_points):
                t = i / (len(ref_points) - 1)
                color = [1 - t, 0, t, 0.6]
                self.mujoco_renderer.viewer.add_marker(
                    pos=np.array(ref[:3]), 
                    size=0.005,   
                    rgba=color,  # semi-transparent blue
                    label=""  # prevent weird text artifacts
                )
        else:
            print("Viewer is not initialized. Render the environment first.")
        
    def add_goal_marker(self):
        """Add a goal marker in the viewer."""
        if self.mujoco_renderer.viewer is not None:
            self.mujoco_renderer.viewer.add_marker(
                pos=[0, 0, 1],                       # center of the box
                size=[0.01, 0.01, 0.01],                # half extents along x, y, z
                type=mujoco.mjtGeom.mjGEOM_BOX,     # geometry type: box
                rgba=[1, 0, 0, 0.9],                   # solid red
                label=""                             # leave blank to avoid screen-space label
            )
        else:
            self.mujoco_renderer.viewer.add_marker(
                pos=[0, 0, 1],                       # center of the box
                size=[0.01, 0.01, 0.01],                # half extents along x, y, z
                type=mujoco.mjtGeom.mjGEOM_BOX,     # geometry type: box
                rgba=[1, 0, 0, 0.9],                   # solid red
                label=""                             # leave blank to avoid screen-space label
            )
            print("Viewer is not initialized. Render the environment first.")
            
    def cost_fn(self, states, reference, actions):
        """
        Computes the reward for the given state and action.

        Args:
            states (jnp.ndarray): The current state, shape (num_samples, n_horizon, state_dim).
            refernce (jnp.ndarray): The reference state, shape (state_dim, ).
            actions (jnp.ndarray): Proposed actions, shape (num_samples, n_horizon, action_dim).

        Returns:
            jnp.ndarray: The computed cost, shape (num_samples,).
        """

        # Assuming `reference` is defined somewhere in the class
        state_refs = jnp.expand_dims(reference, axis=0)
        state_refs = jnp.tile(state_refs, (states.shape[0], states.shape[1], 1))
        
        # Position and quaternion errors
        pos_err = states[:, :, :3] - state_refs[:, :, :3]
        # quat_err = states[:, :, 3:7] - state_refs[:, :, 3:7]
        lin_vel_err = states[:, :, 7:10] - state_refs[:, :, 7:10]
        ang_vel_err = states[:, :, 10:13] - state_refs[:, :, 10:13]
        
        # Weighting factors
        alpha_p = 5.0 # 10.0
        alpha_r = 3.0 # 1.0
        alpha_omega = 0.1
        alpha_v = 0.05
        
        # Compute costs
        pos_cost = alpha_p * jnp.sum(jnp.linalg.norm(pos_err, axis=-1), axis=-1)
        quat_cost = alpha_r * jnp.sum(qdistance(states[:, :, 3:7], state_refs[:, :, 3:7]), axis=-1)
        lin_vel_cost = alpha_v * jnp.sum(jnp.linalg.norm(lin_vel_err, axis=-1), axis=-1)
        ang_vel_cost = alpha_omega * jnp.sum(jnp.linalg.norm(ang_vel_err, axis=-1), axis=-1)
        cost = pos_cost + quat_cost + lin_vel_cost + ang_vel_cost
        # cost *= self.dt

        return cost
    
    def add_shaded_area(self):
        """Add a single large shaded 3D rectangle as a marker in the viewer."""
        if self.mujoco_renderer.viewer is not None:
            # Define the center position and half-dimensions for the box
            half_size = np.array([self.xmax_range - self.xmin_range, self.ymax_range - self.ymin_range, self.zmax_range - self.zmin_range])/2
            center_pos = np.array([self.xmin_range, self.ymin_range, self.zmin_range]) + half_size
            
            # Add the box marker
            self.mujoco_renderer.viewer.add_marker(
                pos=center_pos,
                size=half_size,  
                type=mujoco.mjtGeom.mjGEOM_BOX,  # Box geometry type
                label="",
                rgba=[0.502, 0.502, 0.745, 0.25]  # Semi-transparent gray
            )
        
        else:
            print("Viewer is not initialized. Render the environment first.")
            
    def _get_obs(self):
        """Retrieve and optionally add noise to observations."""
        position = self.get_body_com(self.quadrotor_name)[:3]
        position = np.concatenate((position, self.data.qpos.flat.copy()[3:]))
        velocity = self.data.qvel.flat.copy()
            
        return np.concatenate((position, velocity))
    
def qdistance(q1, q2):
    return 1.0 - jnp.sum(q1 * q2, axis=-1) ** 2
    
def quaternion_to_euler(quaternion):
    """Convert quaternion [x, y, z, w] to Euler angles [roll, pitch, yaw]."""
    qx, qy, qz, qw = quaternion[..., 0], quaternion[..., 1], quaternion[..., 2], quaternion[..., 3]
    roll = jnp.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx**2 + qy**2))
    sinp = 2 * (qw * qy - qz * qx)
    sinp = jnp.clip(sinp, -1.0, 1.0)
    pitch = jnp.arcsin(sinp)
    yaw = jnp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
    return jnp.stack([roll, pitch, yaw], axis=-1)


@jax.jit
def batch_reward_fn(prev_state, next_state):
    goal_position = jnp.array([0, 0, 1])
    distance_before = jnp.linalg.norm(prev_state[:, :3] - goal_position, axis=1)
    distance_after = jnp.linalg.norm(next_state[:, :3] - goal_position, axis=1)

    reward = 1 / (distance_after + 0.1) - 1 / (distance_before + 0.1)

    quaternion = next_state[:, 3:7]  # Extract quaternion [x, y, z, w]
    quaternion_xyzw = jnp.stack([
        quaternion[:, 1],  # x
        quaternion[:, 2],  # y
        quaternion[:, 3],  # z
        quaternion[:, 0]   # w
    ], axis=-1)
    rpy = quaternion_to_euler(quaternion_xyzw)
    
    rpy_deviation = jnp.linalg.norm(rpy, axis=1)
    orientation_reward = 1 / (rpy_deviation + 0.1)
    
    rewards = 20 * reward + 0.05 * orientation_reward
    rewards += 2 * (distance_after < 0.1)
    return rewards

@jax.jit
def batch_termination_fn(next_state):
    """Task-specific termination condition."""
    # Absolute position and bounds
    absolute_position = next_state[:, :3]
    position_outside_bounds = jnp.any(jnp.abs(absolute_position) > 3.0, axis=1)

    # Altitude check
    too_low = absolute_position[:, 2] < 0.06

    # Orientation and bounds
    quat = next_state[:, 3:7]  # Current orientation quaternion
    quat_xyzw = jnp.stack([
        quat[:, 1],  # x
        quat[:, 2],  # y
        quat[:, 3],  # z
        quat[:, 0]   # w
    ], axis=-1)
    rp = quaternion_to_euler(quat_xyzw)[:, :2]  # Extract roll and pitch
    
    # Orientation limits
    rp_limit = jnp.array([jnp.deg2rad(60), jnp.deg2rad(60)])  # 60 degrees in radians
    orientation_outside_bounds = jnp.any(jnp.abs(rp) > rp_limit, axis=1)

    # Combine conditions
    terminated = (
        position_outside_bounds | too_low | orientation_outside_bounds 
    )

    return terminated