import numpy as np
import os
import jax.numpy as jnp

from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

from sym2real.util.math_utils import quat2euler
from scipy.spatial.transform import Rotation

from sym2real.controllers.reference_trajectories.mushr_circle_ref import MushrCircleReference
from sym2real.controllers.reference_trajectories.mushr_lemniscate_ref import MushrLemniscateReference
import IPython; e = IPython.embed; 

# Ackermann Steering with Four-Wheel Drive (4WD)

DEFAULT_CAMERA_CONFIG = {
    "azimuth": 90.0,
    "distance": 5.5,
    "elevation": -90.0,
    "lookat": np.array([1., 0., 0.]),
    # "type": 2,
}

class MushrCarEnv(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ],
        "render_fps": 20,
    }
    
    def __init__(
        self, 
        goal_position: np.ndarray = np.array([1.0, 0.0]), # init position of the car is [0, 2]
        ctrl_cost_weight: float = 0.5,
        render_mode: str = "rgb_array",
        **kwargs,
    ):
        cfg = kwargs.pop("cfg", None)  # extract cfg from kwargs
        
        observation_space = Box(
            low=-np.inf, high=np.inf, shape=(7,), dtype=np.float64
        )
        
        MujocoEnv.__init__(
            self, 
            os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')), 
                         "assets/mushr_car/one_car.xml",
                         ),
            50, 
            observation_space=observation_space, 
            render_mode=render_mode,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            **kwargs
        )
        utils.EzPickle.__init__(self, **kwargs)
        
        if cfg is None:
            self.env_params = None
            self.reference_type = "hover"
            self.wheel_friction = 2.0  # default
            self.floor_friction = 0.5  # default
        else:
            self.env_params = cfg.env_params
            self.reference_type = cfg.overrides.reference_type
            self.wheel_friction = getattr(cfg.env_params, 'wheel_friction', 2.0)
            self.floor_friction = getattr(cfg.env_params, 'floor_friction', 0.5)
        
        if self.reference_type == "circle":
            self.ref_class = MushrCircleReference()
        elif self.reference_type == "lemniscate":
            self.ref_class = MushrLemniscateReference()
        
        self._ctrl_cost_weight = ctrl_cost_weight
        self.goal_position = goal_position
        self.max_steps = 400
        self.rendered_already = False
        
        self.prev_obs = None
        
        # Define Action Space (Steering Angle, Speed)
        self.action_space = Box(
            low=np.array([-0.38, -2.5]),
            high=np.array([0.38, 2.5]),
            dtype=np.float64
        )
        
        # Set reset ranges from config if available, otherwise use defaults
        if cfg and hasattr(cfg.overrides, 'reset_x_range'):
            self.xmin_range, self.xmax_range = cfg.overrides.reset_x_range
            self.ymin_range, self.ymax_range = cfg.overrides.reset_y_range
            print(f"Using configured position ranges: X{cfg.overrides.reset_x_range}, Y{cfg.overrides.reset_y_range}")
        else:
            # Default position ranges
            self.xmin_range, self.xmax_range = 2.5, 3.0
            self.ymin_range, self.ymax_range = -1, 1 # -1, 1 # -2, 2 # -1, 1
            print("Using default position ranges: X[-1.0, -0.5], Y[-1, 1]")
        
        # Set yaw range (convert degrees to radians)
        if cfg and hasattr(cfg.overrides, 'reset_yaw_range'):
            self.yaw_min, self.yaw_max = np.deg2rad(cfg.overrides.reset_yaw_range)
            print(f"Using configured yaw range: {cfg.overrides.reset_yaw_range}°")
        else:
            # Default yaw range (±22.5 degrees)
            self.yaw_min, self.yaw_max = np.deg2rad([-22.5, 22.5])
            print("Using default yaw range: [-22.5°, 22.5°]")
            
    @property
    def contact_forces(self):
        contact_forces = self.data.cfrc_ext
        return contact_forces

    def step(self, action):
        # add noise to model uncertainty
        # steering angle offset
        # action[0] += 0.15
        # velocity offset
        # action[1] -= 0.3
        self.current_step += 1
        pre_physics_observation = self._get_obs().copy()
        self.do_simulation(action, self.frame_skip)
        post_physics_observation = self._get_obs().copy()
        
        reward = self.compute_reward(pre_physics_observation, post_physics_observation)
        
        terminated = self.compute_termination(post_physics_observation)

        info = {
            "x_position": post_physics_observation[0],
            "y_position": post_physics_observation[1],

        }

        if self.render_mode == "human":
            self.render()
        if self.current_step >= self.max_steps:
            truncated = True
        else:
            truncated = False
            
        return post_physics_observation, reward, terminated, truncated, info
    
    def _get_obs(self):        
        x, y = self.get_body_com("buddy")[:2]
        orientation = self.data.qpos.flat.copy()[3:7]
        _, _, yaw = quat2euler(orientation)
        
        if self.prev_obs is None:
            self.prev_obs = np.array([x, y, np.sin(yaw), np.cos(yaw), 0, 0, 0])  # Initialize velocities as 0
            return self.prev_obs
        
        # Calculate velocities and yaw rate through finite difference
        x_vel = (x - self.prev_obs[0]) / self.dt
        y_vel = (y - self.prev_obs[1]) / self.dt
        
        def angle_diff(a, b):
            return (a - b + np.pi) % (2 * np.pi) - np.pi

        yaw_prev = np.arctan2(self.prev_obs[2], self.prev_obs[3])
        yaw_rate = angle_diff(yaw, yaw_prev) / self.dt
        
        # Capture the actual velocities and yaw rate from the simulation
        actual_x_vel, actual_y_vel = self.data.qvel.flat.copy()[0:2]
        actual_yaw_rate = self.data.qvel.flat.copy()[5]
        # Store current observation for the next step
        self.prev_obs = np.array([x, y, np.sin(yaw), np.cos(yaw), actual_x_vel, actual_y_vel, yaw_rate])
        return self.prev_obs 
        
    def reset_model(self):
        model_pose = self.init_qpos
        model_pose = self.init_qpos.copy()
        model_vel = self.init_qvel.copy()
        
        # randomly sample yaw orientation from configured range
        yaw = self.np_random.uniform(low=self.yaw_min, high=self.yaw_max)
        # convert to quaternion
        quat = Rotation.from_euler('xyz', [0, 0, yaw]).as_quat()
        quat = np.array([quat[3], quat[0], quat[1], quat[2]])
        
        model_pose[3:7] = quat
        model_pose[:2] = self.np_random.uniform(
            low=np.array([self.xmin_range, self.ymin_range]),
            high=np.array([self.xmax_range, self.ymax_range])
        ) 
        self.set_state(model_pose, model_vel)
        self.state = self._get_obs()
        
        self.current_step = 0
        
        # Set friction parameters
        self._set_friction_parameters()

        return self.state
    
    def _set_friction_parameters(self):
        """Set wheel and floor friction parameters in the MuJoCo model."""
        print(f"Setting wheel friction to: {self.wheel_friction}")
        print(f"Setting floor friction to: {self.floor_friction}")
        
        # Set floor friction (geom name "floor")
        try:
            floor_geom_id = self.model.geom('floor').id
            self.model.geom_friction[floor_geom_id][0] = self.floor_friction
            print(f"✓ Set floor friction to {self.floor_friction}")
        except Exception as e:
            print(f"⚠ Could not set floor friction: {e}")
        
        # Set wheel friction for all wheels (both collision and visual)
        # Look for geoms that belong to wheel bodies or have wheel-related names
        wheel_count = 0
        for geom_id in range(self.model.ngeom):
            geom_name = self.model.geom(geom_id).name
            
            # Get the body this geom belongs to
            body_id = self.model.geom_bodyid[geom_id]
            body_name = self.model.body(body_id).name if body_id < self.model.nbody else ""
            
            if geom_name or body_name:
                # Check if this geom is part of a wheel body
                is_wheel_geom = (
                    ('wheel' in (geom_name or "").lower() and 'steering' not in (geom_name or "").lower()) or
                    ('wheel' in body_name.lower() and 'steering' not in body_name.lower())
                )
                
                if is_wheel_geom:
                    old_friction = self.model.geom_friction[geom_id][0]
                    self.model.geom_friction[geom_id][0] = self.wheel_friction
                    
                    # Determine if this is collision or visual
                    geom_type = "collision" if self.model.geom_contype[geom_id] > 0 else "visual"
                    display_name = geom_name if geom_name else f"{body_name}_geom_{geom_id}"
                    
                    print(f"✓ Set {display_name} ({geom_type}) friction: {old_friction} → {self.wheel_friction}")
                    wheel_count += 1
        
        print(f"✓ Modified friction for {wheel_count} wheel geoms (both collision and visual)")
    
    def add_trajectory(self, center_point):
        """Add a goal marker in the viewer."""
        if self.mujoco_renderer.viewer is not None:
            # make a trajectory markers
            self.ref_class.set_center([center_point[0], center_point[1], 0.1])
            ref_points = [self.ref_class.get_ref_state(i) for i in range(0, 400, 10)]
            for i, ref in enumerate(ref_points):
                t = i / (len(ref_points) - 1)
                color = [1 - t, 0, t, 0.6]
                self.mujoco_renderer.viewer.add_marker(
                    pos=np.array([ref[0], ref[1], 0.1]),  # Raise it slightly
                    size=0.03,   
                    rgba=color,  # semi-transparent blue
                    label=""  # prevent weird text artifacts
                )
        else:
            print("Viewer is not initialized. Render the environment first.")
        
    
    def add_shaded_area(self):
        """Add a single large shaded 3D rectangle as a marker in the viewer."""
        if self.mujoco_renderer.viewer is not None:
            import mujoco

            self.zmax_range, self.zmin_range = 0.01, 0.025
            # Define the center position and half-dimensions for the box
            half_size = np.array([self.xmax_range - self.xmin_range, self.ymax_range - self.ymin_range, self.zmax_range - self.zmin_range])/2
            center_pos = np.array([self.xmin_range, self.ymin_range, self.zmin_range]) + half_size
            
            # Add the box marker
            self.mujoco_renderer.viewer.add_marker(
                pos=center_pos,
                size=half_size,  
                type=mujoco.mjtGeom.mjGEOM_BOX,  # Box geometry type
                label="",
                rgba=[0.95, 0.95, 0.6, 1]  # Semi-transparent gray
                # rgba=[0.95, 0.65, 0.95, 1]  # Semi-transparent gray
            )
            
            self.zmax_range, self.zmin_range = 0.01, 0.025
            self.xmax_range2, self.xmin_range2 = 2.5, 3.0
            self.ymax_range2, self.ymin_range2 = -1, 1
            # # Define the center position and half-dimensions for the box
            half_size = np.array([self.xmax_range2 - self.xmin_range2, self.ymax_range2 - self.ymin_range2, self.zmax_range - self.zmin_range])/2
            center_pos = np.array([self.xmin_range2, self.ymin_range2, self.zmin_range]) + half_size
            
            # # Add the box marker
            self.mujoco_renderer.viewer.add_marker(
                pos=center_pos,
                size=half_size,  
                type=mujoco.mjtGeom.mjGEOM_BOX,  # Box geometry type
                label="",
                rgba=[0.9, 0.65, 0.95, 1]  # Semi-transparent gray
            )
        
        else:
            print("Viewer is not initialized. Render the environment first.")
            
    
    def viewer_setup(self):
        assert self.viewer is not None
        self.viewer.cam.distance = self.model.stat.extent * 50
        
    def control_cost(self, action):
        control_cost = self._ctrl_cost_weight * np.sum(np.square(action))
        return control_cost
    
    def render(self, mode="human"):
        if self.render_mode == "human":
            super().render()

        # Draw a red dot at the goal position
        elif self.render_mode == "rgb_array":
            if not self.rendered_already:
                super().render()
                self.add_shaded_area()
                if self.reference_type == "hover":
                    self.add_goal_marker()
                elif self.reference_type == "circle" or self.reference_type == "lemniscate":
                    self.add_trajectory(self.state)
                self.rendered_already = True
            img = self.mujoco_renderer.render(render_mode="rgb_array", 
                                              )

            return img
        
    def add_goal_marker(self):
        """Add a goal marker in the viewer."""
        if self.mujoco_renderer.viewer is not None:
            self.mujoco_renderer.viewer.add_marker(
                pos=[self.goal_position[0],self.goal_position[1],0.1],
                size=0.07,
                label="",
                rgba=[1, 0, 0, 1]  # red color for goal marker
            )
        else:
            print("Viewer is not initialized. Render the environment first.")
            
            
    def cost_fn(self, states, reference, actions):
        # follow the reference trajectory
        # states: (x, y, theta, v_x, v_y, w_z)
        # reference: (x, y)
        # actions: (a_steering, velocity)
        
        # change reference to be the same
        # ref[0], ref[1], sin(ref[2]), cos(ref[2]), ref[3], ref[4], ref[5]
        
        # Position Error (Primary Cost)
        state_refs = jnp.expand_dims(reference, axis=0)
        state_refs = jnp.tile(state_refs, (states.shape[0], states.shape[1], 1))
        
        # yaw to be 0
        
        # heading_error = jnp.abs(states[:, -1:, 2])
        yaw_error = jnp.linalg.norm(states[:, :, 2:3] - state_refs[:, :, 2:3], axis=2)

        pos_error = jnp.linalg.norm(states[:, :, :2] - state_refs[:, :, :2], axis=2)
        vel_deviation_from_zero = jnp.linalg.norm(states[:, :, 3:6], axis=2)
        
        # Action Cost (Prevent Aggressive Control)
        lambda_u = 0.03  # Weight for action penalty
        action_cost = jnp.sum(jnp.square(actions), axis=2)

        # Smoothness Cost (Reduce Jerky Movements)
        lambda_rate = 0.5  # Weight for action smoothness
        action_diff = actions[:, 1:, :] - actions[:, :-1, :]
        smoothness_cost = jnp.sum(jnp.square(action_diff), axis=2)

        # Terminal Cost (Encourage Stopping)
        lambda_terminal = 5.0  # High penalty to avoid continuous movement at goal
        terminal_cost = lambda_terminal * jnp.linalg.norm(states[:, -1, :2] - state_refs[:, -1, :2], axis=1)
        heading_sin_cost = jnp.linalg.norm(states[:, -1, 2:3] - jnp.sin(state_refs[:, -1, 2:3]), axis=1)
        heading_cos_cost = jnp.linalg.norm(states[:, -1, 3:4] - jnp.cos(state_refs[:, -1, 2:3]), axis=1)
        terminal_heading_cost = heading_sin_cost + heading_cos_cost
        terminal_heading_cost *= 3.0

        vel_error = jnp.linalg.norm(states[:, :, 4:6] - state_refs[:, :, 3:5], axis=2)
        yaw_rate_error = jnp.linalg.norm(states[:, :, 6:7] - state_refs[:, :, 5:6], axis=2)

        # Total Cost
        cost = (
            # 0.1 * jnp.sum(pos_error, axis=1)+
            # + 0.01 * jnp.sum(yaw_error, axis=1) +
            
            # +
            # 0.1 * jnp.sum(vel_deviation_from_zero, axis=1) +
            # + 
            # lambda_u * jnp.sum(action_cost, axis=1) +
            # lambda_rate * jnp.sum(smoothness_cost, axis=1) 
            terminal_cost 
            # + terminal_heading_cost
            # + 0.1 * jnp.sum(vel_error, axis=1)  
            # + 0.1 * jnp.sum(terminal_heading_cost, axis=1)
            # jnp.sum(pos_error, axis=1) 
            # + 0.05 * jnp.sum(vel_error, axis=1) 
            # + 0.05 * jnp.sum(yaw_rate_error, axis=1)
        )

        return cost
        
    def compute_reward(self, prev_state, next_state):
        distance_before = np.linalg.norm(prev_state[:2] - self.goal_position)
        distance_after = np.linalg.norm(next_state[:2] - self.goal_position)
        
        reward = 1 / (distance_after + 0.1) - 1 / (distance_before + 0.1)
        
        rewards = 20 * reward 
        
        rewards += 2 * (distance_after < 0.1)
        return rewards
    
    def compute_termination(self, states):
        position_out_of_bounds = np.any(np.abs(states[:2]) > 10)
        return position_out_of_bounds