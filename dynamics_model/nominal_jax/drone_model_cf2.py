
import jax.numpy as jnp
from jax import jit
import jax
import numpy as np
from jax import random
from sym2real.dynamics_model.nominal_jax.base_model import BaseModel
from sym2real.util.math_utils import qmultiply_jax

# Class that defines the prediction model for the drone dynamics
class DroneModelJAX(BaseModel):
    def __init__(self, dt, device="gpu"): 
        super().__init__(state_dim=13, 
                         control_dim=4, 
                         dt=dt, 
                         device=device)
        
        self._initialize_drone_constants()
    
        self.vectorized_fd = jax.vmap(self.forward, in_axes=(0), out_axes=0)
        
        # warm start since first call is slow
        states_inputs = jnp.ones((100, 17))
        _ = self.vectorized_fd(states_inputs)
        
    # Control type for drones - specific to the drone model that inherits this class    
    @property
    def ctrl_type(self):
        """
        Control type for drones.
        Returns:
            str: Control type ("thrust_torques" or "pwm" or "attitude_rate").
        """
        raise NotImplementedError("Subclasses must define `ctrl_type`.")
        
    @property
    def min_action_bounds(self):
        if self.ctrl_type == "thrust_torques":
            return jnp.array([0, -1.0, -1.0, -1.0])
        elif self.ctrl_type == "attitude_rate":
            return jnp.array([0, -1.0, -1.0, -1.0]) * jnp.pi
        elif self.ctrl_type == "pwm":
            return jnp.array([-1.0, -1.0, -1.0, -1.0])
        else:
            raise ValueError(f"Unsupported control type: {self.ctrl_type}")

    @property
    def max_action_bounds(self):
        if self.ctrl_type == "thrust_torques":
            return jnp.array([0.35, 1.0, 1.0, 1.0])
        elif self.ctrl_type == "attitude_rate":
            return jnp.array([0.35, jnp.pi, jnp.pi, jnp.pi])
        elif self.ctrl_type == "pwm":
            return jnp.array([1.0, 1.0, 1.0, 1.0])
        else:
            raise ValueError(f"Unsupported control type: {self.ctrl_type}")
        
    def forward(self, states_inputs: jnp.ndarray):
        # Extracting variables for clarity
        com_position = states_inputs[:3] 
        com_quaternion = states_inputs[3:7]
        com_velocity = states_inputs[7:10]
        com_angular_velocity = states_inputs[10:13]
        
        if self.ctrl_type == "thrust_torques":
            
            # Extracting inputs
            thrust = states_inputs[13] # body thrust
            torques = states_inputs[14:] * 0.01 # body torques
            
            # Linear acceleration
            thrust_body_frame = jnp.array([jnp.float32(0), jnp.float32(0), thrust])
            lin_acc = self._quat_to_world_jax(quat=com_quaternion, vector=thrust_body_frame)/self.mass + self.gravity
            
            # Compute angular_com_acc
            angular_momentum = jnp.matmul(self.inertia, com_angular_velocity)
            torques = torques - jnp.cross(com_angular_velocity, angular_momentum)
            # Angular acceleration
            rpy_dot_dot = jnp.matmul(self.inertia_inv, torques.T).T
            
        elif self.ctrl_type == "pwm":
            agent_PWMs = states_inputs[13:17]
            clipped_action = jnp.clip(agent_PWMs, -1, 1)
            PWMs = 40000 + clipped_action * 20000 
            
            thrust_normed = PWMs / 60000
            max_thrust = 0.35 / 4
            current_motor_forces = thrust_normed * max_thrust
            
            body_thrust_z = jnp.sum(current_motor_forces)
            
            # Linear acceleration
            thrust_body_frame = jnp.array([jnp.float32(0), jnp.float32(0), body_thrust_z])
            lin_acc = self._quat_to_world_jax(quat=com_quaternion, vector=thrust_body_frame)/ self.mass + self.gravity
            
            # Compute angular_com_acc
            torques = 5.96e-3 * current_motor_forces + 1.56e-5
            roll_moment = (current_motor_forces[2] + current_motor_forces[3] - current_motor_forces[0] - current_motor_forces[1]) * 0.0397/jnp.sqrt(2)
            pitch_moment = (current_motor_forces[1] + current_motor_forces[2] - current_motor_forces[0] - current_motor_forces[3]) * 0.0397/jnp.sqrt(2)
            yaw_moment = -torques[0] + torques[1] - torques[2] + torques[3]
            torques = jnp.array([roll_moment, pitch_moment, yaw_moment])
            
            
            angular_momentum = jnp.matmul(self.inertia, com_angular_velocity)
            torques = torques - jnp.cross(com_angular_velocity, angular_momentum)

            # Angular acceleration
            rpy_dot_dot = jnp.matmul(self.inertia_inv, torques.T).T
            
        elif self.ctrl_type == "attitude_rate":
            """
            a = [thrust (N), omega_des (rad/s)]
            """
            # Extracting inputs
            thrust = states_inputs[13] # body thrust
            omega = states_inputs[14:17] # body omega

            # Assuming instant change in omega
            next_com_ang_velocity = omega
            
            # Linear acceleration
            thrust_body_frame = jnp.array([jnp.float32(0), jnp.float32(0), thrust])
            lin_acc = thrust * self._z_from_q(com_quaternion) / self.mass + jnp.array([0, 0, -9.81])
            dang = omega * self.dt
            angnorm = jnp.linalg.norm(dang)
            hangnorm = angnorm / 2
            
            axisfactor = jax.lax.cond(
                angnorm < 1e-8,
                lambda _: 0.5 + angnorm**2 / 48,  # True branch
                lambda _: jnp.sin(0.5 * angnorm) / angnorm,  # False branch
                operand=None,  # Placeholder since no extra input is needed
            )
                        
            rotquat = jnp.concatenate([jnp.cos(hangnorm).reshape(1), axisfactor * dang])

            next_quaternion = qmultiply_jax(rotquat, com_quaternion)
            
        next_com_velocity = com_velocity + lin_acc * self.dt
        next_com_position = com_position + next_com_velocity * self.dt
        
        if self.ctrl_type == "attitude_rate":
            return jnp.concatenate([next_com_position, next_quaternion, next_com_velocity, next_com_ang_velocity])
        elif self.ctrl_type == "pwm" or self.ctrl_type == "thrust_torques":
            next_com_ang_velocity = com_angular_velocity + rpy_dot_dot * self.dt
            next_quaternion = self._integrate_quaternion(com_quaternion, next_com_ang_velocity, self.dt)
            return jnp.concatenate([next_com_position, next_quaternion, next_com_velocity, next_com_ang_velocity])

    
    def _initialize_drone_constants(self):
        # Mass and Inertia robot dependant
        self.mass = 0.027
        ixx, iyy, izz = 2.3951e-5, 2.3951e-5, 3.2347e-5
        inertia = np.diag([ixx, iyy, izz])
        self.inertia = jnp.array(inertia)
        self.inertia_inv = jnp.linalg.inv(self.inertia)
        self.gravity = jnp.array([0.0, 0.0, -9.81])

    def _quat_to_world_jax(self, quat, vector):
        """
        Transforms a vector from the body frame to the world frame using a quaternion.
        
        Args:
            quat (jnp.ndarray): Quaternions of shape (N, 4), where each quaternion is (w, x, y, z).
            vector (jnp.ndarray): Vectors in the body frame of shape (N, 3).
        
        Returns:
            jnp.ndarray: Vectors transformed to the world frame, shape (N, 3).
        """
        # Normalize quaternion
        quat = quat / jnp.linalg.norm(quat)
        # Extract components of the quaternion
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]

        # Compute rotation matrix from quaternion
        rotation_matrix = jnp.array([
            [1 - 2 * (y**2 + z**2), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x**2 + z**2), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x**2 + y**2)],
        ])

        # Apply rotation to the vector
        world_vector = jnp.dot(rotation_matrix, vector)

        return world_vector
    
    def _z_from_q(self, q: jnp.ndarray) -> jnp.ndarray:
        e3 = jnp.array([0.0, 0.0, 1.0])
        w = q[0]
        xyz = q[1:4]
        
        temp = 2.0 * jnp.cross(xyz, e3)
        return e3 + w * temp + jnp.cross(xyz, temp)

    def _integrate_quaternion(self, quat: jnp.ndarray, omega: jnp.ndarray, dt: float) -> jnp.ndarray:
        """
        Integrates the quaternion over time using angular velocity.

        Args:
            quat (jnp.ndarray): Quaternion of shape (4) in the order (w, x, y, z).
            omega (jnp.ndarray): Angular velocity of shape (3).
            dt (float): Time step for integration.

        Returns:
            jnp.ndarray: Updated quaternion of shape (4).
        """
        # Normalize omega
        omega_norm = jnp.linalg.norm(omega)

        # Build skew-symmetric matrix for omega
        lambda_ = jnp.array([
            [0, -omega[2], omega[1], omega[0]],
            [omega[2], 0, -omega[0], omega[1]],
            [-omega[1], omega[0], 0, omega[2]],
            [-omega[0], -omega[1], -omega[2], 0]
        ]) * 0.5

        # Compute theta and rotation matrix
        theta = omega_norm * dt / 2
        cos_theta = jnp.cos(theta)
        sin_theta = jnp.sin(theta)

        # Avoid division by zero for small omega_norm
        safe_omega_norm = jnp.where(omega_norm == 0, 1.0, omega_norm)
        rotation_matrix = (
            jnp.eye(4) * cos_theta + (2 / safe_omega_norm) * lambda_ * sin_theta
        )

        # Reorder quaternion to (x, y, z, w) for matrix multiplication
        quat_reordered = jnp.array([quat[1], quat[2], quat[3], quat[0]])

        # Apply rotation
        quat_updated_xyzw = jnp.dot(rotation_matrix, quat_reordered)

        # Reorder back to (w, x, y, z)
        quat_updated = jnp.array([quat_updated_xyzw[3], quat_updated_xyzw[0], quat_updated_xyzw[1], quat_updated_xyzw[2]])

        # Handle small angular velocity cases: Keep quaternion unchanged
        quat_updated = jnp.where(omega_norm == 0, quat, quat_updated)

        return quat_updated
   
class PWMDroneModelJAX(DroneModelJAX):
    @property
    def ctrl_type(self):
        return "pwm"

class ThrustTorqueDroneModelJAX(DroneModelJAX):
    @property
    def ctrl_type(self):
        return "thrust_torques"
     
class ThrustOmegaDroneModelJAX(DroneModelJAX):
    @property
    def ctrl_type(self):
        return "attitude_rate" 
        
if __name__=="__main__":

    model_jax = ThrustTorqueDroneModelJAX(dt = jnp.float32(0.01), device="gpu")
    
    states = jnp.array([ 0. , 0. , 0.1, 1. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0. , 0.  ], dtype=jnp.float32)
    inputs = jnp.array([ .2, 0.5, 0.3, 0.5], dtype=jnp.float32)

    import time

    print("testing SINGLE PYTHON")
    print(f"state shape: {states.shape}, actions shape: {inputs.shape}")
    time_start = time.time()
    for _ in range(10):
        states = model_jax.forward(states, inputs)
    print("computation time: ", time.time()-time_start)
    print("Next state shape: ", states)

    compiled_integrated_jax_single = jit(model_jax.forward, device = model_jax.device)
    state_integrated = compiled_integrated_jax_single(states, inputs).block_until_ready()
    
    print("\ntesting SINGLE JIT COMPILED")
    print(f"state shape: {states.shape}, actions shape: {inputs.shape}")
    time_start = time.time()
    state_integrated = compiled_integrated_jax_single(states, inputs).block_until_ready()
    print("computation time: ", time.time()-time_start)
    print("Next state shape: ", state_integrated.shape)

    threads = 10000
    
    key = random.PRNGKey(42)
    input_vec = random.randint(key,(model_jax.state_dim*threads,), minval=-2, maxval=2).reshape(threads,model_jax.state_dim)
            
    time_start = time.time()
    import IPython; e = IPython.embed; e(); exit()
    model_jax.compiled_integrate_jax(states, input_vec).block_until_ready()
    
    print("\ntesting BATCH JIT COMPILED")
    key = random.PRNGKey(50)
    input_vec = random.randint(key,(model_jax.state_dim*threads,), minval=-2, maxval=2).reshape(threads,model_jax.state_dim)
    print(f"state shape: {states.shape}, actions shape: {input_vec.shape}")
    time_start = time.time()
    for _ in range(100):    
        ret = model_jax.compiled_integrate_jax(states, input_vec).block_until_ready()
    print("computation time: ", (time.time()-time_start)/100)
    print("Next state shape: ", ret.shape)
