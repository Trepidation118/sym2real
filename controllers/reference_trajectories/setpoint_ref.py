import jax.numpy as jnp
    
class SetpointReference:
    def __init__(self, setpoint=None):
        self.setpoint = setpoint
        
    def set_center(self, center):
        self.setpoint = center
        self.setpoint = [1, 0, 1]
        
    def get_ref_state(self, t):
        full_state = [self.setpoint[0], self.setpoint[1], self.setpoint[2], # x, y, z
            1.0, 0.0, 0.0, 0.0, # q_w, q_x, q_y, q_z
            0.0, 0.0, 0.0, # x_dot, y_dot, z_dot
            0.0, 0.0, 0.0 # omega_x, omega_y, omega_z
            ]
        return jnp.array(full_state)