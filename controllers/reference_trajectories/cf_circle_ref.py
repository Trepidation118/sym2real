import jax.numpy as jnp
import jax

class CrazyflieCircleReference:
    def __init__(self, radius=0.5):
        self.radius = radius
        self.angular_speed = 2 * jnp.pi / 400  # 1 full circle in 400 steps
        self.edge_point = None

    def set_center(self, center):
        self.edge_point = center
        self._update_ref_fn()

    def _update_ref_fn(self):
        radius = self.radius
        omega = self.angular_speed
        edge_x, edge_y, edge_z = self.edge_point

        # Offset so that the circle's center is radius to the left of the edge point
        circle_cx = edge_x - radius
        circle_cy = edge_y
        circle_cz = edge_z

        @jax.jit
        def ref_fn(t):
            theta = omega * t 

            x = circle_cx + radius * jnp.cos(theta)
            y = circle_cy + radius * jnp.sin(theta)
            z = circle_cz

            x_dot = -radius * omega * jnp.sin(theta)
            y_dot = radius * omega * jnp.cos(theta)
            z_dot = 0.0

            q = [1.0, 0.0, 0.0, 0.0]
            omega_vec = [0.0, 0.0, omega]

            return jnp.array([
                x, y, z,
                *q,
                x_dot, y_dot, z_dot,
                *omega_vec
            ])

        self._ref_fn = ref_fn

    def get_ref_state(self, t):
        return self._ref_fn(t)