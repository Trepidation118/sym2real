import jax
import jax.numpy as jnp

class MushrCircleReference:
    """
    Circular reference that starts at the bottom of the circle.
    Call set_center((0,0,0)) to start at the origin.

    Forward (backwards=False):
        - motion: +x, +y from start
        - yaw: 0, +, + (increases)

    Backward (backwards=True):
        - motion: -x, +y from start
        - yaw: 0, -, - (decreases)  <-- heading is opposite the motion
    """
    def __init__(self, radius=1.5, backwards=True):
        self.radius = float(radius)
        base_speed = 2.0 * jnp.pi / 400.0 * 1.75 * 2  # rad/step
        self.omega = -base_speed if backwards else base_speed
        # heading starts at 0 for BOTH directions; backward will decrease
        self.yaw_start = 0.0

        self.start_point = None
        self._ref_fn = None

    def set_center(self, center):
        """
        'center' means the START POINT (x0,y0,_) of the path.
        The actual circle center is (x0, y0 + radius), so (x0,y0) is bottom of circle.
        """
        self.start_point = jnp.asarray(center, dtype=jnp.float32)
        self._build_ref_fn()

    def _build_ref_fn(self):
        r = jnp.asarray(self.radius, dtype=jnp.float32)
        omega = jnp.asarray(self.omega, dtype=jnp.float32)
        yaw0 = jnp.asarray(self.yaw_start, dtype=jnp.float32)

        x0, y0, _ = self.start_point
        cx = x0
        cy = y0 + r

        # start at bottom of the circle
        theta0 = -jnp.pi / 2.0

        @jax.jit
        def ref_fn(t):
            """
            t: scalar or array
            returns [..., 6] = [x, y, yaw, x_dot, y_dot, yaw_dot]
            """
            t = jnp.asarray(t, dtype=jnp.float32)

            theta = omega * t + theta0

            x = cx + r * jnp.cos(theta)
            y = cy + r * jnp.sin(theta)

            x_dot = -r * omega * jnp.sin(theta)
            y_dot =  r * omega * jnp.cos(theta)

            # Heading: smooth, starts at 0 for both; sign follows omega
            yaw = yaw0 + omega * t
            yaw_dot = jnp.full_like(t, omega)

            return jnp.stack([x, y, yaw, x_dot, y_dot, yaw_dot], axis=-1)

        self._ref_fn = ref_fn

    def get_ref_state(self, t):
        if self._ref_fn is None:
            raise ValueError("Call set_center((x, y, z)) before get_ref_state.")
        return self._ref_fn(t)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    ref = MushrCircleReference()
    ref.set_center((0, 0, 0))
    
    xs, ys, us, vs = [], [], [], []
    for t in range(400):
        state = ref.get_ref_state(t)
        xs.append(state[0])
        ys.append(state[1])
        us.append(state[2] * 0.05)
        vs.append(state[3] * 0.05)
        
    xs, ys, us, vs = map(np.array, [xs, ys, us, vs])
    colors = np.linspace(0, 1, len(xs))  # normalize for colormap
    
    plt.figure(figsize=(6, 6))
    plt.plot(xs, ys, label="Circle Path", color="blue", linewidth=2)
    plt.scatter(xs[0], ys[0], color='green', label='Start')
    plt.axis('equal')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.savefig("mushr_circle_ref.png")