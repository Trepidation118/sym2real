import jax.numpy as jnp
import jax

class CrazyflieLemniscateReference:
    def __init__(self, a=0.2):
        self.a = a
        self.angular_speed = 2 * jnp.pi / 400  # one full loop in 400 steps
        self._base_offset = self._get_offset()
        self.origin = None
    
    def _get_offset(self):
        # theta = -π/2 is the bottom of the left lobe
        theta = -jnp.pi / 2
        x = self.a * jnp.sin(theta)
        y = self.a * jnp.sin(theta) * jnp.cos(theta)
        return jnp.array([x, y])  

    def set_center(self, center):
        self.origin = jnp.array(center)
        self._update_ref_fn()

    def _update_ref_fn(self):
        a = self.a
        omega = self.angular_speed
        cx, cy, cz = self.origin
        offset = self._base_offset

        @jax.jit
        def ref_fn(t):
            theta = omega * t - jnp.pi / 4

            x = a * jnp.sin(theta)
            y = a * jnp.sin(theta) * jnp.cos(theta)
            z = cz

            x += cx + a * jnp.sqrt(2)/2
            y += cy + 0.5 * a

            x_dot = a * omega * jnp.cos(theta)
            y_dot = a * omega * (jnp.cos(2 * theta) - jnp.sin(theta)**2)
            z_dot = 0.0

            q = [1.0, 0.0, 0.0, 0.0]
            omega_vec = [0.0, 0.0, 0.0] 

            return jnp.array([
                x, y, z,
                *q,
                x_dot, y_dot, z_dot,
                *omega_vec
            ])

        self._ref_fn = ref_fn

    def get_ref_state(self, t):
        return self._ref_fn(t)
    
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    ref = CrazyflieLemniscateReference(a=0.3)
    ref.set_center((0.0, 0.0, 1.0))
    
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
    plt.plot(xs, ys, label="Lemniscate Path", color="lightgray", linewidth=1)
    plt.quiver(xs, ys, us, vs, colors, cmap='plasma', angles='xy',
               scale_units='xy', scale=1, width=0.003)
    plt.scatter(xs[0], ys[0], color='green', label='Start')
    plt.axis('equal')
    plt.title("MuSHR Lemniscate Reference with Gradient Arrows")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.colorbar(label="Progress along path")
    plt.show()