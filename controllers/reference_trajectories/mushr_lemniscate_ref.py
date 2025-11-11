import jax.numpy as jnp
import jax

class MushrLemniscateReference:
    def __init__(self, length=4.0, height=0.5, total_steps=400):
        self.length = length
        self.height = height
        self.total_steps = total_steps
        self.origin = None

    def set_center(self, center):
        self.origin = jnp.array(center)
        self._update_ref_fn()

    def _update_ref_fn(self):
        L = self.length
        H = self.height
        cx, cy, _ = self.origin
        omega = 2 * jnp.pi / self.total_steps

        @jax.jit
        def ref_fn(t):
            theta = omega * t
            x = L * (theta / (2 * jnp.pi))  # left to right
            y = H * jnp.sin(theta)          # sine wave

            x += cx
            y += cy

            x_dot = L * omega / (2 * jnp.pi)
            y_dot = H * omega * jnp.cos(theta)

            yaw = jnp.arctan2(y_dot, x_dot)
            yaw_dot = 0.0  # Approx

            return jnp.array([x, y, yaw, x_dot, y_dot, yaw_dot])

        self._ref_fn = ref_fn

    def get_ref_state(self, t):
        return self._ref_fn(t % self.total_steps)


if __name__ == "__main__":
    # Create the reference
    import matplotlib.pyplot as plt
    import numpy as np
    ref = MushrLemniscateReference()
    ref.set_center((-1.0, 0.0, 0.0))
    
    xs, ys, us, vs = [], [], [], []
    for t in range(400):
        state = ref.get_ref_state(t)
        xs.append(state[0])
        print(state[0])
        ys.append(state[1])
        us.append(state[2] * 0.05)
        vs.append(state[3] * 0.05)

    xs, ys, us, vs = map(np.array, [xs, ys, us, vs])
    colors = np.linspace(0, 1, len(xs))  # normalize for colormap

    plt.figure(figsize=(6, 6))
    plt.plot(xs, ys, label="Lemniscate Path", color="black", linewidth=2)
    plt.scatter(xs[0], ys[0], color='green', label='Start')
    plt.axis('equal')
    plt.title("MuSHR Lemniscate Reference with Gradient Arrows")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.colorbar(label="Progress along path")
    plt.savefig("mushr_lemniscate_ref.png")
    # plt.show()