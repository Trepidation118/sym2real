import jax
import jax.numpy as jnp

class MushrTrackReference:
    """
    Stadium (racetrack) reference:
      - Two semicircles of radius `radius` connected by straights of length `straight_length`.
      - The path starts at the BOTTOM-LEFT tangency point (x0, y0) and proceeds:
          forward (backwards=False): bottom straight -> right arc -> top straight -> left arc
          backward (backwards=True): reverse order
      - Heading (yaw) follows the path tangent (yaw = path direction).
    API:
      set_center((x0, y0, z0))   # x0,y0 define the BOTTOM-LEFT tangency start.
      get_ref_state(t)           # returns [..., 6] = [x, y, yaw, x_dot, y_dot, yaw_dot]
    """

    def __init__(self, radius=1.5, straight_length=2.0, backwards=False):
        self.radius = float(radius)
        self.straight_length = float(straight_length)
        base_speed = 2.0 * jnp.pi / 400.0 * 4.0  # "angular" speed baseline (rad/step)
        self.omega = -base_speed if backwards else base_speed  # sign sets traversal direction
        self._ref_fn = None
        self._start = None 

    def set_center(self, center):
        """`center` (x0, y0, z0) is the START POINT (bottom-left tangency)."""
        self._start = jnp.asarray(center, dtype=jnp.float32)
        self._build_ref_fn()

    # ---------- internal ----------
    def _build_ref_fn(self):
        assert self._start is not None, "Call set_center((x, y, z)) before building the reference."
        r = jnp.asarray(self.radius, dtype=jnp.float32)
        l = jnp.asarray(self.straight_length, dtype=jnp.float32)
        omega = jnp.asarray(self.omega, dtype=jnp.float32)
        dir_sign = jnp.sign(omega)  # +1 forward (CCW around arcs), -1 backward (CW)

        x0, y0, _ = self._start

        semicircle_len = jnp.pi * r
        seg_lens = jnp.array([l, semicircle_len, l, semicircle_len], dtype=jnp.float32)
        cum_lens = jnp.cumsum(seg_lens)
        total_len = cum_lens[-1]

        lap_time = 2.0 * jnp.pi / jnp.maximum(jnp.abs(omega), 1e-6)
        v = total_len / lap_time 

        two_pi = jnp.array(2.0 * jnp.pi, dtype=jnp.float32)

        @jax.jit
        def ref_fn(t):
            """
            t: scalar or array
            returns [..., 6] = [x, y, yaw, x_dot, y_dot, yaw_dot]
            """
            t = jnp.asarray(t, dtype=jnp.float32)
            t_in = t
            t = jnp.atleast_1d(t)  

            phase = jnp.mod((jnp.abs(omega) * t) / two_pi, 1.0) 
            s = jnp.where(dir_sign >= 0, phase * total_len, (1.0 - phase) * total_len) 

            seg_idx = jnp.searchsorted(cum_lens, s, side="right")
            seg_idx = jnp.clip(seg_idx, 0, 3)

            prev_cum = jnp.where(seg_idx == 0, 0.0, cum_lens[seg_idx - 1])
            u = s - prev_cum  

            # Segment-wise position & yaw (yaw follows tangent)
            def pos_yaw_one(seg, u_loc):
                # Bottom straight (+x forward)
                def bottom():
                    xb = x0 + u_loc
                    yb = y0
                    yaw = jnp.where(dir_sign >= 0, 0.0, jnp.pi)  # forward: +x; backward: -x
                    return xb, yb, yaw

                # Right semicircle (centered at (x0 + l, y0 + r))
                def right_arc():
                    theta = -jnp.pi / 2.0 + (u_loc / semicircle_len) * jnp.pi  # forward: -π/2 -> +π/2
                    cx, cy = (x0 + l), (y0 + r)
                    xr = cx + r * jnp.cos(theta)
                    yr = cy + r * jnp.sin(theta)
                    yaw = theta + dir_sign * (jnp.pi / 2.0)
                    return xr, yr, yaw

                # Top straight (-x forward)
                def top():
                    xt = (x0 + l) - u_loc
                    yt = y0 + 2.0 * r
                    yaw = jnp.where(dir_sign >= 0, jnp.pi, 0.0)  # forward: -x; backward: +x
                    return xt, yt, yaw

                # Left semicircle (centered at (x0, y0 + r))
                def left_arc():
                    theta = jnp.pi / 2.0 + (u_loc / semicircle_len) * jnp.pi  # forward: +π/2 -> +3π/2
                    cx, cy = x0, (y0 + r)
                    xl = cx + r * jnp.cos(theta)
                    yl = cy + r * jnp.sin(theta)
                    yaw = theta + dir_sign * (jnp.pi / 2.0)
                    return xl, yl, yaw

                return jax.lax.switch(seg, [bottom, right_arc, top, left_arc])

            x, y, yaw = jax.vmap(pos_yaw_one)(seg_idx, u)

            # Velocities: unit tangents scaled by v; flip by dir_sign for backward traversal
            def vel_one(seg, u_loc):
                def bottom():
                    return v * dir_sign, 0.0  
                def right_arc():
                    theta = -jnp.pi / 2.0 + (u_loc / semicircle_len) * jnp.pi
                    return dir_sign * v * (-jnp.sin(theta)), dir_sign * v * (jnp.cos(theta))
                def top():
                    return -v * dir_sign, 0.0  
                def left_arc():
                    theta = jnp.pi / 2.0 + (u_loc / semicircle_len) * jnp.pi
                    return dir_sign * v * (-jnp.sin(theta)), dir_sign * v * (jnp.cos(theta))
                return jax.lax.switch(seg, [bottom, right_arc, top, left_arc])

            x_dot, y_dot = jax.vmap(vel_one)(seg_idx, u)

            yaw_rate_arc = (2.0 * jnp.pi) / lap_time  
            def yawdot_one(seg, _u):
                def bs(): return 0.0
                def rs(): return dir_sign * yaw_rate_arc
                def ts(): return 0.0
                def ls(): return dir_sign * yaw_rate_arc
                return jax.lax.switch(seg, [bs, rs, ts, ls])

            yaw_dot = jax.vmap(yawdot_one)(seg_idx, u)

            out = jnp.stack([x, y, yaw, x_dot, y_dot, yaw_dot], axis=-1)
            return out[0] if t_in.ndim == 0 else out

        self._ref_fn = ref_fn

    def get_ref_state(self, t):
        if self._ref_fn is None:
            raise ValueError("Call set_center((x, y, z)) before get_ref_state.")
        return self._ref_fn(t)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import numpy as np

    track_ref = MushrTrackReference(radius=1.5, straight_length=3.0, backwards=False)
    track_ref.set_center((0, 0, 0))
    
    t = np.linspace(0, 400, 400)
    
    states = track_ref.get_ref_state(t)
    
    x = states[:, 0]
    y = states[:, 1]
    yaw = states[:, 2]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.plot(x, y, 'b-', linewidth=2, label='Track Path', alpha=0.3)

    r = track_ref.radius
    l = track_ref.straight_length
    
    # Left semicircle
    theta_left = np.linspace(-np.pi/2, np.pi/2, 50)
    x_left = r * np.cos(theta_left)
    y_left = r * np.sin(theta_left)
    ax.plot(x_left, y_left, 'k--', alpha=0.5, linewidth=1)
    
    # Right semicircle
    theta_right = np.linspace(np.pi/2, 3*np.pi/2, 50)
    x_right = l + r * np.cos(theta_right)
    y_right = r * np.sin(theta_right)
    ax.plot(x_right, y_right, 'k--', alpha=0.5, linewidth=1)
    
    # Straight lines
    ax.plot([0, l], [r, r], 'k--', alpha=0.5, linewidth=1)  # top
    ax.plot([l, 0], [-r, -r], 'k--', alpha=0.5, linewidth=1)  # bottom
    
    vehicle_size = 0.2
    vehicle_triangle = np.array([[-vehicle_size, 0], [vehicle_size, 0], [0, vehicle_size]])
    
    vehicle_pos, = ax.plot([], [], 'ro', markersize=10, label='Vehicle')
    vehicle_arrow, = ax.plot([], [], 'r-', linewidth=3)

    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_title('Track Reference Trajectory Animation')
    ax.axis('equal')
    ax.grid(True)
    ax.legend()
    
    ax.set_xlim(-r-0.5, l+r+0.5)
    ax.set_ylim(-r-0.5, r+0.5)
    
    def animate(frame):
        vehicle_pos.set_data([x[frame]], [y[frame]])

        current_yaw = yaw[frame]
        arrow_length = 0.3
        arrow_x = [x[frame], x[frame] + arrow_length * np.cos(current_yaw)]
        arrow_y = [y[frame], y[frame] + arrow_length * np.sin(current_yaw)]
        vehicle_arrow.set_data(arrow_x, arrow_y)
        
        return vehicle_pos, vehicle_arrow
    
    anim = animation.FuncAnimation(fig, animate, frames=len(t), 
                                  interval=50, blit=True, repeat=True)
    
    print("Saving animation as video...")
    anim.save('track_animation.mp4', writer='ffmpeg', fps=20, dpi=100)
    print("Video saved as 'track_animation.mp4'")
    
    plt.savefig("mushr_track_ref.png")
    
    print(f"Track dimensions: radius={track_ref.radius:.1f}, straight_length={track_ref.straight_length:.1f}")
    print(f"Total width: {2*track_ref.radius + track_ref.straight_length:.1f}")
    print(f"Total height: {2*track_ref.radius:.1f}")
    print(f"Start position: ({x[0]:.2f}, {y[0]:.2f})")
    print(f"End position: ({x[-1]:.2f}, {y[-1]:.2f})")
    
    plt.show()