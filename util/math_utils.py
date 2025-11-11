import numpy as np
# import torch

import jax
import jax.numpy as jnp

# torch.set_default_dtype(torch.float64)

import jax
import jax.numpy as jnp

_FLOAT_EPS = jnp.finfo(jnp.float32).eps
_EPS4 = 1e-6  # small threshold to detect gimbal lock

@jax.jit
def quat2mat(quat):
    quat = jnp.asarray(quat)
    assert quat.shape[-1] == 4, f"Invalid shape quat {quat.shape}"

    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    Nq = jnp.sum(quat * quat, axis=-1)
    s = 2.0 / (Nq + _FLOAT_EPS)

    X, Y, Z = x * s, y * s, z * s
    wX, wY, wZ = w * X, w * Y, w * Z
    xX, xY, xZ = x * X, x * Y, x * Z
    yY, yZ = y * Y, y * Z
    zZ = z * Z

    mat = jnp.zeros(quat.shape[:-1] + (3, 3))
    mat = mat.at[..., 0, 0].set(1.0 - (yY + zZ))
    mat = mat.at[..., 0, 1].set(xY - wZ)
    mat = mat.at[..., 0, 2].set(xZ + wY)
    mat = mat.at[..., 1, 0].set(xY + wZ)
    mat = mat.at[..., 1, 1].set(1.0 - (xX + zZ))
    mat = mat.at[..., 1, 2].set(yZ - wX)
    mat = mat.at[..., 2, 0].set(xZ - wY)
    mat = mat.at[..., 2, 1].set(yZ + wX)
    mat = mat.at[..., 2, 2].set(1.0 - (xX + yY))

    eye = jnp.broadcast_to(jnp.eye(3), mat.shape)
    cond = (Nq > _FLOAT_EPS)[..., None, None]
    return jnp.where(cond, mat, eye)

@jax.jit
def mat2euler(mat):
    assert mat.shape[-2:] == (3, 3), f"Invalid shape matrix {mat.shape}"

    cy = jnp.sqrt(mat[..., 2, 2] ** 2 + mat[..., 1, 2] ** 2)
    condition = cy > _EPS4

    yaw = jnp.where(condition,
                    -jnp.arctan2(mat[..., 0, 1], mat[..., 0, 0]),
                    -jnp.arctan2(-mat[..., 1, 0], mat[..., 1, 1]))
    pitch = -jnp.arctan2(-mat[..., 0, 2], cy)
    roll = jnp.where(condition,
                     -jnp.arctan2(mat[..., 1, 2], mat[..., 2, 2]),
                     0.0)

    return jnp.stack([roll, pitch, yaw], axis=-1)

@jax.jit
def quat2euler(quat):
    return mat2euler(quat2mat(quat))


def gaussian_nll(
    pred_mean: jnp.ndarray,
    pred_logvar: jnp.ndarray,
    target: jnp.ndarray,
    reduce: bool = True,
) -> jnp.ndarray:
    """
    Negative log-likelihood for Gaussian distribution.

    Args:
        pred_mean (jnp.ndarray): The predicted mean.
        pred_logvar (jnp.ndarray): The predicted log variance.
        target (jnp.ndarray): The target value.
        reduce (bool): If `False`, the loss is returned without reducing.
            Defaults to `True`.

    Returns:
        jnp.ndarray: The negative log-likelihood.
    """
    # Compute L2 loss (squared error)
    l2 = (pred_mean - target) ** 2
    # Compute inverse variance
    inv_var = jnp.exp(-pred_logvar)
    # Compute losses
    losses = l2 * inv_var + pred_logvar
    # Reduce or return un-reduced losses
    if reduce:
        return jnp.mean(jnp.sum(losses, axis=1))
    return losses

# Quaternion routines adapted from rowan to use autograd
def qmultiply(q1, q2):
  # q2 is applied on q1
  return np.concatenate((
    np.array([q1[0] * q2[0]]), # w1w2
    q1[0] * q2[1:4] + q2[0] * q1[1:4] + np.cross(q1[1:4], q2[1:4])))
  
def qmultiply_jax(q1, q2):
  return jnp.concatenate((
    jnp.array([q1[0] * q2[0]]), # w1w2
    q1[0] * q2[1:4] + q2[0] * q1[1:4] + jnp.cross(q1[1:4], q2[1:4])))

def qconjugate(q):
  return np.concatenate((q[0:1],-q[1:4]))

def qrotate(q, v):
  quat_v = np.concatenate((np.array([0]), v))
  return qmultiply(q, qmultiply(quat_v, qconjugate(q)))[1:]

def qexp(q):
  norm = np.linalg.norm(q[1:4])
  e = np.exp(q[0])
  result_w = e * np.cos(norm)
  if np.isclose(norm, 0):
    result_v = np.zeros(3)
  else:
    result_v = e * q[1:4] / norm * np.sin(norm)
  return np.concatenate((np.array([result_w]), result_v))

def qintegrate(q, v, dt, frame='body'):
	quat_v = np.concatenate((np.array([0]), v*dt/2))
	if frame == 'body':
		return qmultiply(q, qexp(quat_v))		
	if frame == 'world':
		return qmultiply(qexp(quat_v), q)

def qnormalize(q):
  return q / np.linalg.norm(q)

def qstandardize(q):
	if q[0] < 0:
		q *= -1
	return q / np.linalg.norm(q)

def qtoR(q):
  q0 = q[0]
  q1 = q[1]
  q2 = q[2]
  q3 = q[3]

  # First row of the rotation matrix
  r00 = 2 * (q0 * q0 + q1 * q1) - 1
  r01 = 2 * (q1 * q2 - q0 * q3)
  r02 = 2 * (q1 * q3 + q0 * q2)

  # Second row of the rotation matrix
  r10 = 2 * (q1 * q2 + q0 * q3)
  r11 = 2 * (q0 * q0 + q2 * q2) - 1
  r12 = 2 * (q2 * q3 - q0 * q1)

  # Third row of the rotation matrix
  r20 = 2 * (q1 * q3 - q0 * q2)
  r21 = 2 * (q2 * q3 + q0 * q1)
  r22 = 2 * (q0 * q0 + q3 * q3) - 1

  # 3x3 rotation matrix
  rot_matrix = np.array([[r00, r01, r02], \
                         [r10, r11, r12], \
                         [r20, r21, r22]])

  return rot_matrix

def truncated_linear(
    min_x: float, max_x: float, min_y: float, max_y: float, x: float
) -> float:
    """Truncated linear function.

    Implements the following function:
        f1(x) = min_y + (x - min_x) / (max_x - min_x) * (max_y - min_y)
        f(x) = min(max_y, max(min_y, f1(x)))

    If max_x - min_x < 1e-10, then it behaves as the constant f(x) = max_y
    """
    if max_x - min_x < 1e-10:
        return max_y
    if x <= min_x:
        y: float = min_y
    else:
        dx = (x - min_x) / (max_x - min_x)
        dx = min(dx, 1.0)
        y = dx * (max_y - min_y) + min_y
    return y
  
def quaternion_to_euler_np(quaternion: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = quaternion[..., 0], quaternion[..., 1], quaternion[..., 2], quaternion[..., 3]
    roll = np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx**2 + qy**2))
    pitch = np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1.0, 1.0))
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
    return np.stack([roll, pitch, yaw], axis=-1)