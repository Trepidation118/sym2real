import pathlib
import pickle
from typing import Union
import jax.numpy as jnp
import numpy as np


class Normalizer:
    """Class that keeps a running mean and variance and normalizes data accordingly.

    The statistics kept are stored in JAX arrays.

    Args:
        in_size (int): the size of the data that will be normalized.
        dtype (jnp.dtype): the data type to use for the normalizer. Defaults to jnp.float32.
    """

    _STATS_FNAME = "env_stats.pickle"

    def __init__(self, in_size: int, dtype=jnp.float32):
        self.mean = jnp.zeros((1, in_size), dtype=dtype)
        self.std = jnp.ones((1, in_size), dtype=dtype)
        self.eps = 1e-12 if dtype == jnp.float64 else 1e-5
        self.dtype = dtype

    def update_stats(self, data: Union[np.ndarray, jnp.ndarray]):
        """Updates the stored statistics using the given data.

        Equivalent to `self.stats.mean = data.mean(0)` and `self.stats.std = data.std(0)`.

        Args:
            data (np.ndarray or jnp.ndarray): The data used to compute the statistics.
        """
        assert data.ndim == 2 and data.shape[1] == self.mean.shape[1]
        data = jnp.asarray(data, dtype=self.dtype)
        self.mean = jnp.mean(data, axis=0, keepdims=True)
        self.std = jnp.std(data, axis=0, keepdims=True)
        self.std = jnp.maximum(self.std, self.eps)

    def normalize(self, val: Union[float, np.ndarray, jnp.ndarray]) -> jnp.ndarray:
        """Normalizes the value according to the stored statistics.

        Equivalent to (val - mu) / sigma, where mu and sigma are the stored mean and
        standard deviation, respectively.

        Args:
            val (float, np.ndarray, or jnp.ndarray): The value to normalize.

        Returns:
            (jnp.ndarray): The normalized value.
        """
        val = jnp.asarray(val, dtype=self.dtype)
        return (val - self.mean) / self.std

    def denormalize(self, val: Union[float, np.ndarray, jnp.ndarray]) -> jnp.ndarray:
        """De-normalizes the value according to the stored statistics.

        Equivalent to sigma * val + mu, where mu and sigma are the stored mean and
        standard deviation, respectively.

        Args:
            val (float, np.ndarray, or jnp.ndarray): The value to de-normalize.

        Returns:
            (jnp.ndarray): The de-normalized value.
        """
        val = jnp.asarray(val, dtype=self.dtype)
        return self.std * val + self.mean

    def load(self, results_dir: Union[str, pathlib.Path]):
        """Loads saved statistics from the given path."""
        with open(pathlib.Path(results_dir) / self._STATS_FNAME, "rb") as f:
            stats = pickle.load(f)
            self.mean = jnp.asarray(stats["mean"], dtype=self.dtype)
            self.std = jnp.asarray(stats["std"], dtype=self.dtype)

    def save(self, save_dir: Union[str, pathlib.Path]):
        """Saves stored statistics to the given path."""
        save_dir = pathlib.Path(save_dir)
        with open(save_dir / self._STATS_FNAME, "wb") as f:
            pickle.dump(
                {
                    "mean": np.array(self.mean),
                    "std": np.array(self.std),
                },
                f,
            )
