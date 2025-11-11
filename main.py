import os

os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true --xla_gpu_force_compilation_parallelism=1 --xla_gpu_use_cudnn_conv_algorithm_picker=false"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

# GPU threading controls to prevent deadlocks
os.environ["XLA_GPU_STRICT_CONV_ALGORITHM_PICKER"] = "true"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["MUJOCO_GL"] = "egl"
os.environ["JAX_PLATFORM_NAME"] = "gpu"

# Julia threading configuration
os.environ["JULIA_NUM_THREADS"] = "1"
os.environ["JULIA_THREADS"] = "1"

import signal
import sys
import hydra
import numpy as np
import omegaconf
import gymnasium as gym
import sym2real.envs
from sym2real.algorithms import pets 

import jax

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully to avoid deadlocks."""
    print("\nReceived interrupt signal. Shutting down gracefully...")
    
    # Force cleanup of JAX GPU resources
    try:
        jax.clear_caches()
        jax.device_get(jax.numpy.array([1.0]))
        print("✓ JAX GPU resources cleaned up")
    except Exception as e:
        print(f"⚠ JAX cleanup warning: {e}")
    
    # Force cleanup of Julia resources
    try:
        import pysr
        import gc
        gc.collect()
        print("✓ Julia resources cleaned up")
    except Exception as e:
        print(f"⚠ Julia cleanup warning: {e}")
    
    print("Cleanup complete. Exiting...")
    sys.exit(0)

# Register signal handler
signal.signal(signal.SIGINT, signal_handler)

# Custom Hydra resolver for clean env_params strings
def clean_env_params(env_params):
    """Convert env_params dict to clean string without quotes/spaces"""
    return "_".join(f"{k}_{v}" for k, v in env_params.items())

# Custom Hydra resolver for dynamics model directory names
def get_dynamics_model_dir(dynamics_model_choice, dynamics_model_config):
    """Generate appropriate directory name for dynamics model, handling residual models specially"""
    if dynamics_model_choice.startswith("residual"):
        try:
            if isinstance(dynamics_model_config, str):
                if 'model_a' in dynamics_model_config:
                    import re
                    match = re.search(r"'model_a':\s*'([^']*)'", dynamics_model_config)
                    if match:
                        model_a_value = match.group(1)
                        return f"{model_a_value}_{dynamics_model_choice}"
            else:
                if hasattr(dynamics_model_config, 'model_a') and dynamics_model_config.model_a:
                    return f"{dynamics_model_config.model_a}_{dynamics_model_choice}"
        except:
            pass
        return dynamics_model_choice
    else:
        return dynamics_model_choice

# Register the custom resolvers
omegaconf.OmegaConf.register_new_resolver("clean_env_params", clean_env_params)
omegaconf.OmegaConf.register_new_resolver("get_dynamics_model_dir", get_dynamics_model_dir)

@hydra.main(config_path="conf", config_name="main", version_base="1.1")
def run(cfg: omegaconf.DictConfig):
    env = gym.make(cfg.overrides.env, 
                   cfg = cfg,
                   render_mode = "rgb_array",
                   )

    eval_env = gym.make(cfg.overrides.env, 
                        cfg = cfg,
                        )
    
    if cfg.algorithm.name == "pets":
        return pets.train(env, eval_env, cfg)
    
if __name__ == "__main__":
    run()