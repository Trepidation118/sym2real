import jax
import jax.numpy as jnp
import gymnasium as gym
import sym2real.envs
import signal
import sys
import hydra
import omegaconf
import numpy as np

from sym2real.util.common import create_one_dim_tr_model
from sym2real.controllers.mpc import MPPIController
from sym2real.controllers.mpc import SplineMPPIController

from sym2real.controllers.reference_trajectories.setpoint_ref import SetpointReference
from sym2real.controllers.agent import TrajectoryPlanningAgent

import imageio
import time

import os
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully to avoid deadlocks."""
    print("\nReceived interrupt signal. Shutting down gracefully...")
    
    # Force cleanup of JAX GPU resources
    try:
        # Clear JAX compilation cache
        jax.clear_caches()
        # Force synchronization of GPU operations
        jax.device_get(jax.numpy.array([1.0]))
        print("✓ JAX GPU resources cleaned up")
    except Exception as e:
        print(f"⚠ JAX cleanup warning: {e}")
    
    # Force cleanup of Julia resources
    try:
        import pysr
        # PySR doesn't have explicit cleanup, but we can try to force garbage collection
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
        # For residual models, use format: model_a_dynamics_model_choice
        try:
            # Handle both string and object configs
            if isinstance(dynamics_model_config, str):
                # If it's a string, try to extract model_a from it
                if 'model_a' in dynamics_model_config:
                    # Simple string parsing to extract model_a value
                    import re
                    match = re.search(r"'model_a':\s*'([^']*)'", dynamics_model_config)
                    if match:
                        model_a_value = match.group(1)
                        return f"{model_a_value}_{dynamics_model_choice}"
            else:
                # If it's an object, access model_a directly
                if hasattr(dynamics_model_config, 'model_a') and dynamics_model_config.model_a:
                    return f"{dynamics_model_config.model_a}_{dynamics_model_choice}"
        except:
            pass
        # Fallback to original choice if anything fails
        return dynamics_model_choice
    else:
        return dynamics_model_choice
    
def sample_hover_position_from_env(env, seed):
    rng = np.random.default_rng(seed)  # Create local RNG with the given seed
    x = rng.uniform(env.unwrapped.xmin_range, env.unwrapped.xmax_range)
    y = rng.uniform(env.unwrapped.ymin_range, env.unwrapped.ymax_range)
    z = rng.uniform(env.unwrapped.zmin_range, env.unwrapped.zmax_range)
    return np.array([x, y, z])

# Register the custom resolvers
omegaconf.OmegaConf.register_new_resolver("clean_env_params", clean_env_params)
omegaconf.OmegaConf.register_new_resolver("get_dynamics_model_dir", get_dynamics_model_dir)

@hydra.main(config_path="../conf", config_name="main", version_base="1.1")
def run(cfg: omegaconf.DictConfig):
    
    record_video = False
    
    sim_env = gym.make(cfg.overrides.env, 
                       cfg=cfg,
                       render_mode="rgb_array",
                        )
    eval_env = gym.make(cfg.overrides.env,
                        cfg=cfg,
                        render_mode="rgb_array",
                        )

    dynamics_model = create_one_dim_tr_model(cfg=cfg, 
                                            obs_shape=sim_env.observation_space.shape,  
                                            act_shape=sim_env.action_space.shape,
                                            # model_dir="/home/el183/sym2real/.exp_results/01_from_scratch_oot/MushrCar-v0/hover/env_params_mass_0.027/seed_0/sym2real.dynamics_model.SymbolicPysr/2025.06.28:163602"
                                            model_dir="/home/el183/sym2real/.exp_results/01_from_scratch_oot/MushrCar-v0/hover/env_params_mass_0.027/seed_0/sym2real.dynamics_model.GaussianMLP/2025.06.28:163602/dynamics_model/mlp_model_w_dataset_size=40000"
                                            )

    if "CF2" in cfg.overrides.env:
        rollout_horizon_in_sec = 0.8
    elif "Mushr" in cfg.overrides.env:
        rollout_horizon_in_sec = 0.5
    else:
        raise ValueError(f"Invalid environment: {cfg.overrides.env}")
    
    controller = SplineMPPIController(env=sim_env,
                          horizon=int(rollout_horizon_in_sec/sim_env.unwrapped.dt),
                          dt=sim_env.unwrapped.dt,
                          num_samples=1024, 
                          model=dynamics_model,)
    
    reference_class = SetpointReference()
    if "Mushr" in cfg.overrides.env:
        reference_class.set_center(np.array([1,0,0.1]))
    else:
        reference_class.set_center(np.array([0.1,0.25,1.1]))
    
    agent = TrajectoryPlanningAgent(controller,
                                    reference_class=reference_class)
    agent.reset()
    obs, _ = sim_env.reset(seed=0)
    agent.act(t=0, obs=obs) # warm start
    
    init_obs_list = []
    success_flags = []

    results = []

    total_success_ct = 0
    total_number_of_episodes = 20
    hover_position = np.array([0.1,0.25,1.1])
    
    local_rng = np.random.default_rng(42)
    for i in range(int(total_number_of_episodes)):
        terminated, truncated = False, False
        seed = int(local_rng.integers(0, 2**32 - 1))
        if i < int(total_number_of_episodes/2):
            if "Mushr" in cfg.overrides.env:
                eval_env.unwrapped.xmin_range, eval_env.unwrapped.xmax_range = -1.0, -0.5 # test region
                sim_env.unwrapped.xmin_range, sim_env.unwrapped.xmax_range = -1.0, -0.5 # test region
        elif i >= int(total_number_of_episodes/2):
            if "Mushr" in cfg.overrides.env:
                eval_env.unwrapped.xmin_range, eval_env.unwrapped.xmax_range = 2.5, 3.0 # test region
                sim_env.unwrapped.xmin_range, sim_env.unwrapped.xmax_range = 2.5, 3.0 # test region
            elif "CF2" in cfg.overrides.env:
                eval_env.unwrapped.xmin_range, eval_env.unwrapped.xmax_range = -1.0, 1.0
                sim_env.unwrapped.xmin_range, sim_env.unwrapped.xmax_range = -1.0, 1.0
                eval_env.unwrapped.ymin_range, eval_env.unwrapped.ymax_range = -1.0, 1.0
                sim_env.unwrapped.ymin_range, sim_env.unwrapped.ymax_range = -1.0, 1.0
                # eval_env.unwrapped.xmin_range, eval_env.unwrapped.xmax_range = hover_position[0]-1, hover_position[0]+1 # test region
                # sim_env.unwrapped.xmin_range, sim_env.unwrapped.xmax_range = hover_position[0]-1, hover_position[0]+1# test region
                # eval_env.unwrapped.ymin_range, eval_env.unwrapped.ymax_range = hover_position[1]-1, hover_position[1]+1 # test region
                # sim_env.unwrapped.ymin_range, sim_env.unwrapped.ymax_range = hover_position[1]-1, hover_position[1]+1 # test region
                eval_env.unwrapped.zmin_range, eval_env.unwrapped.zmax_range = 0.5, 1.5
                sim_env.unwrapped.zmin_range, sim_env.unwrapped.zmax_range = 0.5, 1.5
                hover_position = sample_hover_position_from_env(eval_env, seed)
                print("setting test region")
                print("hover_position", hover_position)
            else:
                raise ValueError(f"Invalid environment: {cfg.overrides.env}")
        
        # import IPython; IPython.embed(); exit()
        obs, _ = eval_env.reset()
        init_obs = obs.copy()
        print("at episode", i, "init pos", init_obs[:3])

        t = 0   
        episode_reward = 0
        
        step_ct = 0
        success_ct = 0
        frames = []
        # dynamics_model.model.initial_update = False
        # reference_class.set_center(hover_position)
        while not (terminated or truncated):
            start = time.time()
            action, _ = agent.act(t=t, obs=obs)
            end = time.time()
            # print("time", end-start)
            # print("action", action)
            next_obs, reward, terminated, truncated, info = eval_env.step(action)
            if "CF2" in cfg.overrides.env:
                goal_threshold = np.linalg.norm(next_obs[:3] - hover_position) < 0.1
            elif "Mushr" in cfg.overrides.env:
                goal_threshold = np.linalg.norm(next_obs[:2] - np.array([1,0])) < 0.1
            else:
                raise ValueError(f"Invalid environment: {cfg.overrides.env}")
            
            if goal_threshold:
                success_ct += 1
            
            step_ct += 1
            obs = next_obs
            episode_reward += reward
            if record_video:
                frame = eval_env.render()
                frames.append(frame)
            t+= 1
            
        if record_video:
            video_dir="/home/el183/sym2real/.videos"
            video_filename = f"{video_dir}/{cfg.overrides.env}_{i}.mp4"
            imageio.mimsave(video_filename, frames, fps=1/eval_env.unwrapped.dt)
            print(f"Video saved as {video_filename}")
            
        if success_ct > 50:
            total_success_ct += 1
            print("Success!")
        else:
            print("Failed!")
        
        print("Episode reward:", episode_reward)
        print("Episode length:", t)
        
        init_obs_list.append(init_obs)
        success_flags.append(success_ct > 100)  # True if successful
        
        results.append({
            "episode": i,
            "goal_position": hover_position.tolist(),
            "init_position": init_obs[:3].tolist(),
            "success": success_ct > 50
        })


    print("Success rate:", total_success_ct / total_number_of_episodes)
    
    import json
    log_dir = "/home/el183/sym2real/.logs"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{cfg.overrides.env}_{cfg.dynamics_model._target_}_ood_test_results.json")

    with open(log_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"✓ Results saved to {log_path}")

    
    # import matplotlib.pyplot as plt

    # init_obs_array = np.array(init_obs_list)
    # success_flags = np.array(success_flags)

    # # Assume position is in first two obs dims
    # x = init_obs_array[:, 0]
    # y = init_obs_array[:, 1]

    # # Plot
    # plt.figure(figsize=(6, 6))
    # plt.fill_betweenx(y=[-1, 1], x1=-1.0, x2=-0.5, color=[0.95, 0.95, 0.6, 1], alpha=1)
    # plt.fill_betweenx(y=[-1, 1], x1=2.5, x2=3.0, color=[0.9, 0.65, 0.95, 1])
    # for i in range(len(x)):
    #     marker = "✔" if success_flags[i] else "✖"
    #     color = "green" if success_flags[i] else "red"
    #     plt.text(x[i], y[i], marker, fontsize=14, color=color, ha='center', va='center')


    # plt.xlabel("x")
    # plt.ylabel("y")
    # # plt.title("MLP Model")
    # plt.axis("equal")
    # plt.xlim(-1.5, 3.5)
    # plt.ylim(-1.5, 1.5)
    # plt.grid(True)
    # plt.tight_layout(pad=0.2)
    # plt.savefig("/home/el183/sym2real/.figs/oot_success_plot_pysr.png", dpi=350)
    # plt.show()


run()