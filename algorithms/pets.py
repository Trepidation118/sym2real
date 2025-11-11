# Environment setup (must be before other imports)
import os
os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"
os.environ["MUJOCO_GL"] = "egl"

# JAX configuration to avoid fork issues
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import time
import shutil
import random
from itertools import cycle

import numpy as np
import jax
import imageio
from jax import config

# Local imports - utilities
from sym2real.util.common import (
    create_replay_buffer,
    rollout_agent_trajectories,
    step_env_and_add_to_buffer,
    create_one_dim_tr_model,
    create_controller,
    train_model_and_save_model_and_data,
    evaluate
)
from sym2real.util.logger import Logger
from sym2real.util.video import VideoRecorder

import sym2real.envs
from sym2real.controllers import (
    TrajectoryPlanningAgent, RandomAgent,
    reference_trajectories as ref_traj,
)
from sym2real.dynamics_model.model_trainer import JAXModelTrainer

import IPython; e = IPython.embed;

RESULTS_LOG_NAME = "results"
EVAL_LOG_FORMAT = [
    ("env_step", "S", "int"),
    ("episode_reward", "R", "float"),
    ("model_update_time", "T", "float"),
]

def _iter_reference_classes(env):
    # Cycle through hover / circle / lemniscate.
    if "CF2" in env.unwrapped.spec.id:
        refs = [
            (ref_traj.SetpointReference(), "hover"),
            (ref_traj.CrazyflieCircleReference(), "circle"),
            (ref_traj.CrazyflieLemniscateReference(), "lemniscate"),
        ]
    elif "Mushr" in env.unwrapped.spec.id:
        refs = [
            (ref_traj.SetpointReference(), "hover"),
            (ref_traj.MushrCircleReference(), "circle"),
            # (ref_traj.MushrLemniscateReference(), "lemniscate"),
            # (ref_traj.MushrTrackReference(), "track"),
        ]
        
    while True:
        for ref, ref_type in refs:
            yield ref, ref_type

def train(env, eval_env, cfg):
    
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    jax_rng = jax.random.PRNGKey(cfg.seed)

    # create replay buffer

    replay_buffer = create_replay_buffer(
        cfg,
        obs_shape=env.observation_space.shape,
        act_shape=env.action_space.shape,
        rng = np.random.default_rng(seed=cfg.seed)
    )
    
    # create dynamics model

    dynamics_model = create_one_dim_tr_model(cfg=cfg, 
                                             obs_shape=env.observation_space.shape, 
                                             act_shape=env.action_space.shape,
                                             )
    
    # controller
    controller = create_controller(
        cfg=cfg,
        env=env,
        dynamics_model=dynamics_model
    )
    
    eval_controller = create_controller(
        cfg=cfg,
        env=env,
        dynamics_model=dynamics_model
    )
    ref_cycle = _iter_reference_classes(env)
    ref_class, ref_type = next(ref_cycle)
    agent = TrajectoryPlanningAgent(controller,
                                    reference_class=ref_class)

    eval_agent = TrajectoryPlanningAgent(eval_controller, 
                                            reference_class=ref_class)
        
    work_dir = os.getcwd()
    logger = Logger(work_dir)
    logger.register_group(
        RESULTS_LOG_NAME, EVAL_LOG_FORMAT, color="green"
    )
    
    
    if "Residual" in cfg.dynamics_model["_target_"]:
        rew,  _, costs, costs_std = evaluate(eval_env,
                            eval_agent, 
                            cfg,
                            num_episodes=10,
                            record_vid=True,
                            video_dir=work_dir)
        # exit()
        logger.log_data(
            RESULTS_LOG_NAME,
            {"env_step": 0, 
             "episode_reward": rew, 
             "episode_pos_mse": costs, 
             "total_model_update_time": 0,},
        )

        enable_spearman = dynamics_model.model.enable_spearman

    print("Residual training...", "Residual" in cfg.dynamics_model["_target_"])
    # video_recorder = VideoRecorder(work_dir)
    # video_recorder.init(enabled=True)
    # exit()
    
    _, num_trajectories = rollout_agent_trajectories(
        env=env,
        steps_or_trials_to_collect=1,
        agent = agent if "Residual" in cfg.dynamics_model["_target_"] else RandomAgent(env),
        agent_kwargs={},
        replay_buffer=replay_buffer,
        seed=cfg.seed,
        collect_full_trajectories=True,
        # video_recorder = video_recorder,
        cfg=cfg    
    )

    intial_samples = replay_buffer.num_stored; print("# samples stored", replay_buffer.num_stored)
    
    model_trainer = JAXModelTrainer(model=dynamics_model,
                            logger=logger)
    

    env_steps = 0

    if "MLP" in cfg.dynamics_model._target_:
        optimizer = model_trainer.create_optimizer(model=dynamics_model.model,
                                                    learning_rate=cfg.overrides.get("model_lr", 1e-3),
                                                    weight_decay=cfg.overrides.get("model_wd", 1e-5),
                                                    eps=cfg.overrides.get("optim_eps", 1e-8))
    elif ("Residual" in cfg.dynamics_model._target_ and "MLP" in cfg.dynamics_model.model_b._target_):
        optimizer = model_trainer.create_optimizer(model=dynamics_model.model.model_B,
                                                    learning_rate=cfg.overrides.get("model_lr", 1e-3),
                                                    weight_decay=cfg.overrides.get("model_wd", 1e-5),
                                                    eps=cfg.overrides.get("optim_eps", 1e-8))
    else:
        optimizer = None
    
    total_model_update_time = 0.0
    
    # Main PETS loop
    while env_steps < cfg.overrides.num_steps:
        if env_steps != 0:
            num_trajectories += 1
            # video_recorder.save(f"sampled_trajectory_num{num_trajectories}_total_data={env_steps+intial_samples}.mp4")
        obs, _ = env.reset() 
        ref, ref_type = next(ref_cycle)
        env.reference_type = ref_type
        if ref_type == "hover":
            ref.set_center(cfg.overrides.hover_position)
        else:
            ref.set_center(obs[:3])
        agent.set_reference(ref)
        terminated = False
        total_reward = 0.0
        steps_trial = 0

        while not terminated:

            # --------------- Model Training -----------------
            if steps_trial % cfg.overrides.model_update_freq == 0:
                # video_recorder.init(enabled=True)
                print("Training model")
                start_time = time.time()
                save_dir = train_model_and_save_model_and_data(
                    dynamics_model,
                    model_trainer,
                    cfg,
                    optimizer,
                    replay_buffer,
                    work_dir=work_dir,
                    env_steps=env_steps+intial_samples,
                )
                update_time = time.time() - start_time
                total_model_update_time += update_time
                print(f"Model training done in {update_time:.2f} seconds")

                agent.reset()
                agent.controller.update_model(dynamics_model)
                
            # --- Doing env step using the agent and adding to model dataset ---
            next_obs, reward, terminated, truncated, _ = step_env_and_add_to_buffer(
                env, obs, agent, {}, replay_buffer, steps_trial) 
            
            # video_recorder.record(env)

            
            if steps_trial % cfg.overrides.model_update_freq == 0:
                eval_agent.controller.update_model(dynamics_model)
                rew, std, cost, cost_std = evaluate(eval_env,
                                        eval_agent, 
                                        cfg,
                                        num_episodes=10,
                                        record_vid=True,
                                        video_dir=save_dir)
                logger.log_data(
                    RESULTS_LOG_NAME,
                    {
                        "env_step": env_steps+intial_samples,
                        "episode_reward": rew,
                        "episode_pos_mse": cost,
                        "total_model_update_time": total_model_update_time,
                    },
                )

            obs = next_obs
            total_reward += reward
            steps_trial += 1
            env_steps += 1
            
            if steps_trial == cfg.overrides.trial_length:
                break