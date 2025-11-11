from typing import Sequence, Type, Optional, Union, Dict, Callable, Tuple, List, cast, Any
import pathlib
import omegaconf
import gymnasium as gym
import numpy as np
import time
import hydra
import os
import imageio

from sym2real.dynamics_model.one_dim_tr_model import OneDTransitionRewardModel
from sym2real.controllers.agent import TrajectoryPlanningAgent

from sym2real.controllers.agent import BaseAgent
from sym2real.util.replay_buffer import ReplayBuffer, TransitionBatch, TransitionIterator, BootstrapIterator
import jax
import IPython; e = IPython.embed;

from sym2real.controllers.reference_trajectories.setpoint_ref import SetpointReference
from sym2real.controllers.reference_trajectories.cf_circle_ref import CrazyflieCircleReference
from sym2real.controllers.reference_trajectories.cf_lemniscate_ref import CrazyflieLemniscateReference
from sym2real.controllers.reference_trajectories.mushr_circle_ref import MushrCircleReference
from sym2real.controllers.reference_trajectories.mushr_lemniscate_ref import MushrLemniscateReference
from sym2real.controllers.reference_trajectories.mushr_oval_ref import MushrTrackReference

# Force single GPU usage before any JAX imports
if "XLA_PYTHON_CLIENT_DEVICE_COUNT" not in os.environ:
    os.environ["XLA_PYTHON_CLIENT_DEVICE_COUNT"] = "1"

import jax

def evaluate(env, agent, cfg, num_episodes=9, record_vid=True, video_dir=None):
    rewards = []
    mpc_costs = []
    local_rng = np.random.default_rng(42)
    
    previous_ref_type = None  # Track the previous reference type

    for i in range(num_episodes):

        # === Select reference class based on environment type ===
        if "CF2" in env.unwrapped.spec.id:
            if i < int(num_episodes / 3):
                reference_class = SetpointReference()
                ref_type = "hover"
            elif i < 2 * int(num_episodes / 3):
                reference_class = CrazyflieCircleReference()
                ref_type = "circle"
            else:
                reference_class = CrazyflieLemniscateReference()
                ref_type = "lemniscate"

        elif "Mushr" in env.unwrapped.spec.id:
            if i < int(num_episodes / 2):
                reference_class = MushrCircleReference()
                ref_type = "circle"
            else:
                reference_class = SetpointReference()
                ref_type = "hover"
        
        # Record video only when reference type changes
        record = record_vid and (ref_type != previous_ref_type)
        previous_ref_type = ref_type
        
        total_reward = 0.0
        env.reference_type = ref_type

        seed = int(local_rng.integers(0, 2**32 - 1))
        obs, _ = env.reset(seed=seed)

        if ref_type == "hover":
            reference_class.set_center(cfg.overrides.hover_position)
        else:
            reference_class.set_center(obs[:3])
        # reference_class.set_center(obs[:3])
        agent.set_reference(reference_class)
        agent.reset()
        steps_trial = 0
        frames = []
        costs = 0.0
        
        while steps_trial < cfg.overrides.trial_length:
            if record:
                frame = env.render()
                frames.append(frame)
            
            action, reference = agent.act(t=steps_trial, obs=obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            if "CF2" in env.unwrapped.spec.id:
                costs += np.linalg.norm(next_obs[:3] - reference[:3])
            elif "Mushr" in env.unwrapped.spec.id:
                costs += np.linalg.norm(next_obs[:2] - reference[:2])
                    
            obs = next_obs
            total_reward += reward
            steps_trial += 1

            if steps_trial >= cfg.overrides.trial_length:
                break
        
        if record:
            video_filename = f"{video_dir}/{cfg.overrides.env}_{i}.mp4"
            imageio.mimsave(video_filename, frames, fps=1/env.unwrapped.dt)
            print(f"Video saved as {video_filename}")
        
        rewards.append(total_reward)
        mpc_costs.append(costs / steps_trial)
        print(f"Episode {i}: Reward = {total_reward:.2f}, Position MSE = {costs/steps_trial:.2f}, Steps = {steps_trial}")
    return np.mean(rewards), np.std(rewards), np.mean(mpc_costs), np.std(mpc_costs)


def train_model_and_save_model_and_data(model, 
                                        model_trainer, 
                                        cfg, 
                                        optimizer,
                                        replay_buffer, 
                                        env_steps,
                                        work_dir=None,
                                        callback: Optional[Callable] = None,
                                        ):
    
    if "MLP" in cfg.dynamics_model._target_ \
        or ( "Residual" in cfg.dynamics_model._target_ and "MLP" in cfg.dynamics_model.model_b._target_):
            
        # get training and validation datasets
        dataset_train, dataset_val = get_basic_buffer_iterators(
            replay_buffer,
            cfg.overrides.model_batch_size,
            cfg.overrides.validation_ratio,
            ensemble_size=len(model),
            shuffle_each_epoch=True,
            bootstrap_permutes=cfg.overrides.get("bootstrap_permutes", False),
        )
        
        print("mlp training start")
        # import IPython; IPython.embed(); exit()
        if hasattr(model, "update_normalizer"):
            model.update_normalizer(replay_buffer.get_all())

        train_losses, val_scores = model_trainer.train_mlp(
            dataset_train,
            dataset_val=dataset_val,
            optimizer=optimizer,
            num_epochs=cfg.overrides.get("num_epochs_train_model", None),
            patience=cfg.overrides.get("patience", 1),
            improvement_threshold=cfg.overrides.get("improvement_threshold", 0.01),
            evaluate=True,
            callback=callback,
            seed=cfg.seed
        )
        print("mlp training end")
        # create dynamics model directory if it does not exist
        dynamics_model_dir = f"{work_dir}/dynamics_model"
        if not os.path.exists(dynamics_model_dir):
            os.makedirs(dynamics_model_dir)
            
        save_dir = os.path.join(dynamics_model_dir, f"mlp_model_w_dataset_size_{env_steps}")
        os.makedirs(save_dir, exist_ok=True)
        replay_buffer.save(save_dir)
        model_trainer.model.save(save_dir)
        
        # copy the latest savedir info to curr
        curr_save_dir = os.path.join(dynamics_model_dir, "curr")
        if not os.path.exists(curr_save_dir):
            os.makedirs(curr_save_dir)
        replay_buffer.save(curr_save_dir)
        model_trainer.model.save(curr_save_dir)
        
        return save_dir

    elif "Symbolic" in cfg.dynamics_model._target_ \
            or ( "Residual" in cfg.dynamics_model._target_ and "Symbolic" in cfg.dynamics_model.model_b._target_):
        save_dir = model_trainer.train_symbolic_regression(
            replay_buffer=replay_buffer,
            dynamics_model=model,
            env_steps=env_steps,
            work_dir=work_dir
        )
        
        return save_dir
    
def get_basic_buffer_iterators(
    replay_buffer: ReplayBuffer,
    batch_size: int,
    val_ratio: float,
    ensemble_size: int = 1,
    shuffle_each_epoch: bool = True,
    bootstrap_permutes: bool = False,
) -> Tuple[TransitionIterator, Optional[TransitionIterator]]:
    """Returns training/validation iterators for the data in the replay buffer.

    Args:
        replay_buffer (:class:`mbrl.util.ReplayBuffer`): the replay buffer from which
            data will be sampled.
        batch_size (int): the batch size for the iterators.
        val_ratio (float): the proportion of data to use for validation. If 0., the
            validation buffer will be set to ``None``.
        ensemble_size (int): the size of the ensemble being trained.
        shuffle_each_epoch (bool): if ``True``, the iterator will shuffle the
            order each time a loop starts. Otherwise the iteration order will
            be the same. Defaults to ``True``.
        bootstrap_permutes (bool): if ``True``, the bootstrap iterator will create
            the bootstrap data using permutations of the original data. Otherwise
            it will use sampling with replacement. Defaults to ``False``.

    Returns:
        (tuple of :class:`mbrl.replay_buffer.TransitionIterator`): the training
        and validation iterators, respectively.
    """
    data = replay_buffer.get_all(shuffle=False)
    val_size = int(replay_buffer.num_stored * val_ratio)
    train_size = replay_buffer.num_stored - val_size
    train_data = data[:train_size]
    train_iter = BootstrapIterator(
        train_data,
        batch_size,
        ensemble_size,
        shuffle_each_epoch=shuffle_each_epoch,
        permute_indices=bootstrap_permutes,
        rng=replay_buffer.rng,
    )

    val_iter = None
    if val_size > 0:
        val_data = data[train_size:]
        val_iter = TransitionIterator(
            val_data, batch_size, shuffle_each_epoch=False, rng=replay_buffer.rng
        )

    return train_iter, val_iter

def create_one_dim_tr_model(
    cfg: omegaconf.DictConfig,
    obs_shape: Tuple[int, ...],
    act_shape: Tuple[int, ...],
    model_dir: Optional[Union[str, pathlib.Path]] = None,
):
    """Creates a 1-D transition reward model from a given configuration.

    This function uses JAX and Hydra to instantiate and configure the dynamics model,
    wrapping it into a custom `OneDTransitionRewardModel`.

    Args:
        cfg (omegaconf.DictConfig): The configuration to read.
        obs_shape (tuple of ints): The shape of the observations.
        act_shape (tuple of ints): The shape of the actions.
        model_dir (str or pathlib.Path, optional): Path to the directory containing
            saved model weights and normalization stats. Defaults to None.

    Returns:
        OneDTransitionRewardModel: The initialized dynamics model.
    """
    model_cfg = cfg.dynamics_model

    # Handle ensembles by accessing `member_cfg`
    if "BasicEnsemble" in hydra.utils._locate(model_cfg._target_).__name__:
        model_cfg = model_cfg.member_cfg

    # Set input and output sizes based on observation and action shapes
    if model_cfg.get("in_size") is None:
        model_cfg.in_size = obs_shape[0] + (act_shape[0] if act_shape else 1)
    if model_cfg.get("out_size") is None:
        model_cfg.out_size = obs_shape[0] 

    # Instantiate the base model using Hydra
    model = hydra.utils.instantiate(cfg.dynamics_model)

    # Handle optional observation processing function
    name_obs_process_fn = cfg.overrides.get("obs_process_fn", None)
    if name_obs_process_fn:
        obs_process_fn = hydra.utils.get_method(cfg.overrides.obs_process_fn)
    else:
        obs_process_fn = None

    # Wrap the model in a JAX-compatible OneDTransitionRewardModel
    dynamics_model = OneDTransitionRewardModel(
        model=model,
        normalize=cfg.algorithm.normalize,
        normalize_double_precision=cfg.algorithm.get("normalize_double_precision", False),
        obs_process_fn=obs_process_fn,
        num_elites=cfg.overrides.get("num_elites", None),
    )

    # Load model parameters and normalization stats if provided
    if model_dir:
        dynamics_model.load(model_dir)

    return dynamics_model

def create_controller(
    cfg: omegaconf.DictConfig,
    env,
    dynamics_model,
):
    """Creates a controller from a given configuration.

    This function uses Hydra to instantiate and configure the controller.

    Args:
        cfg (omegaconf.DictConfig): The configuration to read.
        env: The environment.
        dynamics_model: The dynamics model to use for planning.

    Returns:
        Controller: The initialized controller.
    """
    controller_cfg = cfg.controller.copy()
    
    # Calculate horizon in steps from overrides
    rollout_horizon_in_sec = cfg.overrides.rollout_horizon_in_sec
    horizon = int(rollout_horizon_in_sec / env.unwrapped.dt)
    
    # Instantiate the controller using Hydra
    controller = hydra.utils.instantiate(
        controller_cfg,
        env=env,
        horizon=horizon,
        dt=env.unwrapped.dt,
        model=dynamics_model,
    )

    return controller

def create_replay_buffer(
    cfg: omegaconf.DictConfig,
    obs_shape: Sequence[int],
    act_shape: Sequence[int],
    obs_type: Type = np.float32,
    action_type: Type = np.float32,
    reward_type: Type = np.float32,
    load_dir: Optional[Union[str, pathlib.Path]] = None,
    collect_trajectories: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> ReplayBuffer:
    """Creates a replay buffer from a given configuration.

    The configuration should be structured as follows::

        -cfg
          -algorithm
            -dataset_size (int, optional): the maximum size of the train dataset/buffer
          -overrides
            -num_steps (int, optional): how many steps to take in the environment
            -trial_length (int, optional): the maximum length for trials. Only needed if
                ``collect_trajectories == True``.

    The size of the replay buffer can be determined by either providing
    ``cfg.algorithm.dataset_size``, or providing ``cfg.overrides.num_steps``.
    Specifying dataset set size directly takes precedence over number of steps.

    Args:
        cfg (omegaconf.DictConfig): the configuration to use.
        obs_shape (Sequence of ints): the shape of observation arrays.
        act_shape (Sequence of ints): the shape of action arrays.
        obs_type (type): the data type of the observations (defaults to np.float32).
        action_type (type): the data type of the actions (defaults to np.float32).
        reward_type (type): the data type of the rewards (defaults to np.float32).
        load_dir (optional str or pathlib.Path): if provided, the function will attempt to
            populate the buffers from "load_dir/replay_buffer.npz".
        collect_trajectories (bool, optional): if ``True`` sets the replay buffers to collect
            trajectory information. Defaults to ``False``.
        rng (np.random.Generator, optional): a random number generator when sampling
            batches. If None (default value), a new default generator will be used.

    Returns:
        (:class:`mbrl.replay_buffer.ReplayBuffer`): the replay buffer.
    """
    dataset_size = (
        cfg.algorithm.get("dataset_size", None) if "algorithm" in cfg else None
    )
    if not dataset_size:
        dataset_size = cfg.overrides.num_steps
    maybe_max_trajectory_len = None
    if collect_trajectories:
        if cfg.overrides.trial_length is None:
            raise ValueError(
                "cfg.overrides.trial_length must be set when "
                "collect_trajectories==True."
            )
        maybe_max_trajectory_len = cfg.overrides.trial_length

    replay_buffer = ReplayBuffer(
        dataset_size,
        obs_shape,
        act_shape,
        obs_type=obs_type,
        action_type=action_type,
        reward_type=reward_type,
        rng=rng,
        max_trajectory_length=maybe_max_trajectory_len,
    )

    if load_dir:
        load_dir = pathlib.Path(load_dir)
        replay_buffer.load(str(load_dir))

    return replay_buffer

def rollout_agent_trajectories(
    env: gym.Env,
    steps_or_trials_to_collect: int,
    agent: BaseAgent,
    agent_kwargs: Dict,
    trial_length: Optional[int] = None,
    callback: Optional[Callable] = None,
    replay_buffer: Optional[ReplayBuffer] = None,
    collect_full_trajectories: bool = False,
    agent_uses_low_dim_obs: bool = False,
    seed: Optional[int] = None,
    video_recorder: Optional[str] = None,
    cfg=None
) -> List[float]:
    """Rollout agent trajectories in the given environment.

    Rollouts trajectories in the environment using actions produced by the given agent.
    Optionally, it stores the saved data into a replay buffer.

    Args:
        env (gym.Env): the environment to step.
        steps_or_trials_to_collect (int): how many steps of the environment to collect. If
            ``collect_trajectories=True``, it indicates the number of trials instead.
        agent (:class:`mbrl.planning.Agent`): the agent used to generate an action.
        agent_kwargs (dict): any keyword arguments to pass to `agent.act()` method.
        trial_length (int, optional): a maximum length for trials (env will be reset regularly
            after this many number of steps). Defaults to ``None``, in which case trials
            will end when the environment returns ``terminated=True`` or ``truncated=True``.
        callback (callable, optional): a function that will be called using the generated
            transition data `(obs, action. next_obs, reward, terminated, truncated)`.
        replay_buffer (:class:`mbrl.util.ReplayBuffer`, optional):
            a replay buffer to store data to use for training.
        collect_full_trajectories (bool): if ``True``, indicates that replay buffers should
            collect full trajectories. This only affects the split between training and
            validation buffers. If ``collect_trajectories=True``, the split is done over
            trials (full trials in each dataset); otherwise, it's done across steps.
        agent_uses_low_dim_obs (bool): only valid if env is of type
            :class:`mbrl.env.MujocoGymPixelWrapper` and replay_buffer is not ``None``.
            If ``True``, instead of passing the obs
            produced by env.reset/step to the agent, it will pass
            obs = env.get_last_low_dim_obs(). This is useful for rolling out an agent
            trained with low dimensional obs, but collect pixel obs in the replay buffer.

    Returns:
        (list(float)): Total rewards obtained at each complete trial.
    """
    if (
        replay_buffer is not None
        and replay_buffer.stores_trajectories
        and not collect_full_trajectories
    ):
        # Might be better as a warning but it's possible that users will miss it.
        raise RuntimeError(
            "Replay buffer is tracking trajectory information but "
            "collect_trajectories is set to False, which will result in "
            "corrupted trajectory data."
        )

    step = 0
    trial = 0
    total_rewards: List[float] = []
    local_rng = np.random.default_rng(seed)
    while True:
        obs, info = env.reset(seed=seed)
        agent.reset()
        if isinstance(agent, TrajectoryPlanningAgent):
            if cfg.overrides.reference_type == "hover":
                agent.reference_class.set_center(cfg.overrides.hover_position)
            else:
                agent.reference_class.set_center(obs[:3])
        terminated = False
        truncated = False
        total_reward = 0.0

        steps_trial = 0
        while not terminated and not truncated:
            if replay_buffer is not None:
                next_obs, reward, terminated, truncated, _ = step_env_and_add_to_buffer(
                    env,
                    obs,
                    agent,
                    agent_kwargs,
                    replay_buffer,
                    callback=callback,
                    agent_uses_low_dim_obs=agent_uses_low_dim_obs,
                    video_recorder=video_recorder,
                    time_step=steps_trial,
                )
            else:
                if agent_uses_low_dim_obs:
                    raise RuntimeError(
                        "Option agent_uses_low_dim_obs is only valid if a "
                        "replay buffer is given."
                    )
                action = agent.act(obs, **agent_kwargs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                if video_recorder is not None:
                    video_recorder.record(env)
                if callback:
                    callback((obs, action, next_obs, reward, terminated, truncated))
            obs = next_obs
            total_reward += reward
            step += 1
            steps_trial += 1
            if not collect_full_trajectories and step == steps_or_trials_to_collect:
                total_rewards.append(total_reward)
                return total_rewards
            if trial_length and step % trial_length == 0:
                if (
                    collect_full_trajectories
                    and not terminated
                    and replay_buffer is not None
                ):
                    replay_buffer.close_trajectory()
                break
        trial += 1
        total_rewards.append(total_reward)
        if video_recorder is not None:
            video_recorder.save(f"sampled_trajectory_num{trial}_total_data={step}.mp4")
        if collect_full_trajectories and trial == steps_or_trials_to_collect:
            break
    return total_rewards, trial

def step_env_and_add_to_buffer(
    env: gym.Env,
    obs: np.ndarray,
    agent: BaseAgent,
    agent_kwargs: Dict,
    replay_buffer: ReplayBuffer,
    time_step: float,
    callback: Optional[Callable] = None,
    agent_uses_low_dim_obs: bool = False,
    video_recorder = None
) -> Tuple[np.ndarray, float, bool, bool, Dict]:
    """Steps the environment with an agent's action and populates the replay buffer.

    Args:
        env (gym.Env): the environment to step.
        obs (np.ndarray): the latest observation returned by the environment (used to obtain
            an action from the agent).
        agent (:class:`mbrl.planning.Agent`): the agent used to generate an action.
        agent_kwargs (dict): any keyword arguments to pass to `agent.act()` method.
        replay_buffer (:class:`mbrl.util.ReplayBuffer`): the replay buffer
            containing stored data.
        callback (callable, optional): a function that will be called using the generated
            transition data `(obs, action. next_obs, reward, terminated, truncated)`.
        agent_uses_low_dim_obs (bool): only valid if env is of type
            :class:`mbrl.env.MujocoGymPixelWrapper`. If ``True``, instead of passing the obs
            produced by env.reset/step to the agent, it will pass
            obs = env.get_last_low_dim_obs(). This is useful for rolling out an agent
            trained with low dimensional obs, but collect pixel obs in the replay buffer.

    Returns:
        (tuple): next observation, reward, terminated, truncated and meta-info, respectively,
        as generated by `env.step(agent.act(obs))`.
    """

    if agent_uses_low_dim_obs and not hasattr(env, "get_last_low_dim_obs"):
        raise RuntimeError(
            "Option agent_uses_low_dim_obs is only compatible with "
            "env of type mbrl.env.MujocoGymPixelWrapper."
        )
    if agent_uses_low_dim_obs:
        agent_obs = getattr(env, "get_last_low_dim_obs")()
    else:
        agent_obs = obs
    
    action, _ = agent.act(t=time_step, obs=agent_obs, **agent_kwargs)
    print(action)
    if action.any() == np.nan or action.any() == np.inf:
        import IPython; IPython.embed(); exit()
    next_obs, reward, terminated, truncated, info = env.step(action)
    if video_recorder is not None:
        video_recorder.record(env)
    replay_buffer.add(obs, action, next_obs, reward, terminated, truncated)
    if callback:
        callback((obs, action, next_obs, reward, terminated, truncated))
        
    return next_obs, reward, terminated, truncated, info

if __name__ == "__main__":
    import numpy as np
    def test_create_replay_buffer():
        trial_length = 20
        num_trials = 10
        cfg_dict = {
            "dynamics_model": {"ensemble_size": 1},
            "algorithm": {},
            "overrides": {
                "num_steps": num_trials * trial_length,
            },
        }
        cfg = omegaconf.OmegaConf.create(cfg_dict)
        obs_shape = (6,)
        act_shape = (4,)

        def _check_shapes(how_many):
            assert buffer.obs.shape == (how_many, obs_shape[0])
            assert buffer.next_obs.shape == (how_many, obs_shape[0])
            assert buffer.action.shape == (how_many, act_shape[0])
            assert buffer.reward.shape == (how_many,)
            assert buffer.terminated.shape == (how_many,)
            assert buffer.truncated.shape == (how_many,)

        # Test reading from the above configuration and no bootstrap replay buffer
        buffer = create_replay_buffer(cfg, obs_shape, act_shape)
        _check_shapes(num_trials * trial_length)

        # Now add a training bootstrap and override the dataset size
        for dtype in [np.float32, np.double]:
            cfg_dict["algorithm"]["dataset_size"] = 1500
            cfg = omegaconf.OmegaConf.create(cfg_dict)
            buffer = create_replay_buffer(
                cfg,
                obs_shape,
                act_shape,
                obs_type=dtype,
                action_type=dtype,
                reward_type=dtype,
            )
            for array in [buffer.obs, buffer.action, buffer.reward]:
                assert array.dtype == dtype
            _check_shapes(1500)
            
    test_create_replay_buffer()