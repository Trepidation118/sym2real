import jax
import jax.numpy as jnp
from typing import Callable, Dict, List, Optional, Tuple, Any
from flax import nnx
import optax
import numpy as np
import tqdm
from sym2real.dynamics_model.base import Model
import os, shutil
import itertools
import IPython; e=IPython.embed; 

MODEL_LOG_FORMAT = [
    ("train_iteration", "I", "int"),
    ("epoch", "E", "int"),
    ("train_dataset_size", "TD", "int"),
    ("val_dataset_size", "VD", "int"),
    ("model_loss", "MLOSS", "float"),
    ("model_val_score", "MVSCORE", "float"),
    ("model_best_val_score", "MBVSCORE", "float"),
]


class JAXModelTrainer:
    """Trainer for JAX dynamics models."""

    def __init__(
        self,
        model: Model,
        logger: Optional[Any] = None,  # Custom logger
    ):
        self.model = model
        self.logger = logger
        self._train_iteration = 0

        if self.logger:
            self.logger.register_group(
                "model_train",
                MODEL_LOG_FORMAT,
                color="blue",
                dump_frequency=1,
            )

    def train_symbolic_regression(self, replay_buffer, dynamics_model, env_steps, work_dir=None):
        train_size = replay_buffer.num_stored
        
        state_action = jnp.column_stack((
            replay_buffer.obs[:train_size],
            replay_buffer.action[:train_size],
            replay_buffer.next_obs[:train_size],
            replay_buffer.reward[:train_size]
        ))

        dynamics_model.model.update(state_action
                                        # initial_solution=None
                                        )

        if work_dir is not None:
            dynamics_model.save(str(work_dir))
            replay_buffer.save(work_dir)
        
        save_dir = os.path.join(work_dir, f"dynamics_model/symbolic_model_w_dataset_size={env_steps}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        # ---------------- Change the model path directory name ------------------------
        replay_buffer_size = replay_buffer.num_stored
        normalized_model_path = os.path.normpath(save_dir)
        
        parent_dir = os.path.dirname(normalized_model_path)
        new_directory_name = f"symbolic_model_w_dataset_size={replay_buffer_size}"
        new_model_path = os.path.join(parent_dir, new_directory_name)

        os.makedirs(new_model_path, exist_ok=True)
        
        for filename in os.listdir(os.path.join(parent_dir, "curr")):
            file_path = os.path.join(os.path.join(parent_dir, "curr"), filename)
            if os.path.isfile(file_path):
                shutil.copy2(file_path, new_model_path)
                    
        dynamics_model.save(save_dir)   
        
        return save_dir
    
    def create_optimizer(
        self,
        model,
        learning_rate: float,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        """Creates an Optax optimizer with Adam and weight decay."""
        tx = optax.chain(
            optax.add_decayed_weights(weight_decay),  # Add weight decay
            optax.adam(learning_rate=learning_rate, eps=eps)  # Adam optimizer
        )
        opt_state = nnx.Optimizer(model, tx)
        return opt_state

    def train_mlp(
        self,
        dataset_train: List[Tuple[jnp.ndarray, jnp.ndarray]],
        optimizer,
        dataset_val: Optional[List[Tuple[jnp.ndarray, jnp.ndarray]]] = None,
        num_epochs: Optional[int] = None,
        patience: Optional[int] = None,
        improvement_threshold: float = 0.01,
        evaluate: bool = True,
        callback: Optional[Callable] = None,
        silent: bool = False,
        seed: int = 0,
    ) -> Tuple[Dict, optax.OptState, List[float], List[float]]:
        """Trains the model for a specified number of epochs."""
        # Initialize parameters and optimizer state if not provided
        
        np.random.seed(seed)  
        jax_key = jax.random.PRNGKey(seed)
        
        eval_dataset = dataset_train if dataset_val is None else dataset_val

        train_losses, val_scores = [], []
        best_params = None
        
        epoch_iter = range(num_epochs) if num_epochs else itertools.count()
        epochs_since_update = 0
        best_val_score = self.evaluate(eval_dataset) if evaluate else None
        for epoch in epoch_iter:
            batch_losses = []
            for batch in tqdm.tqdm(dataset_train, disable=True):
                loss = self.model.update(batch, 
                                        optimizer, 
                                        target=None)
                batch_losses.append(loss)
            total_avg_loss = np.mean(batch_losses).mean().item()
            train_losses.append(total_avg_loss)
            
            # Evaluation step
            eval_score = None
            model_val_score = 0
            if True:
                # improvement_threshold = 1e-5
                eval_score = self.evaluate(eval_dataset)
                # print("eval_score", eval_score)
                val_scores.append(eval_score.mean().item())
                # Check for improvement
                improvement = (best_val_score - eval_score) / jnp.abs(best_val_score)
                improved = (improvement > improvement_threshold).any().item()
                if improved:
                    best_val_score = jnp.minimum(best_val_score, eval_score)
                    epochs_since_update = 0
                else:
                    epochs_since_update += 1
                model_val_score = eval_score.mean().item()

            # Logging
            if self.logger:
                self.logger.log_data(
                    "model_train",
                    {
                        "iteration": self._train_iteration,
                        "epoch": epoch,
                        "train_dataset_size": dataset_train.num_stored,
                        "val_dataset_size": dataset_val.num_stored if dataset_val else 0,
                        "model_loss": total_avg_loss,
                        "model_val_score": model_val_score if evaluate else 0,
                        "model_best_val_score": best_val_score.mean().item() if best_val_score is not None else 0,
                    },
                )

            if callback:
                callback(
                    self._train_iteration,
                    epoch,
                    total_avg_loss,
                    eval_score if evaluate else None,
                    best_val_score,
                )
                
            if patience and epochs_since_update >= patience:
                break
            
        return train_losses, val_scores

    def evaluate(
        self, dataset: List[Tuple[jnp.ndarray, jnp.ndarray]]
    ) -> float:
        """Evaluates the model on the validation dataset."""
        batch_scores_list = []
        # Iterate over the dataset and compute scores
        for batch in dataset:
            batch_score, meta = self.model.eval_score(batch)
            batch_scores_list.append(batch_score)
        # Concatenate batch scores along the appropriate axis
        try:
            concat_axis = batch_scores_list[0].ndim - 2
            batch_scores = jnp.concatenate(batch_scores_list, axis=concat_axis)
        except Exception as e:
            print(
                f"There was an error calling ModelTrainer.evaluate(). "
                f"Note that model.eval_score() should be non-reduced. Error was: {e}"
            )
            raise e
        
        # Compute mean over appropriate axes
        mean_axis = 1 if batch_scores.ndim == 2 else (1, 2)
        batch_scores = jnp.mean(batch_scores, axis=mean_axis)

        return batch_scores