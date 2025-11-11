## Steps to Create a New Gymnasium Environment

Every Gymnasium environment must inherit from ```base.py``` and define the following methods:

#### `__init__(self)`
- Inherit from `base.py`

#### `reset_model(self) → observation`

#### `step(self, action) → (observation, reward, terminated, truncated, info)`

#### `compute_reward(self, prev_state, next_state) → reward: float`

#### `compute_termination(self, next_state) -> terminated: bool`

#### `render(self, mode='human')` _(Optional)_

Finally, register your new environment in ```__init__.py```