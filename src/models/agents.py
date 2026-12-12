"""The PPO trading agent: SB3 PPO on scaled feature windows plus the current
position (``MultiInputPolicy`` with SB3's default ``CombinedExtractor``, which
flattens the window and feeds an MLP)."""

import os
import re
from typing import Any, Dict, List, Optional

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from src.models.base import BaseStrategy


CHECKPOINT_PREFIX = 'checkpoint'
_CHECKPOINT_STEPS = re.compile(r'checkpoint_(\d+)_steps\.zip$')


def checkpoint_steps(path: str) -> int:
    """Timestep count encoded in a checkpoint file name
    (``checkpoint_<timesteps>_steps.zip``)."""
    match = _CHECKPOINT_STEPS.search(os.path.basename(path))
    if not match:
        raise ValueError(f"Not a checkpoint file name: {path}")
    return int(match.group(1))


class UpdateCheckpointCallback(BaseCallback):
    """Save the model after every ``every_n_updates`` PPO updates, and once
    more when training ends (the final model).

    PPO only changes its weights in the update after each rollout, so saving
    at any finer step interval just writes identical copies. A rollout starts
    right after the previous update, which is where the periodic saves
    happen; the very first rollout start (the untrained network) is skipped.
    Files are ``checkpoint_<timesteps>_steps.zip``.
    """

    def __init__(self, save_path: str, every_n_updates: int = 1, verbose: int = 0):
        super().__init__(verbose)
        if every_n_updates < 1:
            raise ValueError(f"every_n_updates must be >= 1, got {every_n_updates}")
        self.save_path = save_path
        self.every_n_updates = every_n_updates
        self.n_updates = 0

    def _save(self) -> None:
        path = os.path.join(self.save_path, f"{CHECKPOINT_PREFIX}_{self.num_timesteps}_steps")
        if not os.path.exists(path + ".zip"):
            self.model.save(path)

    def _on_training_start(self) -> None:
        os.makedirs(self.save_path, exist_ok=True)

    def _on_rollout_start(self) -> None:
        if self.num_timesteps == 0:
            return
        self.n_updates += 1
        if self.n_updates % self.every_n_updates == 0:
            self._save()

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        self._save()


class NumericAgent(BaseStrategy):
    """PPO built from the config's ``'Numeric agent hyperparameters'`` block
    (falling back to the top level of the config), trained on an
    ``EnvironmentPipeline``'s vectorized env.

    ``seed`` seeds PPO (network init, action sampling, minibatch shuffling;
    SB3 seeds Python, NumPy and PyTorch globally with it). Without it the run
    is not reproducible."""

    hyperparameter_key = 'Numeric agent hyperparameters'

    def __init__(self, environment, config: Dict[str, Any],
                 strategy_name: str = 'Numeric PPO Agent', seed: Optional[int] = None) -> None:
        super().__init__(strategy_name=strategy_name, strategy_type='Agent')
        self.config = config
        self.seed = seed
        self.env = environment.vec_environment
        self.model = self.setup_model()

    def _get_hyperparameter(self, key: str, default=None):
        """Agent block first, then the top level of the config."""
        agent_params = self.config.get(self.hyperparameter_key, {})
        if key in agent_params:
            return agent_params[key]
        return self.config.get(key, default)

    def setup_model(self) -> PPO:
        hp = self._get_hyperparameter
        return PPO(
            'MultiInputPolicy',
            env=self.env,
            learning_rate=hp('Learning rate'),
            batch_size=hp('Batch size'),
            n_steps=hp('Rollout steps'),
            gamma=hp('Gamma', 0.99),
            gae_lambda=hp('GAE lambda', 0.95),
            clip_range=hp('Clip range', 0.2),
            ent_coef=hp('Entropy coefficient', 0.0),
            vf_coef=hp('VF coefficient', 0.5),
            max_grad_norm=hp('Max grad norm', 0.5),
            n_epochs=hp('Epochs', 10),
            # MLP PPO is faster on CPU than GPU (tiny batches); 'cuda'/'auto' to override
            device=self.config.get('Device', 'cpu'),
            verbose=int(os.environ.get('RL_SB3_VERBOSE', '1')),
            seed=self.seed,
            policy_kwargs=self.policy_kwargs(),
        )

    def policy_kwargs(self) -> Optional[Dict[str, Any]]:
        """``'Net arch'``: hidden layer sizes, e.g. ``[128, 128]``, used for
        both the policy and the value network (separate weights). Without
        it, SB3's default ``[64, 64]``."""
        net_arch = self._get_hyperparameter('Net arch')
        return None if net_arch is None else {'net_arch': list(net_arch)}

    def train(self, checkpoint_save_path: Optional[str] = None,
              checkpoint_freq: Optional[int] = None,
              callbacks: Optional[List[BaseCallback]] = None) -> bool:
        """Train for ``'Total timesteps'`` environment steps (summed over all
        envs). PPO collects rollouts of ``n_steps * n_envs`` steps and updates
        after each, so this is ``ceil(Total timesteps / (n_steps * n_envs))``
        updates of ``'Epochs'`` passes each. With a save path, checkpoints are
        written every ``checkpoint_freq`` updates (default 1) and the final
        model is always saved. ``callbacks`` run alongside (e.g. the analysis
        ``TrainingTracker``).
        """
        all_callbacks = list(callbacks or [])
        if checkpoint_save_path:
            all_callbacks.insert(0, UpdateCheckpointCallback(checkpoint_save_path, checkpoint_freq or 1))
        callback = CallbackList(all_callbacks) if all_callbacks else None
        self.model.learn(total_timesteps=self._get_hyperparameter('Total timesteps'), callback=callback)
        return True


class LoadedAgent(BaseStrategy):
    """A trained PPO model loaded from a checkpoint, for evaluation only."""

    def __init__(self, model: PPO, strategy_name: str) -> None:
        super().__init__(strategy_name=strategy_name, strategy_type='Agent')
        self.model = model
