"""One-step Q-learning needs consecutive observations even with multi-step rollouts."""

import runpy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.environments.spaces import Box, Discrete
from jaxmarl.wrappers.baselines import LogWrapper

QL_DIR = Path(__file__).resolve().parents[2] / "baselines" / "QLearning"


class CounterEnv(MultiAgentEnv):
    """Each environment starts at a random offset and increments by one per step."""

    def __init__(self):
        super().__init__(num_agents=2)
        self.observation_spaces = {a: Box(0, 1000, (1, 1, 1)) for a in self.agents}
        self.action_spaces = {a: Discrete(2) for a in self.agents}

    def reset(self, key):
        state = jax.random.randint(key, (), 0, 100)
        return self.get_obs(state), state

    def get_obs(self, state):
        return {a: jnp.full((1, 1, 1), state, dtype=float) for a in self.agents}

    def step_env(self, key, state, actions):
        rewards = {a: jnp.array(0.0) for a in self.agents}
        dones = {a: jnp.array(False) for a in [*self.agents, "__all__"]}
        return (
            self.get_obs(state + 1),
            state + 1,
            rewards,
            dones,
            {"shaped_reward": rewards},
        )


@pytest.mark.parametrize(
    "script", ["vdn_ff", "vdn_cnn_overcooked", "iql_cnn_overcooked"]
)
def test_flat_replay_preserves_successors(script):
    make_train = runpy.run_path(str(QL_DIR / f"{script}.py"))["make_train"]
    config = dict(OmegaConf.load(QL_DIR / "config" / "alg" / "vdn_ff_mpe.yaml"))
    # Fill the buffer with two rollouts, including the transition between them.
    config.update(
        NUM_ENVS=2,
        NUM_STEPS=3,
        TOTAL_TIMESTEPS=12,
        BUFFER_SIZE=12,
        BUFFER_BATCH_SIZE=6,
        LEARNING_STARTS=6,
        TEST_DURING_TRAINING=False,
        TEST_NUM_ENVS=1,
        REW_SHAPING_HORIZON=12,
        WANDB_MODE="disabled",
    )
    train = make_train(config, LogWrapper(CounterEnv()))
    train_state, buffer_state = train(jax.random.PRNGKey(0))["runner_state"][:2]
    assert train_state.grad_steps == 1
    # Flashbax samples adjacent columns from a single row for each TD update.
    obs = np.asarray(buffer_state.experience.obs["agent_0"])
    counts = obs.reshape(*obs.shape[:2], -1)[..., 0]
    np.testing.assert_array_equal(np.diff(counts, axis=1), 1)
