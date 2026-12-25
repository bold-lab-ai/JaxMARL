import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl.wrappers.baselines import SMAXLogWrapper


@pytest.mark.parametrize("agents", [1, 3])
def test_completed_episode_metrics(agents):
    # Env 0 finishes twice in succession. Env 1 finishes once, on step 3.
    def team(values):
        return jnp.repeat(jnp.array(values)[..., None], agents, axis=-1)

    infos = {
        "returned_episode": team([[True, False], [True, False], [False, True]]),
        "returned_episode_returns": team([[1.0, 0.0], [0.25, 0.0], [0.25, 1.375]]),
        "returned_won_episode": team([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
    }
    summarize = jax.jit(SMAXLogWrapper.completed_episode_metrics)
    metrics = summarize(infos)
    np.testing.assert_allclose(metrics["returns"], 0.875)
    np.testing.assert_allclose(metrics["win_rate"], 1 / 3)

    # Cached values from the previous rollout are not new results.
    infos["returned_episode"] = jnp.zeros_like(infos["returned_episode"])
    empty = summarize(infos)
    assert np.isnan(empty["returns"])
    assert np.isnan(empty["win_rate"])
