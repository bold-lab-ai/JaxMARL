"""Tests for the Observation-Fiber Zero-Shot Coordination baseline in baselines/observation-fiber."""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from flax.core.frozen_dict import FrozenDict

from jaxmarl.environments.overcooked.layouts import overcooked_layouts as v1_layouts
from jaxmarl.environments.overcooked.overcooked import Overcooked
from jaxmarl.environments.overcooked_v2.layouts import (
    overcooked_v2_layouts as v2_layouts,
)
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2

SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "baselines",
    "observation-fiber",
    "overcooked_fiber_zsc.py",
)


def _load_fiber_zsc():
    spec = importlib.util.spec_from_file_location("overcooked_fiber_zsc", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fz = _load_fiber_zsc()


def test_topology_fibration_and_bridge_partition() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        env_cramped = Overcooked(
            layout=FrozenDict(v1_layouts["cramped_room"]), max_steps=100
        )
        env_forced = Overcooked(
            layout=FrozenDict(v1_layouts["forced_coord"]), max_steps=100
        )
    topo_cramped = fz.build_v1_topology(env_cramped)
    topo_forced = fz.build_v1_topology(env_forced)

    assert not topo_cramped.disconnected_rooms
    assert topo_forced.disconnected_rooms
    # In `forced_coord`, only the central divider counters `(rows 1..3, col 2)` bridge both rooms:
    bridges_forced = np.asarray(topo_forced.shared_bridges)
    assert int(bridges_forced.sum()) == 3
    assert np.all(bridges_forced[1:4, 2])

    # In `grounded_coord_simple`, `L` and `P`/`B` separate the two rooms with no shared counter bridge:
    env_grounded = OvercookedV2(
        layout=v2_layouts["grounded_coord_simple"], agent_view_size=2
    )
    topo_grounded = fz.build_v2_topology(env_grounded)
    assert topo_grounded.disconnected_rooms
    assert int(np.asarray(topo_grounded.shared_bridges).sum()) == 0
    assert int(np.asarray(topo_grounded.button_indicators).sum()) == 1


def test_partial_view_decentralized_localization() -> None:
    env = OvercookedV2(
        layout=v2_layouts["two_rooms"],
        agent_view_size=2,
        max_steps=40,
        sample_recipe_on_delivery=True,
    )
    topo = fz.build_v2_topology(env)
    obs, state = env.reset(jax.random.PRNGKey(0))
    c0 = fz.init_fiber_carry(topo)
    c1 = fz.init_fiber_carry(topo)

    c0_u, y0, x0, _, _, _, _, _, _, _ = fz._parse_and_update_carry_v2(
        topo, c0, obs["agent_0"]
    )
    c1_u, y1, x1, _, _, _, _, _, _, _ = fz._parse_and_update_carry_v2(
        topo, c1, obs["agent_1"]
    )

    assert int(y0) == int(state.agents.pos.y[0])
    assert int(x0) == int(state.agents.pos.x[0])
    assert int(y1) == int(state.agents.pos.y[1])
    assert int(x1) == int(state.agents.pos.x[1])
    # Right-room agent sees `R` at `(1, 8)` inside its `5x5` window and contracts `recipe_fiber` to 1:
    assert int(jnp.sum(c1_u.recipe_fiber.astype(jnp.int32))) == 1
    assert bool(c0_u.initialized)


def test_partner_fiber_contraction_and_universal_safe_at() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        env = Overcooked(layout=FrozenDict(v1_layouts["counter_circuit"]), max_steps=50)
    topo = fz.build_v1_topology(env)

    # Partner standing at `(1, 2)` facing UP `(0, 2)` counter had item at `t-1`, picked it up at `t`:
    prev_cnt = jnp.zeros((topo.height, topo.width), dtype=jnp.bool_).at[0, 2].set(True)
    cur_cnt = jnp.zeros((topo.height, topo.width), dtype=jnp.bool_)
    carry = fz.init_fiber_carry(topo, partner_fiber_init=15).replace(
        initialized=jnp.array(True),
        prev_other_vis=jnp.array(True),
        prev_other_y=jnp.array(1, dtype=jnp.int32),
        prev_other_x=jnp.array(2, dtype=jnp.int32),
        prev_other_dir=jnp.array(0, dtype=jnp.int32),
        prev_other_empty=jnp.array(True),
        prev_cnt_items=prev_cnt,
    )
    # Note `(0, 2)` is a pot in `counter_circuit`; test on an actual counter cell `(2, 2)`:
    prev_cnt2 = jnp.zeros((topo.height, topo.width), dtype=jnp.bool_).at[2, 2].set(True)
    carry2 = carry.replace(
        prev_other_y=jnp.array(1, dtype=jnp.int32),
        prev_other_x=jnp.array(2, dtype=jnp.int32),
        prev_other_dir=jnp.array(1, dtype=jnp.int32),  # DOWN faces (2, 2)
        prev_cnt_items=prev_cnt2,
    )
    now_inv = jnp.array([0, 0, 1], dtype=jnp.int32)
    new_fib, _ = fz.update_partner_fiber(
        topo,
        carry2,
        jnp.array(True),
        jnp.array(1, dtype=jnp.int32),
        jnp.array(2, dtype=jnp.int32),
        jnp.array(1, dtype=jnp.int32),
        now_inv,
        cur_cnt,
    )
    # Bit 2 (`4`, counter-ignoring convention) is falsified upon observed counter pickup:
    assert (int(new_fib) & 4) == 0
    assert int(new_fib) > 0

    # Universal `SafeAt`: rejects both vertex collision into `p_fiber` and head-on edge swap:
    p_fib = (
        jnp.zeros((topo.height, topo.width), dtype=jnp.bool_)
        .at[1, 3]
        .set(True)
        .at[1, 2]
        .set(True)
    )
    assert not bool(
        fz.safe_over_fiber(
            jnp.array(1),
            jnp.array(2),
            jnp.array(True),
            jnp.array(1),
            jnp.array(3),
            jnp.array(1),
            jnp.array(3),
            p_fib,
        )
    )
    assert bool(
        fz.safe_over_fiber(
            jnp.array(1),
            jnp.array(2),
            jnp.array(True),
            jnp.array(1),
            jnp.array(3),
            jnp.array(1),
            jnp.array(1),
            p_fib,
        )
    )


def test_overcooked_v1_zero_collision_and_zsc() -> None:
    for name in ("cramped_room", "forced_coord"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            env = Overcooked(layout=FrozenDict(v1_layouts[name]), max_steps=160)
        topo = fz.build_v1_topology(env)
        sp = fz.evaluate_pair(env, topo, mode="hx_sp", num_seeds=2, max_steps=160)
        zsc = fz.evaluate_pair(
            env, topo, mode="zsc_nocounter", num_seeds=2, max_steps=160, hx_seat=0
        )
        assert sp["total_collisions"] == 0, f"Unexpected self-play collision on {name}"
        assert sp["mean_return"] >= 40.0, (
            f"Expected >=2 deliveries on {name}, got {sp['mean_return']}"
        )
        if name == "cramped_room":
            assert zsc["mean_return"] >= 40.0


def test_overcooked_v2_partial_view_and_epistemic_warrants() -> None:
    specs = [
        ("cramped_room_v2", 2, 40.0),
        ("two_rooms", 2, 20.0),
        ("grounded_coord_simple", 2, 20.0),
    ]
    for layout_key, vs, min_ret in specs:
        env = OvercookedV2(
            layout=v2_layouts[layout_key],
            agent_view_size=vs,
            max_steps=180,
            negative_rewards=True,
            sample_recipe_on_delivery=True,
            indicate_successful_delivery=True,
        )
        topo = fz.build_v2_topology(env)
        sp = fz.evaluate_pair(env, topo, mode="hx_sp", num_seeds=2, max_steps=180)
        assert sp["total_collisions"] == 0, f"Unexpected v2 collision on {layout_key}"
        assert sp["mean_return"] >= min_ret, (
            f"Low return on {layout_key}: {sp['mean_return']}"
        )
