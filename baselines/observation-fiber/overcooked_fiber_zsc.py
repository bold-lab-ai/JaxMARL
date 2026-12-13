"""Zero-Shot Coordination via State-Space Fibration and Observation-Fiber Safety.

Pure JAX (`jax.jit` / `jax.lax.scan` / `jax.vmap`) zero-prior coordinator and
held-out partner evaluation suite for both `overcooked` (v1) and `overcooked_v2`
(including partial observability `agent_view_size`, multi-ingredient dynamic
recipes, and asymmetric `RECIPE_INDICATOR` / `BUTTON_RECIPE_INDICATOR` rooms).

Mathematical architecture (Jain, 2026; `avikj/hyperactivity`):
1. Macro/spatial state-space fibration (`fiberEquiv`, `in-fiber`): factors the
   kitchen state `M x Sp` into discrete macro-states (inventories, commutative
   pot multisets, staged counter items) and spatial navigation fibers. Role
   allocation solves exact 4x4 conflict-masked comparative-advantage makespan
   assignment on the macro-quotient graph.
2. Spatial coupling-zone partition: partitions 2-agent coordinates by 2-step
   neighborhood overlap; decoupled ticks execute O(1) wavefront lookups while
   coupled corridor encounters enforce collision-free routing.
3. Dual observation-fiber contraction (`Fib_o(y)`, `warrants-refine`, `SafeAt`):
   - Recipe fiber (`recipe_fiber` over `possible_recipes` in `OvercookedV2`):
     contracts strictly from decentralized `obs["agent_i"]` (visible indicators
     and partner-staged pot/bridge ingredients); ingredient placement is
     warranted iff demanded across every unfalsified recipe in the fiber.
   - Partner policy & next-position fiber (`partner_fiber`, `p_full_fiber`):
     contracts unfalsified partner conventions online and enforces universal
     vertex and edge-swap safety (`SafeAt`), deriving orthogonal spatial
     deference automatically whenever ego's cell lies inside `p_full_fiber`.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.core.frozen_dict import FrozenDict

from jaxmarl.environments.overcooked.common import OBJECT_TO_INDEX as V1_OBJ
from jaxmarl.environments.overcooked.layouts import overcooked_layouts as v1_layouts
from jaxmarl.environments.overcooked.overcooked import Overcooked
from jaxmarl.environments.overcooked_v2.common import (
    DynamicObject,
    StaticObject,
)
from jaxmarl.environments.overcooked_v2.layouts import (
    Layout,
    overcooked_v2_layouts as v2_layouts,
)
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2

# Unified internal direction convention: 0=UP, 1=DOWN, 2=RIGHT, 3=LEFT
DIR_DY = jnp.array([-1, 1, 0, 0], dtype=jnp.int32)
DIR_DX = jnp.array([0, 0, 1, -1], dtype=jnp.int32)

# Action mapping from internal (UP=0, DOWN=1, RIGHT=2, LEFT=3, STAY=4, INTERACT=5):
V1_DIR_TO_ACT = jnp.array([0, 1, 2, 3, 4, 5], dtype=jnp.int32)
V2_DIR_TO_ACT = jnp.array([3, 1, 0, 2, 4, 5], dtype=jnp.int32)
V2_ACT_TO_DIR = jnp.array([2, 1, 3, 0, -1, -1], dtype=jnp.int32)

INF_COST = 9999


@dataclass(frozen=True)
class KitchenTopology:
    """Static precomputed spatial fibration and geodesic tables for a kitchen."""

    is_v2: bool
    height: int
    width: int
    num_ingredients: int
    num_recipes: int
    view_size: int  # 0 means full grid observation
    start_cooking_interaction: bool
    sample_recipe_on_delivery: bool
    indicate_successful_delivery: bool
    disconnected_rooms: bool

    # Static arrays (JAX arrays captured as constants by `jax.jit`):
    walkable: jax.Array  # (H, W) bool
    counters: jax.Array  # (H, W) bool (droppable plain wall/counter cells)
    shared_bridges: (
        jax.Array
    )  # (H, W) bool (counters bridging 2 rooms, or central counters)
    pots: jax.Array  # (H, W) bool
    goals: jax.Array  # (H, W) bool
    plate_piles: jax.Array  # (H, W) bool
    ing_piles: jax.Array  # (K, H, W) bool
    recipe_indicators: jax.Array  # (H, W) bool
    button_indicators: jax.Array  # (H, W) bool
    indicator_vantage: (
        jax.Array
    )  # (H, W) bool (walkable cells from which R or L is within view_size)
    bridge_vantage: (
        jax.Array
    )  # (H, W) bool (walkable cells maximizing visible shared_bridges cells)
    comp_id: jax.Array  # (H, W) int32 (-1 on non-walkable)
    possible_recipes_counts: jax.Array  # (R, K) int32 multiset counts summing to 3
    padded_static_patch: (
        jax.Array
    )  # (H + 2V, W + 2V, 6 + K) uint8 for partial-view localization

    # All-pairs orientation-aware interaction geodesics:
    # interact_cost[pos_idx, dir_idx, feat_idx]: steps to stand adjacent facing `feat_idx` + 1 interact
    interact_cost: jax.Array  # (H*W, 4, H*W) int32
    interact_first_dir: (
        jax.Array
    )  # (H*W, 4, H*W) int32 (0..3 move, 5=interact now, 4=unreachable)
    stand_cost: (
        jax.Array
    )  # (H*W, 4, H*W) int32: steps to stand ON walkable cell `dest_idx`
    stand_first_dir: jax.Array  # (H*W, 4, H*W) int32 (0..3 move, 4=already there)
    dir_to_act: jax.Array  # (6,) int32


@struct.dataclass
class FiberCarry:
    """Per-agent recurrent observation-fiber state (100% decentralized)."""

    ego_y: jax.Array  # int32 scalar
    ego_x: jax.Array  # int32 scalar
    ego_dir: jax.Array  # int32 scalar (0..3)
    last_cmd_dir: jax.Array  # int32 scalar (0..5)
    initialized: jax.Array  # bool scalar

    # Maintained dynamic map from partial/full observations:
    mem_plate: jax.Array  # (H, W) int32
    mem_cooked: jax.Array  # (H, W) int32
    mem_ings: jax.Array  # (H, W, K) int32
    mem_pot_timer: jax.Array  # (H, W) int32
    mem_button_timer: jax.Array  # (H, W) int32

    # Epistemic Recipe Observation Fiber (`Fib_{o_rec}(y_{1:t})`, shape (R,) bool):
    recipe_fiber: jax.Array

    # Online Partner Policy-Convention Fiber (`Fib_{o_part}(y_{1:t})`, 4-bit int32):
    # bit 0 (1): cooperative observation-fiber partner
    # bit 1 (2): counter-using subgoal responder
    # bit 2 (4): counter-ignoring subgoal responder
    # bit 3 (8): goal-monotone / noisy Boltzmann human proxy
    partner_fiber: jax.Array
    prev_other_vis: jax.Array  # bool
    prev_other_y: jax.Array  # int32
    prev_other_x: jax.Array  # int32
    prev_other_dir: jax.Array  # int32
    prev_other_empty: jax.Array  # bool
    prev_cnt_items: jax.Array  # (H, W) bool
    ignore_cnt_streak: jax.Array  # int32
    standoff_count: jax.Array  # int32
    prev_held_code: jax.Array  # int32 (-1=empty, 0..K-1=ing, K=clean_plate, K+1=dish)
    batch_supplied: jax.Array  # (K + 1,) int32 bridge supply tally for current soup
    other_knows_recipe: (
        jax.Array
    )  # bool scalar (partner has observed R/L since last recipe sample)
    btn_cooldown: (
        jax.Array
    )  # int32 scalar (prevents redundant L button activations during a soup cycle)
    prev_vis_pot_busy: (
        jax.Array
    )  # bool scalar (detects pot plating transition to transmit next recipe)


def _precompute_geodesics(
    walkable_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact BFS over oriented states `(y, x, dir)` on `(H, W)` grid."""
    h, w = walkable_np.shape
    n = h * w
    dy = [-1, 1, 0, 0]
    dx = [0, 0, 1, -1]

    # Connected components on walkable floor cells
    comp = np.full((h, w), -1, dtype=np.int32)
    cid = 0
    for y in range(h):
        for x in range(w):
            if walkable_np[y, x] and comp[y, x] == -1:
                stack = [(y, x)]
                comp[y, x] = cid
                while stack:
                    cy, cx = stack.pop()
                    for d in range(4):
                        ny, nx = cy + dy[d], cx + dx[d]
                        if (
                            0 <= ny < h
                            and 0 <= nx < w
                            and walkable_np[ny, nx]
                            and comp[ny, nx] == -1
                        ):
                            comp[ny, nx] = cid
                            stack.append((ny, nx))
                cid += 1

    # Oriented transition table: action d in 0..3 sets new_dir = d, and moves to (y+dy[d], x+dx[d]) if walkable
    stand_cost = np.full((n, 4, n), INF_COST, dtype=np.int32)
    stand_first = np.full((n, 4, n), 4, dtype=np.int32)
    oriented_dist = np.full((n, 4, n, 4), INF_COST, dtype=np.int32)
    oriented_first = np.full((n, 4, n, 4), 4, dtype=np.int32)

    from collections import deque

    for sy in range(h):
        for sx in range(w):
            if not walkable_np[sy, sx]:
                continue
            s_idx = sy * w + sx
            for sdir in range(4):
                dist = np.full((n, 4), INF_COST, dtype=np.int32)
                fdir = np.full((n, 4), 4, dtype=np.int32)
                dist[s_idx, sdir] = 0
                q: deque[Tuple[int, int, int]] = deque([(sy, sx, sdir)])
                while q:
                    cy, cx, cdir = q.popleft()
                    c_idx = cy * w + cx
                    cd = dist[c_idx, cdir]
                    cf = fdir[c_idx, cdir]
                    for act_d in range(4):
                        ny, nx = cy + dy[act_d], cx + dx[act_d]
                        if not (0 <= ny < h and 0 <= nx < w and walkable_np[ny, nx]):
                            ny, nx = cy, cx
                        n_idx = ny * w + nx
                        if dist[n_idx, act_d] > cd + 1:
                            dist[n_idx, act_d] = cd + 1
                            fdir[n_idx, act_d] = act_d if cd == 0 else cf
                            q.append((ny, nx, act_d))

                oriented_dist[s_idx, sdir] = dist
                oriented_first[s_idx, sdir] = fdir
                for t_idx in range(n):
                    best_d = int(np.argmin(dist[t_idx]))
                    if dist[t_idx, best_d] < INF_COST:
                        stand_cost[s_idx, sdir, t_idx] = dist[t_idx, best_d]
                        stand_first[s_idx, sdir, t_idx] = fdir[t_idx, best_d]

    interact_cost = np.full((n, 4, n), INF_COST, dtype=np.int32)
    interact_first = np.full((n, 4, n), 4, dtype=np.int32)

    # To interact with feature cell (fy, fx), agent must stand at (fy - dy[d], fx - dx[d]) with dir == d, then take INTERACT (+1)
    for fy in range(h):
        for fx in range(w):
            f_idx = fy * w + fx
            adj_goals: List[Tuple[int, int]] = []
            for face_d in range(4):
                ay, ax = fy - dy[face_d], fx - dx[face_d]
                if 0 <= ay < h and 0 <= ax < w and walkable_np[ay, ax]:
                    adj_goals.append((ay * w + ax, face_d))
            if not adj_goals:
                continue
            for s_idx in range(n):
                if not walkable_np[s_idx // w, s_idx % w]:
                    continue
                for sdir in range(4):
                    best_c = INF_COST
                    best_f = 4
                    for a_idx, face_d in adj_goals:
                        d_to_goal = oriented_dist[s_idx, sdir, a_idx, face_d]
                        if d_to_goal + 1 < best_c:
                            best_c = d_to_goal + 1
                            if d_to_goal == 0:
                                best_f = 5  # Already aligned: INTERACT immediately
                            else:
                                best_f = int(oriented_first[s_idx, sdir, a_idx, face_d])
                    interact_cost[s_idx, sdir, f_idx] = best_c
                    interact_first[s_idx, sdir, f_idx] = best_f

    return comp, interact_cost, interact_first, stand_cost, stand_first


def _compute_shared_bridges(
    walkable_np: np.ndarray, counters_np: np.ndarray, comp_np: np.ndarray
) -> np.ndarray:
    """Identifies counter cells bridging distinct rooms, or central counters when single-room."""
    h, w = walkable_np.shape
    dy = [-1, 1, 0, 0]
    dx = [0, 0, 1, -1]
    bridges = np.zeros((h, w), dtype=bool)
    n_comps = int(comp_np.max()) + 1
    if n_comps >= 2:
        for y in range(h):
            for x in range(w):
                if not counters_np[y, x]:
                    continue
                adj_c = set()
                for d in range(4):
                    ny, nx = y + dy[d], x + dx[d]
                    if 0 <= ny < h and 0 <= nx < w and comp_np[ny, nx] >= 0:
                        adj_c.add(int(comp_np[ny, nx]))
                if len(adj_c) >= 2:
                    bridges[y, x] = True
    elif n_comps == 1:
        for y in range(h):
            for x in range(w):
                if not counters_np[y, x]:
                    continue
                adj_walk = 0
                for d in range(4):
                    ny, nx = y + dy[d], x + dx[d]
                    if 0 <= ny < h and 0 <= nx < w and walkable_np[ny, nx]:
                        adj_walk += 1
                if adj_walk >= 1:
                    bridges[y, x] = True
    return bridges


def build_v1_topology(env: Overcooked) -> KitchenTopology:
    """Builds precomputed fibration and geodesic tables for `Overcooked` (v1)."""
    h, w = env.height, env.width
    layout = env.layout
    wall_mask_flat = np.zeros(h * w, dtype=bool)
    wall_mask_flat[np.asarray(layout["wall_idx"], dtype=np.int32)] = True
    goal_flat = np.zeros(h * w, dtype=bool)
    goal_flat[np.asarray(layout["goal_idx"], dtype=np.int32)] = True
    pot_flat = np.zeros(h * w, dtype=bool)
    pot_flat[np.asarray(layout["pot_idx"], dtype=np.int32)] = True
    plate_flat = np.zeros(h * w, dtype=bool)
    plate_flat[np.asarray(layout["plate_pile_idx"], dtype=np.int32)] = True
    onion_flat = np.zeros(h * w, dtype=bool)
    onion_flat[np.asarray(layout["onion_pile_idx"], dtype=np.int32)] = True

    walkable_np = (~wall_mask_flat & ~goal_flat).reshape(h, w)
    pots_np = pot_flat.reshape(h, w)
    goals_np = goal_flat.reshape(h, w)
    plates_np = plate_flat.reshape(h, w)
    onions_np = onion_flat.reshape(h, w)
    counters_np = (
        wall_mask_flat.reshape(h, w) & ~pots_np & ~goals_np & ~plates_np & ~onions_np
    )

    comp_np, icost, ifirst, scost, sfirst = _precompute_geodesics(walkable_np)
    agent_idx = np.asarray(layout["agent_idx"], dtype=np.int32)
    a0_c = comp_np[agent_idx[0] // w, agent_idx[0] % w]
    a1_c = comp_np[agent_idx[1] // w, agent_idx[1] % w]
    disconnected = bool(a0_c != a1_c)
    bridges_np = _compute_shared_bridges(walkable_np, counters_np, comp_np)

    empty_hw = np.zeros((h, w), dtype=bool)
    static_patch = np.zeros((h, w, 7), dtype=np.uint8)

    return KitchenTopology(
        is_v2=False,
        height=h,
        width=w,
        num_ingredients=1,
        num_recipes=1,
        view_size=0,
        start_cooking_interaction=False,
        sample_recipe_on_delivery=False,
        indicate_successful_delivery=False,
        disconnected_rooms=disconnected,
        walkable=jnp.asarray(walkable_np),
        counters=jnp.asarray(counters_np),
        shared_bridges=jnp.asarray(bridges_np),
        pots=jnp.asarray(pots_np),
        goals=jnp.asarray(goals_np),
        plate_piles=jnp.asarray(plates_np),
        ing_piles=jnp.asarray(onions_np[None, :, :]),
        recipe_indicators=jnp.asarray(empty_hw),
        button_indicators=jnp.asarray(empty_hw),
        indicator_vantage=jnp.asarray(empty_hw),
        bridge_vantage=jnp.asarray(empty_hw),
        comp_id=jnp.asarray(comp_np),
        possible_recipes_counts=jnp.array([[3]], dtype=jnp.int32),
        padded_static_patch=jnp.asarray(static_patch),
        interact_cost=jnp.asarray(icost),
        interact_first_dir=jnp.asarray(ifirst),
        stand_cost=jnp.asarray(scost),
        stand_first_dir=jnp.asarray(sfirst),
        dir_to_act=V1_DIR_TO_ACT,
    )


def build_v2_topology(env: OvercookedV2) -> KitchenTopology:
    """Builds precomputed fibration and geodesic tables for `OvercookedV2`."""
    h, w = env.height, env.width
    k = env.layout.num_ingredients
    static_np = np.asarray(env.layout.static_objects, dtype=np.int32)

    walkable_np = static_np == int(StaticObject.EMPTY)
    counters_np = static_np == int(StaticObject.WALL)
    pots_np = static_np == int(StaticObject.POT)
    goals_np = static_np == int(StaticObject.GOAL)
    plates_np = static_np == int(StaticObject.PLATE_PILE)
    rec_ind_np = static_np == int(StaticObject.RECIPE_INDICATOR)
    btn_ind_np = static_np == int(StaticObject.BUTTON_RECIPE_INDICATOR)
    ing_piles_np = np.stack(
        [static_np == int(StaticObject.INGREDIENT_PILE_BASE + i) for i in range(k)],
        axis=0,
    )

    comp_np, icost, ifirst, scost, sfirst = _precompute_geodesics(walkable_np)
    apos = env.layout.agent_positions
    a0_c = comp_np[apos[0][1], apos[0][0]]
    a1_c = comp_np[apos[1][1], apos[1][0]]
    disconnected = bool(a0_c != a1_c)
    bridges_np = _compute_shared_bridges(walkable_np, counters_np, comp_np)

    v = int(env.agent_view_size) if env.agent_view_size is not None else 0

    # Walkable cells per room from which at least one RECIPE_INDICATOR (or BUTTON_RECIPE_INDICATOR
    # in rooms without visible R, e.g. `grounded_coord_simple`) falls inside `(2V+1)x(2V+1)`:
    vantage_np = np.zeros((h, w), dtype=bool)
    ind_coords = list(zip(*np.where(rec_ind_np)))
    btn_coords = list(zip(*np.where(btn_ind_np)))
    n_comps = int(comp_np.max()) + 1
    for cid in range(max(n_comps, 0)):
        room_cells = [
            (y, x) for y in range(h) for x in range(w) if comp_np[y, x] == cid
        ]
        r_vis_cells: List[Tuple[int, int]] = []
        if ind_coords:
            for y, x in room_cells:
                if v == 0 or any(
                    abs(y - iy) <= v and abs(x - ix) <= v for iy, ix in ind_coords
                ):
                    r_vis_cells.append((y, x))
        if r_vis_cells:
            for y, x in r_vis_cells:
                vantage_np[y, x] = True
        elif btn_coords:
            for y, x in room_cells:
                if v == 0 or any(
                    abs(y - iy) <= v and abs(x - ix) <= v for iy, ix in btn_coords
                ):
                    vantage_np[y, x] = True

    # Walkable cells maximizing visible shared_bridges coverage under partial view (`v > 0`):
    bridge_vantage_np = np.zeros((h, w), dtype=bool)
    bridge_coords = list(zip(*np.where(bridges_np)))
    if v > 0 and disconnected and bridge_coords:
        for cid in range(max(n_comps, 0)):
            room_cells = [
                (y, x) for y in range(h) for x in range(w) if comp_np[y, x] == cid
            ]
            covs = [
                sum(
                    1
                    for by, bx in bridge_coords
                    if abs(y - by) <= v and abs(x - bx) <= v
                )
                for y, x in room_cells
            ]
            max_cov = max(covs) if covs else 0
            if max_cov > 0:
                for (y, x), cv in zip(room_cells, covs):
                    if cv == max_cov:
                        bridge_vantage_np[y, x] = True

    # Possible recipe multiset table (R, K):
    raw_recipes = np.asarray(env.layout.possible_recipes, dtype=np.int32)
    rec_counts = np.zeros((raw_recipes.shape[0], k), dtype=np.int32)
    for r_idx in range(raw_recipes.shape[0]):
        for ing in raw_recipes[r_idx]:
            if 0 <= int(ing) < k:
                rec_counts[r_idx, int(ing)] += 1

    # Static channels `[WALL, GOAL, POT, RECIPE_INDICATOR, BUTTON_RECIPE_INDICATOR, PLATE_PILE, ING_0..ING_{K-1}]`
    # matching `get_obs_default` so partial-view windows localize deterministically from `obs["agent_i"]`:
    static_ch = np.stack(
        [
            counters_np,
            goals_np,
            pots_np,
            rec_ind_np,
            btn_ind_np,
            plates_np,
            *[ing_piles_np[i] for i in range(k)],
        ],
        axis=-1,
    ).astype(np.uint8)
    if v > 0:
        padded_static = np.pad(
            static_ch, ((v, v), (v, v), (0, 0)), mode="constant", constant_values=0
        )
    else:
        padded_static = static_ch

    return KitchenTopology(
        is_v2=True,
        height=h,
        width=w,
        num_ingredients=k,
        num_recipes=raw_recipes.shape[0],
        view_size=v,
        start_cooking_interaction=bool(env.start_cooking_interaction),
        sample_recipe_on_delivery=bool(env.sample_recipe_on_delivery),
        indicate_successful_delivery=bool(env.indicate_successful_delivery),
        disconnected_rooms=disconnected,
        walkable=jnp.asarray(walkable_np),
        counters=jnp.asarray(counters_np),
        shared_bridges=jnp.asarray(bridges_np),
        pots=jnp.asarray(pots_np),
        goals=jnp.asarray(goals_np),
        plate_piles=jnp.asarray(plates_np),
        ing_piles=jnp.asarray(ing_piles_np),
        recipe_indicators=jnp.asarray(rec_ind_np),
        button_indicators=jnp.asarray(btn_ind_np),
        indicator_vantage=jnp.asarray(vantage_np),
        bridge_vantage=jnp.asarray(bridge_vantage_np),
        comp_id=jnp.asarray(comp_np),
        possible_recipes_counts=jnp.asarray(rec_counts),
        padded_static_patch=jnp.asarray(padded_static),
        interact_cost=jnp.asarray(icost),
        interact_first_dir=jnp.asarray(ifirst),
        stand_cost=jnp.asarray(scost),
        stand_first_dir=jnp.asarray(sfirst),
        dir_to_act=V2_DIR_TO_ACT,
    )


def init_fiber_carry(topo: KitchenTopology, partner_fiber_init: int = 15) -> FiberCarry:
    """Initializes decentralized observation-fiber carry with uniform unfalsified fibers."""
    h, w, k, r = topo.height, topo.width, topo.num_ingredients, topo.num_recipes
    return FiberCarry(
        ego_y=jnp.array(0, dtype=jnp.int32),
        ego_x=jnp.array(0, dtype=jnp.int32),
        ego_dir=jnp.array(0, dtype=jnp.int32),
        last_cmd_dir=jnp.array(4, dtype=jnp.int32),
        initialized=jnp.array(False),
        mem_plate=jnp.zeros((h, w), dtype=jnp.int32),
        mem_cooked=jnp.zeros((h, w), dtype=jnp.int32),
        mem_ings=jnp.zeros((h, w, k), dtype=jnp.int32),
        mem_pot_timer=jnp.zeros((h, w), dtype=jnp.int32),
        mem_button_timer=jnp.zeros((h, w), dtype=jnp.int32),
        recipe_fiber=jnp.ones((r,), dtype=jnp.bool_),
        partner_fiber=jnp.array(partner_fiber_init, dtype=jnp.int32),
        prev_other_vis=jnp.array(False),
        prev_other_y=jnp.array(0, dtype=jnp.int32),
        prev_other_x=jnp.array(0, dtype=jnp.int32),
        prev_other_dir=jnp.array(0, dtype=jnp.int32),
        prev_other_empty=jnp.array(True),
        prev_cnt_items=jnp.zeros((h, w), dtype=jnp.bool_),
        ignore_cnt_streak=jnp.array(0, dtype=jnp.int32),
        standoff_count=jnp.array(0, dtype=jnp.int32),
        prev_held_code=jnp.array(-1, dtype=jnp.int32),
        batch_supplied=jnp.zeros((k + 1,), dtype=jnp.int32),
        other_knows_recipe=jnp.array((topo.view_size == 0) or (topo.num_recipes <= 1)),
        btn_cooldown=jnp.array(0, dtype=jnp.int32),
        prev_vis_pot_busy=jnp.array(False),
    )


def _held_item_code(inv: jax.Array, k: int) -> jax.Array:
    """Encodes inventory `[plate, cooked, ing_0..ing_{K-1}]` as `-1=empty, 0..K-1=ing, K=plate, K+1=dish`."""
    has_dish = inv[1] > 0
    has_plate = (inv[0] > 0) & ~has_dish
    has_ing = jnp.sum(inv[2:]) > 0
    ing_idx = jnp.argmax(inv[2:])
    return jnp.where(
        has_dish,
        k + 1,
        jnp.where(has_plate, k, jnp.where(has_ing, ing_idx, -1)),
    )


def _update_batch_supplied(
    topo: KitchenTopology,
    carry: FiberCarry,
    my_y: jax.Array,
    my_x: jax.Array,
    my_dir: jax.Array,
    cur_held_code: jax.Array,
    mem_plate: jax.Array,
    mem_cooked: jax.Array,
    mem_ings: jax.Array,
    rec_fib: jax.Array,
    reset_on_delivery: jax.Array,
) -> jax.Array:
    """Updates supplier bridge handoff counts `[ing_0..ing_{K-1}, plate]` for disconnected rooms."""
    h, w, k = topo.height, topo.width, topo.num_ingredients
    fy = jnp.clip(my_y + DIR_DY[my_dir], 0, h - 1)
    fx = jnp.clip(my_x + DIR_DX[my_dir], 0, w - 1)
    just_bridged = (
        carry.initialized
        & (carry.last_cmd_dir == 5)
        & (cur_held_code == -1)
        & topo.shared_bridges[fy, fx]
        & (carry.prev_held_code >= 0)
        & (carry.prev_held_code <= k)
    )
    inc_idx = jnp.clip(carry.prev_held_code, 0, k)
    bs1 = jnp.where(
        just_bridged,
        carry.batch_supplied.at[inc_idx].add(1),
        carry.batch_supplied,
    )
    min_req = jnp.min(
        jnp.where(rec_fib[:, None], topo.possible_recipes_counts, 99), axis=0
    )
    quota_done = jnp.all(bs1[:k] >= min_req) & (bs1[k] >= 1)
    bridge_ings_clear = ~jnp.any(
        topo.shared_bridges & ((mem_cooked > 0) | (jnp.sum(mem_ings, axis=-1) > 0))
    )
    has_staged_plate = jnp.any(
        topo.shared_bridges & (mem_plate > 0) & (mem_cooked == 0)
    )
    stationary_reset = (not topo.sample_recipe_on_delivery) & (
        (cur_held_code == k + 1) | (quota_done & bridge_ings_clear)
    )
    reset_vec = jnp.where(
        reset_on_delivery | (cur_held_code == k + 1),
        jnp.zeros((k + 1,), dtype=jnp.int32),
        jnp.zeros((k + 1,), dtype=jnp.int32)
        .at[k]
        .set(has_staged_plate.astype(jnp.int32)),
    )
    return jnp.where(reset_on_delivery | stationary_reset, reset_vec, bs1)


def _step_cell(
    walkable: jax.Array, h: int, w: int, y: jax.Array, x: jax.Array, d: jax.Array
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Kinematic transition for internal command `d` in `0..5`."""
    is_move = d < 4
    md = jnp.minimum(d, 3)
    ny = jnp.clip(y + DIR_DY[md], 0, h - 1)
    nx = jnp.clip(x + DIR_DX[md], 0, w - 1)
    can_enter = is_move & walkable[ny, nx]
    out_y = jnp.where(can_enter, ny, y)
    out_x = jnp.where(can_enter, nx, x)
    return out_y, out_x, jnp.where(is_move, md, d)


def _localize_partial_view(
    topo: KitchenTopology,
    obs_static_patch: jax.Array,
    pred_y: jax.Array,
    pred_x: jax.Array,
    prev_y: jax.Array,
    prev_x: jax.Array,
    initialized: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Exact decentralized ego localization from cropped `(2V+1, 2V+1)` static channels."""
    h, w, v = topo.height, topo.width, topo.view_size
    win = 2 * v + 1

    def _match_at(idx: jax.Array) -> jax.Array:
        cy = idx // w
        cx = idx % w
        ref = jax.lax.dynamic_slice(
            topo.padded_static_patch,
            (cy, cx, 0),
            (win, win, 6 + topo.num_ingredients),
        )
        mismatches = jnp.sum(
            jnp.abs(ref.astype(jnp.int32) - obs_static_patch.astype(jnp.int32))
        )
        # Break any periodic wall symmetry via kinematic continuity with predicted/previous cell:
        kin_pen = jnp.where(
            initialized,
            jnp.minimum(
                jnp.abs(cy - pred_y) + jnp.abs(cx - pred_x),
                jnp.abs(cy - prev_y) + jnp.abs(cx - prev_x) + 1,
            ),
            0,
        )
        walk_pen = jnp.where(topo.walkable[cy, cx], 0, 100000)
        return mismatches * 1000 + kin_pen + walk_pen

    scores = jax.vmap(_match_at)(jnp.arange(h * w, dtype=jnp.int32))
    best_idx = jnp.argmin(scores)
    return best_idx // w, best_idx % w


def _parse_and_update_carry_v1(
    topo: KitchenTopology, carry: FiberCarry, obs_i: jax.Array
) -> Tuple[
    FiberCarry,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Parses 26-channel `Overcooked` v1 observation into ego/partner state and dynamic memory."""
    w = topo.width
    obs_i32 = obs_i.astype(jnp.int32)

    ego_flat = jnp.argmax(obs_i32[:, :, 0].reshape(-1))
    my_y, my_x = ego_flat // w, ego_flat % w
    my_dir = jnp.argmax(obs_i32[my_y, my_x, 2:6])

    other_flat = jnp.argmax(obs_i32[:, :, 1].reshape(-1))
    other_vis = jnp.any(obs_i32[:, :, 1] > 0)
    other_y, other_x = other_flat // w, other_flat % w
    other_dir = jnp.argmax(obs_i32[other_y, other_x, 6:10])

    # Dynamic layers:
    # ch 16: onions in idle pot (0..3); ch 18: onions in cooking/ready pot or counter/held dish (0 or 3)
    # ch 20: pot cooking timer (19..1); ch 21: soup ready (pot or counter/held dish)
    # ch 22: plate (counter or held); ch 23: onion (counter or held)
    plate_grid = obs_i32[:, :, 22]
    onion_loose = obs_i32[:, :, 23]
    pot_timer = obs_i32[:, :, 20] * topo.pots.astype(jnp.int32)
    pot_ready = (obs_i32[:, :, 21] > 0) & topo.pots
    pot_onions = jnp.where(
        topo.pots,
        obs_i32[:, :, 16] + jnp.where((pot_timer > 0) | pot_ready, 3, 0),
        0,
    )

    # Loose dish on counter (ready soup not on pot and not on agent cells):
    ego_mask = (jnp.arange(topo.height)[:, None] == my_y) & (
        jnp.arange(w)[None, :] == my_x
    )
    other_mask = (
        other_vis
        & (jnp.arange(topo.height)[:, None] == other_y)
        & (jnp.arange(w)[None, :] == other_x)
    )
    agent_cells = ego_mask | other_mask
    counter_dish = (obs_i32[:, :, 21] > 0) & ~topo.pots & ~agent_cells

    mem_plate = jnp.where(
        ~agent_cells,
        (plate_grid > 0).astype(jnp.int32) | counter_dish.astype(jnp.int32),
        0,
    )
    mem_cooked = jnp.where(
        topo.pots, pot_ready.astype(jnp.int32), counter_dish.astype(jnp.int32)
    )
    mem_ings = jnp.where(
        topo.pots,
        pot_onions,
        jnp.where(~agent_cells, onion_loose + counter_dish.astype(jnp.int32) * 3, 0),
    )[:, :, None]

    # Ego inventory `[plate, cooked, onion_cnt]`:
    my_has_dish = obs_i32[my_y, my_x, 21] > 0
    my_has_plate = (obs_i32[my_y, my_x, 22] > 0) | my_has_dish
    my_ing = jnp.where(my_has_dish, 3, obs_i32[my_y, my_x, 23])[None]
    my_inv = jnp.concatenate(
        [
            my_has_plate.astype(jnp.int32)[None],
            my_has_dish.astype(jnp.int32)[None],
            my_ing,
        ]
    )

    other_has_dish = other_vis & (obs_i32[other_y, other_x, 21] > 0)
    other_has_plate = (other_vis & (obs_i32[other_y, other_x, 22] > 0)) | other_has_dish
    other_ing = jnp.where(
        other_has_dish, 3, jnp.where(other_vis, obs_i32[other_y, other_x, 23], 0)
    )[None]
    other_inv = jnp.concatenate(
        [
            other_has_plate.astype(jnp.int32)[None],
            other_has_dish.astype(jnp.int32)[None],
            other_ing,
        ]
    )

    cur_held_v1 = _held_item_code(my_inv, 1)
    bs_v1 = _update_batch_supplied(
        topo,
        carry,
        my_y,
        my_x,
        my_dir,
        cur_held_v1,
        mem_plate,
        mem_cooked,
        mem_ings,
        carry.recipe_fiber,
        jnp.array(False),
    )
    updated = carry.replace(
        ego_y=my_y,
        ego_x=my_x,
        ego_dir=my_dir,
        initialized=jnp.array(True),
        mem_plate=mem_plate,
        mem_cooked=mem_cooked,
        mem_ings=mem_ings,
        mem_pot_timer=pot_timer,
        prev_held_code=cur_held_v1,
        batch_supplied=bs_v1,
    )
    return (
        updated,
        my_y,
        my_x,
        my_dir,
        my_inv,
        other_vis,
        other_y,
        other_x,
        other_dir,
        other_inv,
    )


def _parse_and_update_carry_v2(
    topo: KitchenTopology, carry: FiberCarry, obs_i: jax.Array
) -> Tuple[
    FiberCarry,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Parses `OvercookedV2` full or cropped `(2V+1, 2V+1)` observation and updates epistemic fibers."""
    h, w, k, v = topo.height, topo.width, topo.num_ingredients, topo.view_size
    obs_i32 = obs_i.astype(jnp.int32)

    agent_ch = 7 + k
    static_start = 2 * agent_ch
    pile_end = static_start + 6 + k
    ing_start = pile_end
    rec_start = ing_start + 2 + k
    extra_start = rec_start + 2 + k

    if v == 0:
        ego_flat = jnp.argmax(obs_i32[:, :, 0].reshape(-1))
        my_y, my_x = ego_flat // w, ego_flat % w
        vy_ego, vx_ego = my_y, my_x
    else:
        pred_y, pred_x, _ = _step_cell(
            topo.walkable, h, w, carry.ego_y, carry.ego_x, carry.last_cmd_dir
        )
        obs_static_patch = obs_i32[:, :, static_start:pile_end]
        my_y, my_x = _localize_partial_view(
            topo,
            obs_static_patch,
            pred_y,
            pred_x,
            carry.ego_y,
            carry.ego_x,
            carry.initialized,
        )
        vy_ego, vx_ego = jnp.array(v, dtype=jnp.int32), jnp.array(v, dtype=jnp.int32)

    my_dir = jnp.argmax(obs_i32[vy_ego, vx_ego, 1:5])
    my_inv = obs_i32[vy_ego, vx_ego, 5:agent_ch]  # [plate, cooked, ing_0..ing_{K-1}]

    other_pos_ch = obs_i32[:, :, agent_ch]
    other_vis = jnp.any(other_pos_ch > 0)
    other_flat = jnp.argmax(other_pos_ch.reshape(-1))
    win_w = obs_i32.shape[1]
    ovy, ovx = other_flat // win_w, other_flat % win_w
    if v == 0:
        other_y, other_x = ovy, ovx
    else:
        other_y = jnp.clip(my_y + (ovy - v), 0, h - 1)
        other_x = jnp.clip(my_x + (ovx - v), 0, w - 1)
    other_dir = jnp.where(
        other_vis,
        jnp.argmax(obs_i32[ovy, ovx, agent_ch + 1 : agent_ch + 5]),
        carry.prev_other_dir,
    )
    other_inv = jnp.where(
        other_vis,
        obs_i32[ovy, ovx, agent_ch + 5 : 2 * agent_ch],
        jnp.zeros((2 + k,), dtype=jnp.int32),
    )

    # Advance unobserved timers one step before overlaying fresh visible cells:
    aged_timer = jnp.maximum(carry.mem_pot_timer - 1, 0)
    newly_cooked = (carry.mem_pot_timer == 1) & topo.pots
    aged_cooked = jnp.where(newly_cooked, 1, carry.mem_cooked)
    aged_btn = jnp.maximum(carry.mem_button_timer - 1, 0)

    if v == 0:
        mem_plate = obs_i32[:, :, ing_start]
        mem_cooked = obs_i32[:, :, ing_start + 1]
        mem_ings = obs_i32[:, :, ing_start + 2 : ing_start + 2 + k]
        mem_pot_timer = obs_i32[:, :, extra_start] * topo.pots.astype(jnp.int32)
        vis_rec_layers = obs_i32[:, :, rec_start + 2 : rec_start + 2 + k]
        btn_active_vis = (obs_i32[:, :, static_start + 4] > 0) & (
            jnp.sum(vis_rec_layers, axis=-1) == 3
        )
        mem_btn = jnp.where(btn_active_vis, jnp.maximum(aged_btn, 1), 0)
        new_delivery = (
            obs_i32[:, :, extra_start + 1].any()
            if topo.indicate_successful_delivery
            else jnp.array(False)
        )
    else:
        # Overlay visible `(2V+1, 2V+1)` window onto `(H, W)` memory at `(my_y - v, my_x - v)`:
        yy, xx = jnp.meshgrid(
            jnp.arange(h, dtype=jnp.int32),
            jnp.arange(w, dtype=jnp.int32),
            indexing="ij",
        )
        wy = yy - my_y + v
        wx = xx - my_x + v
        in_win = (wy >= 0) & (wy < 2 * v + 1) & (wx >= 0) & (wx < 2 * v + 1)
        cwy = jnp.clip(wy, 0, 2 * v)
        cwx = jnp.clip(wx, 0, 2 * v)

        mem_plate = jnp.where(in_win, obs_i32[cwy, cwx, ing_start], carry.mem_plate)
        mem_cooked = jnp.where(in_win, obs_i32[cwy, cwx, ing_start + 1], aged_cooked)
        mem_ings = jnp.where(
            in_win[:, :, None],
            obs_i32[cwy, cwx, ing_start + 2 : ing_start + 2 + k],
            carry.mem_ings,
        )
        mem_pot_timer = jnp.where(
            in_win,
            obs_i32[cwy, cwx, extra_start] * topo.pots.astype(jnp.int32),
            aged_timer,
        )
        vis_rec_layers = obs_i32[:, :, rec_start + 2 : rec_start + 2 + k]
        win_btn_active = (obs_i32[cwy, cwx, static_start + 4] > 0) & (
            jnp.sum(obs_i32[cwy, cwx, rec_start + 2 : rec_start + 2 + k], axis=-1) == 3
        )
        mem_btn = jnp.where(
            in_win, jnp.where(win_btn_active, jnp.maximum(aged_btn, 1), 0), aged_btn
        )
        new_delivery = (
            obs_i32[:, :, extra_start + 1].any()
            if topo.indicate_successful_delivery
            else jnp.array(False)
        )

    # Detect dynamic recipe resampling on delivery when `sample_recipe_on_delivery` is enabled:
    ego_just_delivered = (
        carry.initialized
        & (carry.last_cmd_dir == 5)
        & (my_inv[1] == 0)
        & (jnp.sum(my_inv[2:]) == 0)
        & (carry.prev_held_code == k + 1)
        & topo.goals[
            jnp.clip(my_y + DIR_DY[my_dir], 0, h - 1),
            jnp.clip(my_x + DIR_DX[my_dir], 0, w - 1),
        ]
    )
    delivery_event = new_delivery | ego_just_delivered
    rec_fib = jnp.where(
        topo.sample_recipe_on_delivery & delivery_event,
        jnp.ones((topo.num_recipes,), dtype=jnp.bool_),
        carry.recipe_fiber,
    )

    # 1. Direct indicator contraction (`warrants-refine` from visible `R` or active `L`):
    rec_totals = jnp.sum(vis_rec_layers, axis=-1)
    has_ind_obs = jnp.any(rec_totals == 3)
    best_ind_flat = jnp.argmax((rec_totals == 3).astype(jnp.int32).reshape(-1))
    ind_counts = vis_rec_layers.reshape(-1, k)[best_ind_flat]  # (K,)
    exact_match = jnp.all(topo.possible_recipes_counts == ind_counts[None, :], axis=-1)
    rec_fib = jnp.where(has_ind_obs & jnp.any(exact_match), exact_match, rec_fib)

    # 2. Grounded physical-evidence contraction (`knowledge-after` from partner pot/bridge placements):
    evidence_mask = (
        (topo.pots | topo.shared_bridges)
        & (jnp.sum(mem_ings, axis=-1) > 0)
        & (mem_plate == 0)
    )
    has_phys_ev = jnp.any(evidence_mask)
    ev_flat = jnp.argmax(
        (evidence_mask.astype(jnp.int32) * jnp.sum(mem_ings, axis=-1)).reshape(-1)
    )
    ev_counts = mem_ings.reshape(-1, k)[ev_flat]
    superset_match = rec_fib & jnp.all(
        topo.possible_recipes_counts >= ev_counts[None, :], axis=-1
    )
    rec_fib = jnp.where(
        has_phys_ev & ~has_ind_obs & jnp.any(superset_match),
        superset_match,
        rec_fib,
    )
    rec_fib = jnp.where(
        jnp.any(rec_fib), rec_fib, jnp.ones((topo.num_recipes,), dtype=jnp.bool_)
    )

    cur_held_v2 = _held_item_code(my_inv, k)
    bs_v2 = _update_batch_supplied(
        topo,
        carry,
        my_y,
        my_x,
        my_dir,
        cur_held_v2,
        mem_plate,
        mem_cooked,
        mem_ings,
        rec_fib,
        delivery_event,
    )

    okr0 = jnp.where(
        topo.sample_recipe_on_delivery & delivery_event,
        jnp.array((topo.view_size == 0) or (topo.num_recipes <= 1)),
        carry.other_knows_recipe,
    )
    okr1 = (
        okr0
        | (other_vis & topo.indicator_vantage[other_y, other_x])
        | jnp.any(mem_btn > 0)
    )

    vis_pot_busy = jnp.any(
        topo.pots
        & ((mem_cooked > 0) | (mem_pot_timer > 0) | (jnp.sum(mem_ings, axis=-1) >= 3))
    )
    pot_just_emptied = carry.initialized & carry.prev_vis_pot_busy & ~vis_pot_busy
    fy_btn = jnp.clip(my_y + DIR_DY[my_dir], 0, h - 1)
    fx_btn = jnp.clip(my_x + DIR_DX[my_dir], 0, w - 1)
    just_pressed_btn = (
        carry.initialized
        & (carry.last_cmd_dir == 5)
        & topo.button_indicators[fy_btn, fx_btn]
    )
    cd_aged = jnp.where(
        delivery_event | pot_just_emptied,
        0,
        jnp.maximum(carry.btn_cooldown - 1, 0),
    )
    btn_cd_next = jnp.where(just_pressed_btn, 48, cd_aged)

    updated = carry.replace(
        ego_y=my_y,
        ego_x=my_x,
        ego_dir=my_dir,
        initialized=jnp.array(True),
        mem_plate=mem_plate,
        mem_cooked=mem_cooked,
        mem_ings=mem_ings,
        mem_pot_timer=mem_pot_timer,
        mem_button_timer=mem_btn,
        recipe_fiber=rec_fib,
        prev_held_code=cur_held_v2,
        batch_supplied=bs_v2,
        other_knows_recipe=okr1,
        btn_cooldown=btn_cd_next,
        prev_vis_pot_busy=vis_pot_busy,
    )
    return (
        updated,
        my_y,
        my_x,
        my_dir,
        my_inv,
        other_vis,
        other_y,
        other_x,
        other_dir,
        other_inv,
    )


def _dynamic_wavefront_cost(
    walk_mask: jax.Array,
    target_feat_mask: jax.Array,
    start_y: jax.Array,
    start_x: jax.Array,
    start_dir: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Obstacle-aware wavefront interaction cost, first direction, and distance field inside `jax.jit`."""
    h, w = walk_mask.shape
    # If feature is at (y-1, x), standing at (y, x) facing UP (0, dy=-1) faces (y-1, x):
    goal_face_0 = (
        jnp.pad(target_feat_mask[:-1, :], ((1, 0), (0, 0)), constant_values=False)
        & walk_mask
    )
    # Feature at (y+1, x): stand at (y, x) facing DOWN (1, dy=+1):
    goal_face_1 = (
        jnp.pad(target_feat_mask[1:, :], ((0, 1), (0, 0)), constant_values=False)
        & walk_mask
    )
    # Feature at (y, x+1): stand at (y, x) facing RIGHT (2, dx=+1):
    goal_face_2 = (
        jnp.pad(target_feat_mask[:, 1:], ((0, 0), (0, 1)), constant_values=False)
        & walk_mask
    )
    # Feature at (y, x-1): stand at (y, x) facing LEFT (3, dx=-1):
    goal_face_3 = (
        jnp.pad(target_feat_mask[:, :-1], ((0, 0), (1, 0)), constant_values=False)
        & walk_mask
    )
    goal_orient = jnp.stack(
        [goal_face_0, goal_face_1, goal_face_2, goal_face_3], axis=-1
    )

    already_aligned = goal_orient[start_y, start_x, start_dir]

    # Backward value iteration over `(H, W, 4)` oriented floor states (max_iters <= min(H*W + 2, 36)):
    dist0 = jnp.where(goal_orient, 1, INF_COST).astype(jnp.int32)

    def _relax_step(_i: int, dist: jax.Array) -> jax.Array:
        # Taking move action `a in 0..3` from `(y, x, any_dir)` transitions to `(ny, nx, a)` if `walk_mask[ny, nx]` else `(y, x, a)`:
        c_up = jnp.where(
            jnp.pad(walk_mask[:-1, :], ((1, 0), (0, 0)), constant_values=False),
            jnp.pad(dist[:-1, :, 0], ((1, 0), (0, 0)), constant_values=INF_COST),
            dist[:, :, 0],
        )
        c_dn = jnp.where(
            jnp.pad(walk_mask[1:, :], ((0, 1), (0, 0)), constant_values=False),
            jnp.pad(dist[1:, :, 1], ((0, 1), (0, 0)), constant_values=INF_COST),
            dist[:, :, 1],
        )
        c_rt = jnp.where(
            jnp.pad(walk_mask[:, 1:], ((0, 0), (0, 1)), constant_values=False),
            jnp.pad(dist[:, 1:, 2], ((0, 0), (0, 1)), constant_values=INF_COST),
            dist[:, :, 2],
        )
        c_lt = jnp.where(
            jnp.pad(walk_mask[:, :-1], ((0, 0), (1, 0)), constant_values=False),
            jnp.pad(dist[:, :-1, 3], ((0, 0), (1, 0)), constant_values=INF_COST),
            dist[:, :, 3],
        )
        best_next = jnp.minimum(jnp.minimum(c_up, c_dn), jnp.minimum(c_rt, c_lt)) + 1
        best_next = jnp.where(walk_mask, best_next, INF_COST)
        return jnp.minimum(dist, best_next[:, :, None])

    max_iters = min(h + w + 6, 18)
    dist_final = jax.lax.fori_loop(0, max_iters, _relax_step, dist0)

    # Evaluate first move action `a in 0..3` from `(start_y, start_x, start_dir)`:
    def _act_cost(a: jax.Array) -> jax.Array:
        ny, nx, _ = _step_cell(walk_mask, h, w, start_y, start_x, a)
        return 1 + dist_final[ny, nx, a]

    act_costs = jax.vmap(_act_cost)(jnp.arange(4, dtype=jnp.int32))
    best_a = jnp.argmin(act_costs)
    best_c = jnp.where(already_aligned, 1, act_costs[best_a])
    best_dir = jnp.where(already_aligned, 5, jnp.where(best_c < INF_COST, best_a, 4))
    return best_c, best_dir, dist_final


def _best_static_target(
    topo: KitchenTopology,
    comp_val: jax.Array,
    pos_idx: jax.Array,
    dir_idx: jax.Array,
    feat_mask: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """O(1) precomputed table lookup for best target feature in `feat_mask`: `(cost, first_dir, feat_idx)`."""
    costs = topo.interact_cost[pos_idx, dir_idx]  # (H*W,)
    fdirs = topo.interact_first_dir[pos_idx, dir_idx]
    flat_mask = feat_mask.reshape(-1)
    masked_costs = jnp.where(flat_mask, costs, INF_COST)
    best_f = jnp.argmin(masked_costs)
    best_c = masked_costs[best_f]
    return best_c, jnp.where(best_c < INF_COST, fdirs[best_f], 4), best_f


def _best_vantage_walk(
    topo: KitchenTopology,
    pos_idx: jax.Array,
    dir_idx: jax.Array,
    walk_goal_mask: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """O(1) lookup to step onto the closest walkable vantage cell (e.g. bringing `R` into `view_size`)."""
    costs = topo.stand_cost[pos_idx, dir_idx]
    fdirs = topo.stand_first_dir[pos_idx, dir_idx]
    masked = jnp.where(walk_goal_mask.reshape(-1), costs, INF_COST)
    best_idx = jnp.argmin(masked)
    best_c = masked[best_idx]
    return best_c, jnp.where(best_c < INF_COST, fdirs[best_idx], 4)


def _subgoal_responder_dir(
    topo: KitchenTopology,
    mem_plate: jax.Array,
    mem_cooked: jax.Array,
    mem_ings: jax.Array,
    mem_pot_timer: jax.Array,
    recipe_counts: jax.Array,  # (K,)
    py: jax.Array,
    px: jax.Array,
    pdir: jax.Array,
    pinv: jax.Array,  # [plate, cooked, ing_0..ing_{K-1}]
    other_has_plate: jax.Array,
    uses_counters: jax.Array,
) -> jax.Array:
    """Pure-JAX subgoal responder (`GreedyHumanModel` generalization for v1 and v2)."""
    w, k = topo.width, topo.num_ingredients
    p_idx = py * w + px
    p_comp = topo.comp_id[py, px]

    has_plate = (pinv[0] > 0) & (pinv[1] == 0)
    has_dish = pinv[1] > 0
    held_ings = pinv[2:]
    has_ing = jnp.sum(held_ings) > 0
    is_empty = ~has_plate & ~has_dish & ~has_ing

    pot_tot_ings = jnp.sum(mem_ings, axis=-1)
    pot_ready = topo.pots & (mem_cooked > 0)
    pot_cooking = topo.pots & (mem_pot_timer > 0)
    pot_idle = topo.pots & ~pot_ready & ~pot_cooking
    pot_full_idle = pot_idle & (pot_tot_ings == 3)
    pot_part_or_empty = pot_idle & (pot_tot_ings < 3)

    cnt_mask = jnp.where(uses_counters, topo.counters, jnp.zeros_like(topo.counters))
    cnt_dish = cnt_mask & (mem_cooked > 0) & (mem_plate > 0)
    cnt_plate = cnt_mask & (mem_plate > 0) & (mem_cooked == 0)

    # Needed ingredients across unfilled idle pots:
    pot_deficits = (
        jnp.maximum(recipe_counts[None, None, :] - mem_ings, 0)
        * pot_part_or_empty[:, :, None]
    )
    any_pot_needs = jnp.any(pot_deficits > 0, axis=(0, 1))  # (K,)
    needed_ing_mask = jnp.where(
        jnp.any(any_pot_needs), any_pot_needs, recipe_counts > 0
    )

    # Ingredient sources (dispensers + optional staged counter ingredients):
    def _ing_src(i: int) -> jax.Array:
        pile_i = topo.ing_piles[i]
        cnt_i = cnt_mask & (mem_ings[:, :, i] > 0) & (mem_plate == 0)
        return jnp.where(needed_ing_mask[i], pile_i | cnt_i, jnp.zeros_like(pile_i))

    ing_sources = jnp.any(jnp.stack([_ing_src(i) for i in range(k)], axis=0), axis=0)

    # Which idle pots accept the specific ingredient currently held:
    held_ing_idx = jnp.argmax(held_ings)
    valid_pots_for_held = pot_part_or_empty & (
        mem_ings[:, :, held_ing_idx] < recipe_counts[held_ing_idx]
    )
    valid_pots_for_held = jnp.where(
        jnp.any(valid_pots_for_held), valid_pots_for_held, pot_part_or_empty
    )

    # Reachable mask check via finite precomputed interaction cost:
    reach_feat = topo.interact_cost[p_idx, pdir] < INF_COST
    reach_hw = reach_feat.reshape(topo.height, w)

    ready_or_cook_reach = jnp.any((pot_ready | pot_cooking) & reach_hw)
    full_idle_reach = jnp.any(pot_full_idle & reach_hw)
    cnt_dish_reach = jnp.any(cnt_dish & reach_hw)

    empty_targets = jnp.where(
        cnt_dish_reach,
        cnt_dish,
        jnp.where(
            topo.start_cooking_interaction & full_idle_reach,
            pot_full_idle,
            jnp.where(
                ready_or_cook_reach
                & ~other_has_plate
                & jnp.any((topo.plate_piles | cnt_plate) & reach_hw),
                topo.plate_piles | cnt_plate,
                jnp.where(
                    jnp.any(ing_sources & reach_hw),
                    ing_sources,
                    topo.plate_piles | cnt_plate,
                ),
            ),
        ),
    )

    ing_targets = jnp.where(
        jnp.any(valid_pots_for_held & reach_hw),
        valid_pots_for_held,
        jnp.where(
            uses_counters,
            topo.shared_bridges & (mem_plate == 0) & (pot_tot_ings == 0),
            valid_pots_for_held,
        ),
    )

    plate_targets = jnp.where(
        jnp.any(pot_ready & reach_hw),
        pot_ready,
        jnp.where(
            jnp.any(pot_cooking & reach_hw),
            pot_cooking,
            jnp.where(
                jnp.any(pot_full_idle & reach_hw),
                pot_full_idle,
                jnp.where(
                    uses_counters,
                    topo.shared_bridges & (mem_plate == 0) & (pot_tot_ings == 0),
                    pot_ready,
                ),
            ),
        ),
    )

    dish_targets = jnp.where(
        jnp.any(topo.goals & reach_hw),
        topo.goals,
        jnp.where(
            uses_counters,
            topo.shared_bridges & (mem_plate == 0) & (pot_tot_ings == 0),
            topo.goals,
        ),
    )

    target_mask = jnp.where(
        has_dish,
        dish_targets,
        jnp.where(
            has_plate,
            plate_targets,
            jnp.where(has_ing, ing_targets, empty_targets),
        ),
    )

    _c, fdir, _f = _best_static_target(topo, p_comp, p_idx, pdir, target_mask)
    return fdir


def update_partner_fiber(
    topo: KitchenTopology,
    carry: FiberCarry,
    other_vis: jax.Array,
    other_y: jax.Array,
    other_x: jax.Array,
    other_dir: jax.Array,
    other_inv: jax.Array,
    cur_cnt_items: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Monotone partner convention-fiber contraction (`oc-fiber-step`, `warrants-refine`)."""
    fib0 = jnp.where(carry.partner_fiber == 0, 15, carry.partner_fiber)
    both_vis = carry.initialized & carry.prev_other_vis & other_vis

    other_empty_now = (
        (other_inv[0] == 0) & (other_inv[1] == 0) & (jnp.sum(other_inv[2:]) == 0)
    )
    fy = jnp.clip(carry.prev_other_y + DIR_DY[carry.prev_other_dir], 0, topo.height - 1)
    fx = jnp.clip(carry.prev_other_x + DIR_DX[carry.prev_other_dir], 0, topo.width - 1)

    # Detect counter pickup by partner (`prev_empty & ~now_empty` while facing a counter whose item vanished):
    used_counter = (
        both_vis
        & carry.prev_other_empty
        & ~other_empty_now
        & topo.counters[fy, fx]
        & carry.prev_cnt_items[fy, fx]
        & ~cur_cnt_items[fy, fx]
    )

    # Detect repeated counter-ignoring behavior when staged counter items were strictly closer than piles:
    prev_idx = carry.prev_other_y * topo.width + carry.prev_other_x
    cur_idx = other_y * topo.width + other_x
    all_piles = jnp.any(topo.ing_piles, axis=0) | topo.plate_piles
    c_cnt_prev, _, _ = _best_static_target(
        topo, jnp.array(0), prev_idx, carry.prev_other_dir, carry.prev_cnt_items
    )
    c_cnt_cur, _, _ = _best_static_target(
        topo, jnp.array(0), cur_idx, other_dir, carry.prev_cnt_items
    )
    c_pil_prev, _, _ = _best_static_target(
        topo, jnp.array(0), prev_idx, carry.prev_other_dir, all_piles
    )
    c_pil_cur, _, _ = _best_static_target(
        topo, jnp.array(0), cur_idx, other_dir, all_piles
    )

    moved_away_from_closer_cnt = (
        both_vis
        & carry.prev_other_empty
        & other_empty_now
        & (c_cnt_prev + 3 < c_pil_prev)
        & (c_pil_cur < c_pil_prev)
        & (c_cnt_prev < c_cnt_cur)
    )
    streak1 = carry.ignore_cnt_streak + moved_away_from_closer_cnt.astype(jnp.int32)
    ignored_counter = moved_away_from_closer_cnt & (streak1 >= 2)

    # Bit 2 (4) = no-counter subgoal responder falsified if `used_counter`;
    # Bit 1 (2) = counter-using subgoal responder falsified if `ignored_counter`:
    f1 = jnp.where(used_counter, fib0 & ~jnp.array(4, dtype=jnp.int32), fib0)
    f2 = jnp.where(ignored_counter, f1 & ~jnp.array(2, dtype=jnp.int32), f1)
    f_out = jnp.where(f2 == 0, jnp.array(8, dtype=jnp.int32), f2)
    return f_out, streak1


def compute_partner_next_fiber(
    topo: KitchenTopology,
    mem_plate: jax.Array,
    mem_cooked: jax.Array,
    mem_ings: jax.Array,
    mem_pot_timer: jax.Array,
    rep_recipe_counts: jax.Array,
    other_vis: jax.Array,
    other_y: jax.Array,
    other_x: jax.Array,
    other_dir: jax.Array,
    other_inv: jax.Array,
    my_has_plate: jax.Array,
    partner_fiber: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Constructs `(p_core_fiber, p_full_fiber)` `(H, W)` boolean masks over compatible partner moves."""
    h, w = topo.height, topo.width
    empty = jnp.zeros((h, w), dtype=jnp.bool_)

    def _when_visible() -> Tuple[jax.Array, jax.Array]:
        d_cnt = _subgoal_responder_dir(
            topo,
            mem_plate,
            mem_cooked,
            mem_ings,
            mem_pot_timer,
            rep_recipe_counts,
            other_y,
            other_x,
            other_dir,
            other_inv,
            my_has_plate,
            jnp.array(True),
        )
        d_noc = _subgoal_responder_dir(
            topo,
            mem_plate,
            mem_cooked,
            mem_ings,
            mem_pot_timer,
            rep_recipe_counts,
            other_y,
            other_x,
            other_dir,
            other_inv,
            my_has_plate,
            jnp.array(False),
        )
        ny_c, nx_c, _ = _step_cell(topo.walkable, h, w, other_y, other_x, d_cnt)
        ny_n, nx_n, _ = _step_cell(topo.walkable, h, w, other_y, other_x, d_noc)

        f_cnt = jnp.where(
            (partner_fiber & 2) != 0, empty.at[ny_c, nx_c].set(True), empty
        )
        f_noc = jnp.where(
            (partner_fiber & 4) != 0, empty.at[ny_n, nx_n].set(True), empty
        )
        core = f_cnt | f_noc
        core = jnp.where(jnp.any(core), core, empty.at[ny_c, nx_c].set(True))

        # Bit 3 (8): adjoins `other_pos` (stay/interact) + every cardinal step strictly decreasing distance to active targets
        other_has_plate = (other_inv[0] > 0) & (other_inv[1] == 0)
        other_has_dish = other_inv[1] > 0
        other_has_ing = jnp.sum(other_inv[2:]) > 0
        pot_ready = topo.pots & (mem_cooked > 0)
        pot_idle_open = (
            topo.pots
            & (mem_cooked == 0)
            & (mem_pot_timer == 0)
            & (jnp.sum(mem_ings, axis=-1) < 3)
        )
        pot_full_idle = (
            topo.pots
            & (mem_cooked == 0)
            & (mem_pot_timer == 0)
            & (jnp.sum(mem_ings, axis=-1) == 3)
        )
        all_ing_src = jnp.any(topo.ing_piles, axis=0) | (
            topo.counters & (jnp.sum(mem_ings, axis=-1) > 0)
        )
        all_plt_src = topo.plate_piles | (topo.counters & (mem_plate > 0))

        active_targets = jnp.where(
            other_has_dish,
            topo.goals | topo.shared_bridges,
            jnp.where(
                other_has_plate,
                pot_ready | pot_full_idle | (topo.pots & (mem_pot_timer > 0)),
                jnp.where(
                    other_has_ing,
                    pot_idle_open | topo.shared_bridges,
                    all_ing_src | all_plt_src | pot_full_idle,
                ),
            ),
        )
        o_idx = other_y * w + other_x
        d_cur, _, _ = _best_static_target(
            topo, jnp.array(0), o_idx, other_dir, active_targets
        )

        def _check_cardinal(d: jax.Array) -> jax.Array:
            ny, nx, _ = _step_cell(topo.walkable, h, w, other_y, other_x, d)
            moved = (ny != other_y) | (nx != other_x)
            n_idx = ny * w + nx
            d_nxt, _, _ = _best_static_target(
                topo, jnp.array(0), n_idx, d, active_targets
            )
            return jnp.where(
                moved & (d_cur < INF_COST) & (d_nxt < d_cur),
                empty.at[ny, nx].set(True),
                empty,
            )

        monotone_union = jnp.any(
            jax.vmap(_check_cardinal)(jnp.arange(4, dtype=jnp.int32)), axis=0
        )
        full = jnp.where(
            (partner_fiber & 8) != 0,
            core | empty.at[other_y, other_x].set(True) | monotone_union,
            core,
        )
        return core, full

    return jax.lax.cond(other_vis, _when_visible, lambda: (empty, empty))


def safe_over_fiber(
    my_y: jax.Array,
    my_x: jax.Array,
    other_vis: jax.Array,
    other_y: jax.Array,
    other_x: jax.Array,
    next_y: jax.Array,
    next_x: jax.Array,
    p_fiber: jax.Array,
) -> jax.Array:
    """Universal fiber-safety check `SafeAt(y)`: `forall p in p_fiber, ~Collide(me, p)`."""
    vert_hit = p_fiber[next_y, next_x]
    swap_hit = (
        other_vis & (next_y == other_y) & (next_x == other_x) & p_fiber[my_y, my_x]
    )
    return ~(vert_hit | swap_hit)


def _select_macro_task_for_agent(
    topo: KitchenTopology,
    agent_slot: Any,
    mem_plate: jax.Array,
    mem_cooked: jax.Array,
    mem_ings: jax.Array,
    mem_pot_timer: jax.Array,
    mem_button_timer: jax.Array,
    recipe_fiber: jax.Array,
    batch_supplied: jax.Array,
    ay: jax.Array,
    ax: jax.Array,
    adir: jax.Array,
    ainv: jax.Array,
    by: jax.Array,
    bx: jax.Array,
    b_vis: jax.Array,
    binv: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Synthesizes macro-quotient subgoal `(target_feat_mask, is_walk_vantage, walk_vantage_mask)`."""
    h, w, k = topo.height, topo.width, topo.num_ingredients
    a_idx = ay * w + ax
    reach_feat = (topo.interact_cost[a_idx, adir] < INF_COST).reshape(h, w)
    reach_walk = (topo.stand_cost[a_idx, adir] < INF_COST).reshape(h, w)

    has_plate = (ainv[0] > 0) & (ainv[1] == 0)
    has_dish = ainv[1] > 0
    held_ings = ainv[2:]
    has_ing = jnp.sum(held_ings) > 0
    held_ing_idx = jnp.argmax(held_ings)

    other_has_plate = b_vis & (binv[0] > 0) & (binv[1] == 0)
    other_has_dish = b_vis & (binv[1] > 0)

    # Universal recipe-fiber lower and upper bounds (`SafeAt` over `recipe_fiber`):
    min_req = jnp.min(
        jnp.where(recipe_fiber[:, None], topo.possible_recipes_counts, 99),
        axis=0,
    )
    max_req = jnp.max(
        jnp.where(recipe_fiber[:, None], topo.possible_recipes_counts, 0),
        axis=0,
    )
    fiber_singleton = jnp.sum(recipe_fiber.astype(jnp.int32)) == 1

    pot_tot = jnp.sum(mem_ings, axis=-1)
    pot_ready = topo.pots & (mem_cooked > 0)
    pot_cooking = topo.pots & (mem_pot_timer > 0)
    pot_idle = topo.pots & ~pot_ready & ~pot_cooking
    pot_full_idle = pot_idle & (pot_tot == 3)
    pot_open = pot_idle & (pot_tot < 3)

    any_pot_reach = jnp.any(topo.pots & reach_feat)
    any_pile_reach = jnp.any(jnp.any(topo.ing_piles, axis=0) & reach_feat)
    any_bridge_reach = jnp.any(topo.shared_bridges & reach_feat)
    isolated_pot_chef = (
        topo.disconnected_rooms & any_pot_reach & ~any_pile_reach & any_bridge_reach
    )

    # Pots where adding 1 copy of `ing` is UNIVERSALLY warranted across `recipe_fiber`
    # (or warranted via grounded bridge handoff from the indicator-observing supplier in `two_rooms`):
    def _warranted_pots_for_ing(ing_i: int) -> jax.Array:
        return pot_open & ((mem_ings[:, :, ing_i] < min_req[ing_i]) | isolated_pot_chef)

    warranted_pots_by_ing = jnp.stack(
        [_warranted_pots_for_ing(i) for i in range(k)], axis=0
    )

    # Counter items:
    cnt_empty = topo.counters & (mem_plate == 0) & (pot_tot == 0)
    bridge_empty = topo.shared_bridges & (mem_plate == 0) & (pot_tot == 0)
    drop_bridge = jnp.where(jnp.any(bridge_empty & reach_feat), bridge_empty, cnt_empty)

    cnt_dish = topo.counters & (mem_plate > 0) & (mem_cooked > 0)
    cnt_plate = topo.counters & (mem_plate > 0) & (mem_cooked == 0)
    cnt_ings = jnp.stack(
        [topo.counters & (mem_plate == 0) & (mem_ings[:, :, i] > 0) for i in range(k)],
        axis=0,
    )

    # Epistemic fiber-refinement availability (`warrants-refine`):
    vantage_reach = (
        topo.indicator_vantage & reach_walk & ~topo.indicator_vantage[ay, ax]
    )
    can_scan_r = ~fiber_singleton & jnp.any(vantage_reach)
    active_btn = jnp.any(mem_button_timer > 0)
    btn_reach = topo.button_indicators & reach_feat & ~active_btn
    # Either ego needs `L` to resolve its own ambiguous `recipe_fiber`, OR ego is in an isolated
    # indicator/button sender room (`~any_pot_reach & ~any_bridge_reach`, e.g. `grounded_coord_simple`)
    # transmitting the observed recipe across `L` once per soup cycle to the pot-room partner:
    sender_room_btn = (
        ~any_pot_reach
        & ~any_bridge_reach
        & jnp.any(btn_reach)
        & ~jnp.any(pot_ready | pot_cooking | pot_full_idle)
    )
    can_press_btn = sender_room_btn | (
        ~fiber_singleton
        & ~jnp.any(topo.indicator_vantage & reach_walk)
        & jnp.any(btn_reach)
    )

    # 1. Holding plated cooked dish -> deliver to GOAL if reachable, else pass across `drop_bridge`!
    goal_reach = topo.goals & reach_feat
    t_dish = jnp.where(jnp.any(goal_reach), goal_reach, drop_bridge)

    # 2. Holding clean plate -> pick up ready/cooking/full pot if reachable; in supplier room without pots, bridge it!
    pot_for_plate = jnp.where(
        jnp.any(pot_ready & reach_feat),
        pot_ready,
        jnp.where(
            jnp.any(pot_cooking & reach_feat),
            pot_cooking,
            jnp.where(
                jnp.any(pot_full_idle & reach_feat)
                & (not topo.start_cooking_interaction),
                pot_full_idle,
                jnp.where(
                    ~any_pot_reach
                    | (
                        topo.start_cooking_interaction
                        & jnp.any(pot_full_idle & reach_feat)
                    ),
                    drop_bridge,
                    pot_ready | pot_cooking,
                ),
            ),
        ),
    )

    # 3. Holding ingredient `held_ing_idx`:
    warr_held_pot = pot_open & (
        (mem_ings[:, :, held_ing_idx] < min_req[held_ing_idx]) | isolated_pot_chef
    )
    held_allowed = (max_req[held_ing_idx] > 0) | isolated_pot_chef
    non_bridge_empty = jnp.where(
        jnp.any((cnt_empty & ~topo.shared_bridges) & reach_feat),
        cnt_empty & ~topo.shared_bridges,
        drop_bridge,
    )
    t_ing = jnp.where(
        jnp.any(warr_held_pot & reach_feat),
        warr_held_pot,
        jnp.where(
            ~any_pot_reach & held_allowed & any_bridge_reach,
            drop_bridge,
            jnp.where(
                ~held_allowed,
                non_bridge_empty,
                jnp.where(can_scan_r, non_bridge_empty, drop_bridge),
            ),
        ),
    )

    # 4. Empty-handed macro-subgoal synthesis:
    plate_sources = (topo.plate_piles | cnt_plate) & reach_feat
    staged_plates = jnp.sum(
        (topo.shared_bridges & (mem_plate > 0) & (mem_cooked == 0)).astype(jnp.int32)
    )

    n_ready_or_soon = jnp.sum(
        (pot_ready | (pot_cooking & (mem_pot_timer <= 11))).astype(jnp.int32)
    )
    n_active_pots = jnp.sum((pot_ready | pot_cooking | pot_full_idle).astype(jnp.int32))
    plates_in_flight = other_has_plate.astype(jnp.int32) + jnp.where(
        any_pot_reach, 0, staged_plates
    )
    need_plate_now = (
        any_pot_reach
        & jnp.any(plate_sources)
        & (
            (n_ready_or_soon > plates_in_flight)
            | (
                (agent_slot == 1)
                & b_vis
                & (n_active_pots > plates_in_flight)
                & ~jnp.any(pot_open & reach_feat)
            )
        )
    )

    ing_quota_met = jnp.all(batch_supplied[:k] >= min_req)
    supplier_need_plate = (
        ~any_pot_reach
        & any_bridge_reach
        & jnp.any(topo.plate_piles & reach_feat)
        & jnp.any(bridge_empty & reach_feat)
        & (batch_supplied[k] < 1)
        & (staged_plates == 0)
        & ~other_has_plate
        & ~other_has_dish
        & (ing_quota_met | (jnp.sum(batch_supplied[:k]) >= 2) | (n_active_pots > 0))
    )

    def _warr_source_for_ing(i: int) -> jax.Array:
        need_for_reach_pot = jnp.any(warranted_pots_by_ing[i] & reach_feat)
        need_for_bridge = (
            ~any_pot_reach
            & any_bridge_reach
            & (batch_supplied[i] < min_req[i])
            & jnp.any(bridge_empty & reach_feat)
        )
        # Supplier room (`~any_pot_reach`) must never re-pick its own staged items back off `shared_bridges`:
        cnt_src_i = (
            jnp.where(any_pot_reach, cnt_ings[i], cnt_ings[i] & ~topo.shared_bridges)
            & reach_feat
        )
        pile_src_i = topo.ing_piles[i] & reach_feat
        src_i = jnp.where(
            any_pot_reach & jnp.any(cnt_src_i), cnt_src_i, cnt_src_i | pile_src_i
        )
        return jnp.where(
            need_for_reach_pot | need_for_bridge, src_i, jnp.zeros_like(src_i)
        )

    warr_ing_sources = jnp.any(
        jnp.stack([_warr_source_for_ing(i) for i in range(k)], axis=0), axis=0
    )
    has_warr_ing_src = jnp.any(warr_ing_sources & reach_feat)

    use_vantage_walk = (
        ~has_dish
        & ~has_plate
        & ~has_ing
        & can_scan_r
        & ~has_warr_ing_src
        & ~(jnp.any(cnt_dish & reach_feat) & jnp.any(goal_reach))
    )

    t_empty = jnp.where(
        jnp.any(cnt_dish & reach_feat) & jnp.any(goal_reach),
        cnt_dish,
        jnp.where(
            sender_room_btn,
            btn_reach,
            jnp.where(
                topo.start_cooking_interaction & jnp.any(pot_full_idle & reach_feat),
                pot_full_idle,
                jnp.where(
                    need_plate_now | supplier_need_plate,
                    jnp.where(
                        any_pot_reach, plate_sources, topo.plate_piles & reach_feat
                    ),
                    jnp.where(
                        has_warr_ing_src,
                        warr_ing_sources,
                        jnp.where(
                            can_press_btn,
                            btn_reach,
                            jnp.where(
                                any_pot_reach
                                & jnp.any(plate_sources)
                                & (n_active_pots > plates_in_flight),
                                plate_sources,
                                warr_ing_sources,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    feat_mask = jnp.where(
        has_dish,
        t_dish,
        jnp.where(has_plate, pot_for_plate, jnp.where(has_ing, t_ing, t_empty)),
    )

    use_r_vantage = use_vantage_walk | (
        has_ing & ~jnp.any(warr_held_pot & reach_feat) & can_scan_r
    )
    bridge_vantage_reach = (
        topo.bridge_vantage & reach_walk & ~topo.bridge_vantage[ay, ax]
    )
    use_bridge_vantage = (
        (topo.view_size > 0)
        & topo.disconnected_rooms
        & ~use_r_vantage
        & ~has_dish
        & ~has_plate
        & ~has_ing
        & ~jnp.any(feat_mask & reach_feat)
        & jnp.any(bridge_vantage_reach)
    )
    out_vantage_mask = jnp.where(use_r_vantage, vantage_reach, bridge_vantage_reach)
    return feat_mask, use_r_vantage | use_bridge_vantage, out_vantage_mask


def act_observation_fiber(
    topo: KitchenTopology,
    carry: FiberCarry,
    obs_i: jax.Array,
    agent_slot: Any = 0,
) -> Tuple[FiberCarry, jax.Array]:
    """Computes decentralized `(next_carry, env_action)` purely from `obs["agent_i"]`."""
    if topo.is_v2:
        (
            carry1,
            my_y,
            my_x,
            my_dir,
            my_inv,
            other_vis,
            other_y,
            other_x,
            other_dir,
            other_inv,
        ) = _parse_and_update_carry_v2(topo, carry, obs_i)
    else:
        (
            carry1,
            my_y,
            my_x,
            my_dir,
            my_inv,
            other_vis,
            other_y,
            other_x,
            other_dir,
            other_inv,
        ) = _parse_and_update_carry_v1(topo, carry, obs_i)

    h, w = topo.height, topo.width
    cur_cnt_items = topo.counters & (
        (carry1.mem_plate > 0) | (jnp.sum(carry1.mem_ings, axis=-1) > 0)
    )

    # 1. Online Partner Policy-Fiber Contraction (`oce-update-fiber`):
    new_partner_fib, new_streak = update_partner_fiber(
        topo, carry1, other_vis, other_y, other_x, other_dir, other_inv, cur_cnt_items
    )

    rep_rec_idx = jnp.argmax(carry1.recipe_fiber.astype(jnp.int32))
    rep_rec_counts = topo.possible_recipes_counts[rep_rec_idx]
    my_has_plate = (my_inv[0] > 0) & (my_inv[1] == 0)

    # 2. Construct Compatible Partner Next-Position Fibers `(p_core_fiber, p_full_fiber)`:
    p_core_fiber, p_full_fiber = compute_partner_next_fiber(
        topo,
        carry1.mem_plate,
        carry1.mem_cooked,
        carry1.mem_ings,
        carry1.mem_pot_timer,
        rep_rec_counts,
        other_vis,
        other_y,
        other_x,
        other_dir,
        other_inv,
        my_has_plate,
        new_partner_fib,
    )

    eff_btn_timer = jnp.maximum(carry1.mem_button_timer, carry1.btn_cooldown)

    # 3. Synthesize Quotient Macro-Subgoal:
    feat_mask, use_vantage_walk, vantage_mask = _select_macro_task_for_agent(
        topo,
        agent_slot,
        carry1.mem_plate,
        carry1.mem_cooked,
        carry1.mem_ings,
        carry1.mem_pot_timer,
        eff_btn_timer,
        carry1.recipe_fiber,
        carry1.batch_supplied,
        my_y,
        my_x,
        my_dir,
        my_inv,
        other_y,
        other_x,
        other_vis,
        other_inv,
    )

    my_idx = my_y * w + my_x

    # 4. Spatial Coupling-Zone Partition & Universal `SafeAt` Navigation:
    c_static_me, fdir_static_me, _ = _best_static_target(
        topo, topo.comp_id[my_y, my_x], my_idx, my_dir, feat_mask
    )

    if topo.disconnected_rooms:

        def _plan_vantage_disc() -> Tuple[jax.Array, jax.Array]:
            _vc, vdir = _best_vantage_walk(topo, my_idx, my_dir, vantage_mask)
            return vdir, jnp.array(0, dtype=jnp.int32)

        def _plan_feature_disc() -> Tuple[jax.Array, jax.Array]:
            cmd_d = jnp.where(
                fdir_static_me == 5,
                5,
                jnp.where(c_static_me < INF_COST, fdir_static_me, 4),
            )
            return cmd_d, jnp.array(0, dtype=jnp.int32)

        cmd_dir, next_standoff = jax.lax.cond(
            use_vantage_walk,
            _plan_vantage_disc,
            _plan_feature_disc,
        )
    else:
        manhattan_other = jnp.where(
            other_vis, jnp.abs(my_y - other_y) + jnp.abs(my_x - other_x), 99
        )
        in_coupled_zone = other_vis & (manhattan_other <= 2)
        near_other_zone = other_vis & (manhattan_other <= 4)
        ego_has_active_task = use_vantage_walk | (c_static_me < INF_COST)

        def _o1_detour_around_cell(
            oy: jax.Array,
            ox: jax.Array,
            block_y: jax.Array,
            block_x: jax.Array,
            f_mask: jax.Array,
            cs_base: jax.Array,
        ) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            def _try_d(d: jax.Array) -> jax.Array:
                ny_d, nx_d, _ = _step_cell(topo.walkable, h, w, oy, ox, d)
                valid_d = ~((ny_d == block_y) & (nx_d == block_x)) & ~(
                    (ny_d == oy) & (nx_d == ox)
                )
                rem_d, _, _ = _best_static_target(
                    topo, topo.comp_id[ny_d, nx_d], ny_d * w + nx_d, d, f_mask
                )
                return jnp.where(valid_d & (rem_d < INF_COST), 1 + rem_d, INF_COST)

            d_costs = jax.vmap(_try_d)(jnp.arange(4, dtype=jnp.int32))
            best_d = jnp.argmin(d_costs)
            best_c = d_costs[best_d]
            ny_b, nx_b, _ = _step_cell(topo.walkable, h, w, oy, ox, best_d)
            can_det = (cs_base < INF_COST) & (best_c <= cs_base + 1)
            return can_det, best_d, ny_b, nx_b

        def _refine_coop_fibers() -> Tuple[jax.Array, jax.Array, jax.Array]:
            empty_hw = jnp.zeros((h, w), dtype=jnp.bool_)
            only_other_pos = empty_hw.at[other_y, other_x].set(True)
            give_me_row = (agent_slot == 0) & ego_has_active_task

            def _compute_follower_yield() -> Tuple[jax.Array, jax.Array, jax.Array]:
                def _pred_other(
                    rec_f: jax.Array,
                ) -> Tuple[jax.Array, jax.Array, jax.Array]:
                    o_feat, o_use_v, o_vmask = _select_macro_task_for_agent(
                        topo,
                        1 - jnp.asarray(agent_slot, dtype=jnp.int32),
                        carry1.mem_plate,
                        carry1.mem_cooked,
                        carry1.mem_ings,
                        carry1.mem_pot_timer,
                        eff_btn_timer,
                        rec_f,
                        jnp.zeros_like(carry1.batch_supplied),
                        other_y,
                        other_x,
                        other_dir,
                        other_inv,
                        my_y,
                        my_x,
                        jnp.array(True),
                        my_inv,
                    )
                    o_idx = other_y * w + other_x
                    vc_o, vdir_o = _best_vantage_walk(topo, o_idx, other_dir, o_vmask)
                    cs_o, fdir_st_o, _ = _best_static_target(
                        topo, topo.comp_id[other_y, other_x], o_idx, other_dir, o_feat
                    )
                    o_act = jnp.where(o_use_v, vc_o < INF_COST, cs_o < INF_COST)
                    d_c = jnp.where(o_use_v, vdir_o, fdir_st_o)
                    ny_c, nx_c, _ = _step_cell(
                        topo.walkable, h, w, other_y, other_x, d_c
                    )
                    can_det_o, _, ny_det_o, nx_det_o = _o1_detour_around_cell(
                        other_y, other_x, my_y, my_x, o_feat, cs_o
                    )
                    hits_me = o_act & ~o_use_v & (ny_c == my_y) & (nx_c == my_x)
                    ny_out = jnp.where(hits_me & can_det_o, ny_det_o, ny_c)
                    nx_out = jnp.where(hits_me & can_det_o, nx_det_o, nx_c)
                    return ny_out, nx_out, o_act

                ny_o, nx_o, other_active = _pred_other(carry1.recipe_fiber)
                yy, xx = jnp.meshgrid(
                    jnp.arange(h, dtype=jnp.int32),
                    jnp.arange(w, dtype=jnp.int32),
                    indexing="ij",
                )
                other_ball1 = (jnp.abs(yy - other_y) + jnp.abs(xx - other_x) <= 1) & ~(
                    (yy == my_y) & (xx == my_x)
                )
                wants_my_cell = other_active & (ny_o == my_y) & (nx_o == my_x)
                base_yield = jnp.where(
                    ~other_active,
                    only_other_pos,
                    jnp.where(
                        wants_my_cell,
                        other_ball1,
                        only_other_pos.at[ny_o, nx_o].set(True),
                    ),
                )
                if topo.view_size > 0:
                    unif_rec = jnp.ones((topo.num_recipes,), dtype=jnp.bool_)
                    ny_u, nx_u, act_u = _pred_other(unif_rec)
                    wants_u = act_u & (ny_u == my_y) & (nx_u == my_x)
                    unif_yield = jnp.where(
                        ~act_u,
                        only_other_pos,
                        jnp.where(
                            wants_u,
                            other_ball1,
                            only_other_pos.at[ny_u, nx_u].set(True),
                        ),
                    )
                    coop_yield_mask = jnp.where(
                        carry1.other_knows_recipe, base_yield, base_yield | unif_yield
                    )
                    vacate_idle = wants_my_cell | (~carry1.other_knows_recipe & wants_u)
                else:
                    coop_yield_mask = base_yield
                    vacate_idle = wants_my_cell
                return coop_yield_mask, coop_yield_mask, vacate_idle

            return jax.lax.cond(
                give_me_row,
                lambda: (only_other_pos, only_other_pos, jnp.array(False)),
                _compute_follower_yield,
            )

        coop_active = other_vis & (new_partner_fib == 1)
        p_core_eff, p_full_eff, must_vacate_idle = jax.lax.cond(
            coop_active,
            _refine_coop_fibers,
            lambda: (p_core_fiber, p_full_fiber, p_full_fiber[my_y, my_x]),
        )

        def _plan_vantage() -> Tuple[jax.Array, jax.Array]:
            _vc, vdir = _best_vantage_walk(topo, my_idx, my_dir, vantage_mask)
            ny, nx, _ = _step_cell(topo.walkable, h, w, my_y, my_x, vdir)
            is_safe = safe_over_fiber(
                my_y, my_x, other_vis, other_y, other_x, ny, nx, p_full_eff
            )
            no_hit = ~(other_vis & (ny == other_y) & (nx == other_x))
            return jnp.where(is_safe & no_hit, vdir, 4), carry1.standoff_count

        def _plan_feature() -> Tuple[jax.Array, jax.Array]:
            c_static, fdir_static = c_static_me, fdir_static_me

            fy = jnp.clip(my_y + DIR_DY[my_dir], 0, h - 1)
            fx = jnp.clip(my_x + DIR_DX[my_dir], 0, w - 1)
            ofy = jnp.clip(other_y + DIR_DY[other_dir], 0, h - 1)
            ofx = jnp.clip(other_x + DIR_DX[other_dir], 0, w - 1)
            same_cnt_race = (
                (agent_slot == 1)
                & other_vis
                & topo.counters[fy, fx]
                & (fy == ofy)
                & (fx == ofx)
            )

            def _coupled_nav() -> Tuple[jax.Array, jax.Array]:
                walk_minus_other = topo.walkable.at[other_y, other_x].set(False)
                c_free, fdir_free, dist_free = _dynamic_wavefront_cost(
                    walk_minus_other, feat_mask, my_y, my_x, my_dir
                )

                def _eval_candidate(cand_d: jax.Array, use_full: bool) -> jax.Array:
                    fib_mask = p_full_eff if use_full else p_core_eff
                    ny, nx, _ = _step_cell(topo.walkable, h, w, my_y, my_x, cand_d)
                    ndir = jnp.where(cand_d < 4, cand_d, my_dir)
                    safe = safe_over_fiber(
                        my_y, my_x, other_vis, other_y, other_x, ny, nx, fib_mask
                    )
                    no_stat_hit = ~((ny == other_y) & (nx == other_x))
                    rem_c = dist_free[ny, nx, ndir]
                    rem_all, _, _ = _best_static_target(
                        topo, topo.comp_id[ny, nx], ny * w + nx, ndir, feat_mask
                    )
                    rem = jnp.where(rem_c < INF_COST, rem_c, rem_all + 6)
                    useless_bump = (
                        (cand_d < 4) & (ny == my_y) & (nx == my_x) & (rem_c > 1)
                    )
                    bump_pen = jnp.where(useless_bump, 25, 0)
                    vacate_pen = jnp.where(
                        must_vacate_idle & (ny == my_y) & (nx == my_x) & (rem_c > 1),
                        35,
                        0,
                    )
                    chiral_bias = jnp.where((agent_slot == 1) & (cand_d == 4), 2, 0)
                    crowd_pen = jnp.where(p_full_eff[ny, nx], 15, 0)
                    score = (
                        10 + 10 * rem + crowd_pen + chiral_bias + bump_pen + vacate_pen
                    )
                    return jnp.where(
                        safe & no_stat_hit & (rem < INF_COST), score, INF_COST * 10
                    )

                scores_full = jax.vmap(lambda d: _eval_candidate(d, True))(
                    jnp.arange(5, dtype=jnp.int32)
                )
                best_full_d = jnp.argmin(scores_full)
                has_full = scores_full[best_full_d] < INF_COST * 5

                scores_core = jax.vmap(lambda d: _eval_candidate(d, False))(
                    jnp.arange(5, dtype=jnp.int32)
                )
                best_core_d = jnp.argmin(scores_core)
                has_core = scores_core[best_core_d] < INF_COST * 5

                def _deference_step(prefer_move: jax.Array) -> jax.Array:
                    def _safe_sidestep(d: jax.Array) -> jax.Array:
                        ny, nx, _ = _step_cell(topo.walkable, h, w, my_y, my_x, d)
                        moved = (ny != my_y) | (nx != my_x)
                        useless_wall = (d < 4) & ~moved
                        s_full = safe_over_fiber(
                            my_y, my_x, other_vis, other_y, other_x, ny, nx, p_full_eff
                        )
                        s_core = safe_over_fiber(
                            my_y, my_x, other_vis, other_y, other_x, ny, nx, p_core_eff
                        )
                        no_hit = ~((ny == other_y) & (nx == other_x))
                        dist_away = jnp.abs(ny - other_y) + jnp.abs(nx - other_x)
                        stay_pen = jnp.where(prefer_move & ~moved, 12, 0)
                        wall_pen = jnp.where(useless_wall, 50, 0)
                        return jnp.where(
                            s_full & no_hit,
                            10 - dist_away + stay_pen + wall_pen,
                            jnp.where(
                                s_core & no_hit,
                                35 - dist_away + stay_pen + wall_pen,
                                999,
                            ),
                        )

                    d_scores = jax.vmap(_safe_sidestep)(jnp.arange(5, dtype=jnp.int32))
                    best_def = jnp.argmin(d_scores)
                    return jnp.where(d_scores[best_def] < 500, best_def, 4)

                ny_st, nx_st, _ = _step_cell(
                    topo.walkable, h, w, my_y, my_x, fdir_static
                )
                slot0_active = coop_active & (agent_slot == 0) & (c_static < INF_COST)
                slot0_hits_other = (ny_st == other_y) & (nx_st == other_x)
                up_sq = (
                    (my_y > 0)
                    & topo.walkable[jnp.maximum(my_y - 1, 0), my_x]
                    & topo.walkable[jnp.maximum(other_y - 1, 0), other_x]
                )
                dn_sq = (
                    (my_y + 1 < h)
                    & topo.walkable[jnp.minimum(my_y + 1, h - 1), my_x]
                    & topo.walkable[jnp.minimum(other_y + 1, h - 1), other_x]
                )
                lt_sq = (
                    (my_x > 0)
                    & topo.walkable[my_y, jnp.maximum(my_x - 1, 0)]
                    & topo.walkable[other_y, jnp.maximum(other_x - 1, 0)]
                )
                rt_sq = (
                    (my_x + 1 < w)
                    & topo.walkable[my_y, jnp.minimum(my_x + 1, w - 1)]
                    & topo.walkable[other_y, jnp.minimum(other_x + 1, w - 1)]
                )
                has_2plaquette = ((my_y == other_y) & (up_sq | dn_sq)) | (
                    (my_x == other_x) & (lt_sq | rt_sq)
                )
                can_det_me, det_dir_me, _, _ = _o1_detour_around_cell(
                    my_y, my_x, other_y, other_x, feat_mask, c_static
                )
                blocked_cmd = jnp.where(
                    has_2plaquette,
                    jnp.where(c_free < INF_COST, fdir_free, 4),
                    jnp.where(can_det_me, det_dir_me, 4),
                )
                slot0_cmd = jnp.where(~slot0_hits_other, fdir_static, blocked_cmd)
                nav_dir = jnp.where(
                    slot0_active,
                    slot0_cmd,
                    jnp.where(
                        ~in_coupled_zone & (c_free == c_static) & (c_free < INF_COST),
                        fdir_free,
                        jnp.where(
                            has_full,
                            best_full_d,
                            jnp.where(
                                has_core, best_core_d, _deference_step(jnp.array(True))
                            ),
                        ),
                    ),
                )
                ny_nav, nx_nav, _ = _step_cell(topo.walkable, h, w, my_y, my_x, nav_dir)
                ndir_nav = jnp.where(nav_dir < 4, nav_dir, my_dir)
                aligned_turn = (
                    (ny_nav == my_y)
                    & (nx_nav == my_x)
                    & (ndir_nav != my_dir)
                    & (dist_free[my_y, my_x, ndir_nav] == 1)
                )
                stuck_now = (
                    in_coupled_zone
                    & (c_static < INF_COST)
                    & (ny_nav == my_y)
                    & (nx_nav == my_x)
                    & ~aligned_turn
                )
                st_next = jnp.where(stuck_now, carry1.standoff_count + 1, 0)
                force_yield = (st_next >= 2) & (
                    (new_partner_fib != 1) | (agent_slot == 1)
                )
                nav_dir = jnp.where(
                    force_yield, _deference_step(jnp.array(True)), nav_dir
                )
                idle_cmd = jnp.where(
                    p_full_eff[my_y, my_x] | must_vacate_idle,
                    _deference_step(jnp.array(True)),
                    4,
                )
                cmd_c = jnp.where(c_static < INF_COST, nav_dir, idle_cmd)
                return cmd_c, st_next

            nav_cmd, st_out = jax.lax.cond(
                near_other_zone,
                _coupled_nav,
                lambda: (
                    jnp.where(c_static < INF_COST, fdir_static, 4),
                    jnp.array(0, dtype=jnp.int32),
                ),
            )

            cmd = jnp.where(
                fdir_static == 5,
                jnp.where(same_cnt_race, 4, 5),
                nav_cmd,
            )
            return cmd, st_out

        cmd_dir, next_standoff = jax.lax.cond(
            use_vantage_walk,
            _plan_vantage,
            _plan_feature,
        )

    other_empty_now = (
        (other_inv[0] == 0) & (other_inv[1] == 0) & (jnp.sum(other_inv[2:]) == 0)
    )
    next_carry = carry1.replace(
        last_cmd_dir=cmd_dir,
        partner_fiber=new_partner_fib,
        prev_other_vis=other_vis,
        prev_other_y=other_y,
        prev_other_x=other_x,
        prev_other_dir=other_dir,
        prev_other_empty=other_empty_now,
        prev_cnt_items=cur_cnt_items,
        ignore_cnt_streak=new_streak,
        standoff_count=next_standoff,
    )
    env_act = topo.dir_to_act[cmd_dir]
    return next_carry, env_act


def act_subgoal_partner(
    topo: KitchenTopology,
    carry: FiberCarry,
    obs_i: jax.Array,
    rng: jax.Array,
    uses_counters: Any = True,
    noise_prob: Any = 0.0,
) -> Tuple[FiberCarry, jax.Array]:
    """Pure-JAX heuristic / noisy-human-proxy partner for ZSC cross-play evaluation."""
    if topo.is_v2:
        (
            carry1,
            my_y,
            my_x,
            my_dir,
            my_inv,
            other_vis,
            _oy,
            _ox,
            _odir,
            other_inv,
        ) = _parse_and_update_carry_v2(topo, carry, obs_i)
    else:
        (
            carry1,
            my_y,
            my_x,
            my_dir,
            my_inv,
            other_vis,
            _oy,
            _ox,
            _odir,
            other_inv,
        ) = _parse_and_update_carry_v1(topo, carry, obs_i)

    rep_idx = jnp.argmax(carry1.recipe_fiber.astype(jnp.int32))
    rep_counts = topo.possible_recipes_counts[rep_idx]
    other_has_plate = other_vis & (other_inv[0] > 0) & (other_inv[1] == 0)

    greedy_dir = _subgoal_responder_dir(
        topo,
        carry1.mem_plate,
        carry1.mem_cooked,
        carry1.mem_ings,
        carry1.mem_pot_timer,
        rep_counts,
        my_y,
        my_x,
        my_dir,
        my_inv,
        other_has_plate,
        jnp.asarray(uses_counters, dtype=jnp.bool_),
    )

    noise_f = jnp.asarray(noise_prob, dtype=jnp.float32)
    k1, k2 = jax.random.split(rng)
    do_jitter = jax.random.uniform(k1) < noise_f
    rand_dir = jax.random.randint(k2, (), 0, 5)
    cmd_dir = jnp.where(do_jitter, rand_dir, greedy_dir)

    next_carry = carry1.replace(last_cmd_dir=cmd_dir)
    return next_carry, topo.dir_to_act[cmd_dir]


_MODE_TO_ID: Dict[str, int] = {
    "hx_sp": 0,
    "zsc_counter": 1,
    "zsc_nocounter": 2,
    "zsc_noisy": 3,
    "partner_sp_nocounter": 4,
}
_COMPILED_KERNELS: Dict[int, Tuple[Any, Any, Any, Any]] = {}


def _get_compiled_kernels(env: Any, topo: KitchenTopology) -> Tuple[Any, Any, Any, Any]:
    """Compiles modular `jax.jit(jax.vmap(...))` policy and environment kernels once per `env`."""
    cache_key = id(env)
    if cache_key in _COMPILED_KERNELS:
        return _COMPILED_KERNELS[cache_key]

    def _init_batch(seed_key: jax.Array, p_fib_init: jax.Array):
        k_reset, k_loop = jax.random.split(seed_key)
        obs0, state0 = env.reset(k_reset)
        c0 = init_fiber_carry(topo, partner_fiber_init=0).replace(
            partner_fiber=p_fib_init
        )
        c1 = init_fiber_carry(topo, partner_fiber_init=0).replace(
            partner_fiber=p_fib_init
        )
        return obs0, state0, c0, c1, k_loop

    def _hx_act(carry: FiberCarry, obs_i: jax.Array, slot: jax.Array):
        return act_observation_fiber(topo, carry, obs_i, agent_slot=slot)

    def _part_act(
        carry: FiberCarry,
        obs_i: jax.Array,
        rng: jax.Array,
        uses_cnt: jax.Array,
        noise_p: jax.Array,
    ):
        return act_subgoal_partner(
            topo, carry, obs_i, rng, uses_counters=uses_cnt, noise_prob=noise_p
        )

    def _env_step_and_col(state: Any, a0: jax.Array, a1: jax.Array, rng: jax.Array):
        rng_next, k_env = jax.random.split(rng)
        if topo.is_v2:
            oy0, ox0 = state.agents.pos.y[0], state.agents.pos.x[0]
            oy1, ox1 = state.agents.pos.y[1], state.agents.pos.x[1]
            d0 = V2_ACT_TO_DIR[a0]
            d1 = V2_ACT_TO_DIR[a1]
            ny0, nx0, _ = jax.lax.cond(
                d0 >= 0,
                lambda: _step_cell(
                    topo.walkable, topo.height, topo.width, oy0, ox0, d0
                ),
                lambda: (oy0, ox0, d0),
            )
            ny1, nx1, _ = jax.lax.cond(
                d1 >= 0,
                lambda: _step_cell(
                    topo.walkable, topo.height, topo.width, oy1, ox1, d1
                ),
                lambda: (oy1, ox1, d1),
            )
        else:
            ox0, oy0 = (
                state.agent_pos[0, 0].astype(jnp.int32),
                state.agent_pos[0, 1].astype(jnp.int32),
            )
            ox1, oy1 = (
                state.agent_pos[1, 0].astype(jnp.int32),
                state.agent_pos[1, 1].astype(jnp.int32),
            )
            ny0, nx0, _ = _step_cell(
                topo.walkable, topo.height, topo.width, oy0, ox0, a0.astype(jnp.int32)
            )
            ny1, nx1, _ = _step_cell(
                topo.walkable, topo.height, topo.width, oy1, ox1, a1.astype(jnp.int32)
            )

        vert_col = (ny0 == ny1) & (nx0 == nx1)
        swap_col = (ny0 == oy1) & (nx0 == ox1) & (ny1 == oy0) & (nx1 == ox0)
        step_col = (vert_col | swap_col).astype(jnp.int32)
        next_obs, next_state, rewards, _dones, _infos = env.step_env(
            k_env, state, {"agent_0": a0, "agent_1": a1}
        )
        return (
            next_obs,
            next_state,
            rewards["agent_0"].astype(jnp.float32),
            step_col,
            rng_next,
        )

    kernels = (
        jax.jit(jax.vmap(_init_batch, in_axes=(0, None))),
        jax.jit(jax.vmap(_hx_act, in_axes=(0, 0, None))),
        jax.jit(jax.vmap(_part_act, in_axes=(0, 0, 0, None, None))),
        jax.jit(jax.vmap(_env_step_and_col, in_axes=(0, 0, 0, 0))),
    )
    _COMPILED_KERNELS[cache_key] = kernels
    return kernels


@jax.jit
def _split_step_keys(rng_batch: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    splits = jax.vmap(lambda r: jax.random.split(r, 3))(rng_batch)
    return splits[:, 0], splits[:, 1], splits[:, 2]


def evaluate_pair(
    env: Any,
    topo: KitchenTopology,
    mode: str = "zsc_nocounter",
    num_seeds: int = 8,
    max_steps: int = 400,
    hx_seat: int = 0,
    seed_offset: int = 0,
) -> Dict[str, float]:
    """Vectorized `jax.jit` + `jax.vmap` rollout measuring return and exact collision count."""
    init_v, hx_v, part_v, step_v = _get_compiled_kernels(env, topo)
    mode_id = _MODE_TO_ID[mode]
    keys = jax.vmap(lambda s: jax.random.PRNGKey(s))(
        jnp.arange(seed_offset, seed_offset + num_seeds, dtype=jnp.int32)
    )
    p_fib_init = jnp.array(1 if mode_id == 0 else 15, dtype=jnp.int32)
    obs, state, ca0, ca1, rng = init_v(keys, p_fib_init)

    slot0_is_hx = (mode_id == 0) or ((mode_id != 4) and (hx_seat == 0))
    slot1_is_hx = (mode_id == 0) or ((mode_id != 4) and (hx_seat == 1))
    slot0_arg = jnp.array(0, dtype=jnp.int32)
    slot1_arg = jnp.array(1 if mode_id == 0 else 0, dtype=jnp.int32)
    uses_cnt = jnp.array(mode_id == 1, dtype=jnp.bool_)
    noise_p = jnp.array(0.15 if mode_id == 3 else 0.0, dtype=jnp.float32)

    tot_rew = jnp.zeros((num_seeds,), dtype=jnp.float32)
    tot_col = jnp.zeros((num_seeds,), dtype=jnp.int32)

    for _ in range(max_steps):
        rng, k_p0, k_p1 = _split_step_keys(rng)
        if slot0_is_hx:
            ca0, a0 = hx_v(ca0, obs["agent_0"], slot0_arg)
        else:
            ca0, a0 = part_v(ca0, obs["agent_0"], k_p0, uses_cnt, noise_p)
        if slot1_is_hx:
            ca1, a1 = hx_v(ca1, obs["agent_1"], slot1_arg)
        else:
            ca1, a1 = part_v(ca1, obs["agent_1"], k_p1, uses_cnt, noise_p)
        obs, state, step_rew, step_col, rng = step_v(state, a0, a1, rng)
        tot_rew = tot_rew + step_rew
        tot_col = tot_col + step_col

    rec_sizes = jnp.sum(ca0.recipe_fiber.astype(jnp.int32), axis=-1) + jnp.sum(
        ca1.recipe_fiber.astype(jnp.int32), axis=-1
    )
    rets_np = np.asarray(tot_rew, dtype=np.float64)
    cols_np = np.asarray(tot_col, dtype=np.int64)
    return {
        "mean_return": float(np.mean(rets_np)),
        "std_err": float(np.std(rets_np) / max(1.0, np.sqrt(len(rets_np)))),
        "mean_collisions": float(np.mean(cols_np)),
        "total_collisions": int(np.sum(cols_np)),
        "mean_final_recipe_fiber_sum": float(np.mean(np.asarray(rec_sizes))),
    }


def run_benchmark_suite(
    env_version: str = "both",
    num_seeds: int = 8,
    max_steps: int = 400,
    view_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates Observation-Fiber ZSC across Overcooked v1 and OvercookedV2 suites."""
    import sys

    report: Dict[str, Any] = {}

    if env_version in ("v1", "both"):
        v1_names = [
            "cramped_room",
            "asymm_advantages",
            "coord_ring",
            "forced_coord",
            "counter_circuit",
        ]
        v1_res: Dict[str, Any] = {}
        for name in v1_names:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                env = Overcooked(
                    layout=FrozenDict(v1_layouts[name]), max_steps=max_steps
                )
            topo = build_v1_topology(env)
            sp = evaluate_pair(
                env, topo, mode="hx_sp", num_seeds=num_seeds, max_steps=max_steps
            )
            zsc_s0 = evaluate_pair(
                env,
                topo,
                mode="zsc_nocounter",
                num_seeds=num_seeds,
                max_steps=max_steps,
                hx_seat=0,
            )
            zsc_s1 = evaluate_pair(
                env,
                topo,
                mode="zsc_nocounter",
                num_seeds=num_seeds,
                max_steps=max_steps,
                hx_seat=1,
                seed_offset=100,
            )
            noisy_s0 = evaluate_pair(
                env,
                topo,
                mode="zsc_noisy",
                num_seeds=num_seeds,
                max_steps=max_steps,
                hx_seat=0,
            )
            noisy_s1 = evaluate_pair(
                env,
                topo,
                mode="zsc_noisy",
                num_seeds=num_seeds,
                max_steps=max_steps,
                hx_seat=1,
                seed_offset=200,
            )
            base_sp = evaluate_pair(
                env,
                topo,
                mode="partner_sp_nocounter",
                num_seeds=num_seeds,
                max_steps=max_steps,
            )
            v1_res[name] = {
                "hx_self_play": sp["mean_return"],
                "hx_self_play_collisions": sp["total_collisions"],
                "zsc_nocounter_mean": 0.5
                * (zsc_s0["mean_return"] + zsc_s1["mean_return"]),
                "zsc_noisy_human_proxy_mean": 0.5
                * (noisy_s0["mean_return"] + noisy_s1["mean_return"]),
                "nocounter_baseline_sp": base_sp["mean_return"],
            }
            print(f"[v1] {name}: {v1_res[name]}", file=sys.stderr, flush=True)
        report["overcooked_v1"] = v1_res

    if env_version in ("v2", "both"):
        v2_specs: List[Tuple[str, str, Optional[int]]] = [
            ("cramped_room_v2_full", "cramped_room_v2", view_size),
            (
                "cramped_room_v2_view2",
                "cramped_room_v2",
                2 if view_size is None else view_size,
            ),
            (
                "asymm_advantages_recipes_left",
                "asymm_advantages_recipes_left",
                2 if view_size is None else view_size,
            ),
            ("two_rooms_view2", "two_rooms", 2 if view_size is None else view_size),
            (
                "grounded_coord_simple_view2",
                "grounded_coord_simple",
                2 if view_size is None else view_size,
            ),
            ("test_time_simple_full", "test_time_simple", view_size),
        ]
        v2_res: Dict[str, Any] = {}
        for tag, layout_key, vs in v2_specs:
            env2 = OvercookedV2(
                layout=v2_layouts[layout_key],
                agent_view_size=vs,
                max_steps=max_steps,
                negative_rewards=True,
                sample_recipe_on_delivery=True,
                indicate_successful_delivery=True,
            )
            topo2 = build_v2_topology(env2)
            sp2 = evaluate_pair(
                env2, topo2, mode="hx_sp", num_seeds=num_seeds, max_steps=max_steps
            )
            zsc0 = evaluate_pair(
                env2,
                topo2,
                mode="zsc_counter",
                num_seeds=num_seeds,
                max_steps=max_steps,
                hx_seat=0,
            )
            zsc1 = evaluate_pair(
                env2,
                topo2,
                mode="zsc_counter",
                num_seeds=num_seeds,
                max_steps=max_steps,
                hx_seat=1,
                seed_offset=100,
            )
            v2_res[tag] = {
                "layout": layout_key,
                "agent_view_size": vs,
                "hx_self_play": sp2["mean_return"],
                "hx_self_play_collisions": sp2["total_collisions"],
                "zsc_counter_partner_mean": 0.5
                * (zsc0["mean_return"] + zsc1["mean_return"]),
            }
            print(f"[v2] {tag}: {v2_res[tag]}", file=sys.stderr, flush=True)
        report["overcooked_v2"] = v2_res

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-Shot Coordination via State-Space Fibration & Observation-Fiber Safety (Overcooked & OvercookedV2)"
    )
    parser.add_argument("--env", choices=["v1", "v2", "both"], default="both")
    parser.add_argument("--num-seeds", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--view-size", type=int, default=None)
    args = parser.parse_args()

    results = run_benchmark_suite(
        env_version=args.env,
        num_seeds=args.num_seeds,
        max_steps=args.max_steps,
        view_size=args.view_size,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
