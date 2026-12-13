# Observation-Fiber & State-Space Fibration Baselines (`Overcooked` & `OvercookedV2`)

Pure JAX (`jax.jit`, `jax.vmap`) zero-prior coordination baseline and held-out partner evaluation suite for both [`overcooked`](../../jaxmarl/environments/overcooked) and [`overcooked_v2`](../../jaxmarl/environments/overcooked_v2) ([Gessler et al., 2025](https://arxiv.org/abs/2503.17821)), accompanying the De Morgan cubical type theory formalization and standalone ISO C11 lowering in [`avikj/overcooked-hyperactivity`](https://github.com/avikj/overcooked-hyperactivity) ([interactive monograph and playable arena](https://avikj.github.io/overcooked-hyperactivity/)).

## Mathematical Overview

1. **State-Space Fibration (`fiberEquiv`, `in-fiber`):** Factors the joint kitchen state $S \simeq M \times \mathrm{Sp}$ into discrete macro-quotients $M$ (agent inventories, commutative pot ingredient multisets, staged bridge/counter items) and spatial navigation fibers $\mathrm{Sp}$. Precomputed oriented interaction geodesics (`KitchenTopology`) turn decoupled navigation into $O(1)$ array lookups while coupled encounters (`manhattan_other <= 4`) run local obstacle-aware wavefront routing and distinguish 2D walkable 2-plaquettes from 1D ring corridors (`has_2plaquette`).
2. **Epistemic Recipe Observation Fiber (`recipe_fiber`):** In `OvercookedV2` under partial observability (`agent_view_size`), dynamic multi-ingredient `possible_recipes`, and recipe resampling on delivery (`sample_recipe_on_delivery=True`), each agent maintains the exact preimage fiber $\mathrm{Fib}_{o_{\mathrm{rec}}}(y_{1:t}) \subseteq \{0, \dots, R-1\}$ strictly from decentralized `obs["agent_i"]`. Adding an ingredient $k$ to an open pot is warranted only when every unfalsified recipe in `recipe_fiber` demands more of $k$ than the pot currently holds (`mem_ings < min_req`), preventing `negative_rewards` pot contamination while triggering epistemic scans of `RECIPE_INDICATOR` (`R`) or single-press `BUTTON_RECIPE_INDICATOR` (`L`) transmissions whenever `recipe_fiber` is non-singleton.
3. **Partner Convention & Next-Position Fiber (`partner_fiber`, `SafeAt`):** Contracts unfalsified partner conventions online (cooperative fibration partner, counter-using subgoal responder, counter-ignoring subgoal responder, and noisy human-proxy motion) and enforces universal vertex and edge-swap collision freedom (`safe_over_fiber`) across the partner's compatible next-position fiber. Orthogonal spatial deference in narrow corridors emerges automatically whenever ego's current cell lies inside the partner's next-position fiber.

## Supported Environments & Features

- `overcooked` (v1): all five canonical layouts (`cramped_room`, `asymm_advantages`, `coord_ring`, `forced_coord`, `counter_circuit`).
- `overcooked_v2`: full and cropped `(2V+1) x (2V+1)` partial observability (`agent_view_size`, decentralized static-channel localization without hidden-state access), multi-ingredient `possible_recipes`, `negative_rewards=True`, `sample_recipe_on_delivery=True`, `indicate_successful_delivery=True`, counter-bridge handoffs (`two_rooms`), and grounded epistemic indicator button transmission (`grounded_coord_simple`).

## Usage

From the `JaxMARL` repository root:

```bash
# Run the full Overcooked v1 + OvercookedV2 zero-shot coordination suite
python baselines/observation-fiber/overcooked_fiber_zsc.py --env both --num-seeds 4 --max-steps 400

# Run unit and zero-collision integration tests
pytest tests/baselines/test_overcooked_fiber_zsc.py -v
```

## Reference Results (`max_steps=400`, 4 seeds, both seats)

### `Overcooked` (v1)

| Layout | `HX` Self-Play | `HX` Collisions | `HX` ZSC vs `NoCounter` | `HX` ZSC vs Noisy Human Proxy | `NoCounter` Baseline SP |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cramped_room` | 220.0 | 0 | 220.0 | 225.0 | 0.0 |
| `asymm_advantages` | 360.0 | 0 | 330.0 | 310.0 | 280.0 |
| `coord_ring` | 280.0 | 0 | 270.0 | 212.5 | 0.0 |
| `forced_coord` | 200.0 | 0 | 0.0 | 0.0 | 0.0 |
| `counter_circuit` | 180.0 | 0 | 180.0 | 165.0 | 0.0 |
| **5-Layout Mean (4-Room ZSC Mean)** | **248.0** | **0** | **200.0 (250.0)** | **182.5 (228.1)** | **56.0 (70.0)** |

*(On `forced_coord`, the `NoCounter` control partner ignores counter handoffs by definition, making cross-divider delivery impossible without counter staging.)*

### `OvercookedV2` (`negative_rewards=True`, `sample_recipe_on_delivery=True`, `indicate_successful_delivery=True`)

| Configuration | `agent_view_size` | `HX` Self-Play | `HX` Collisions | `HX` ZSC vs Counter Partner |
| :--- | :---: | ---: | ---: | ---: |
| `cramped_room_v2` (full grid) | `None` | 195.0 | 0 | 187.5 |
| `cramped_room_v2` (`5x5` partial view) | `2` | 200.0 | 0 | 155.0 |
| `asymm_advantages_recipes_left` (`5x5` partial view) | `2` | 65.0 | 0 | 47.5 |
| `two_rooms` (`5x5` partial view, counter-bridge handoff) | `2` | 120.0 | 0 | 0.0 |
| `grounded_coord_simple` (`5x5` partial view, `L` button signaling) | `2` | 130.0 | 0 | -87.5 |
| `test_time_simple` (full grid) | `None` | 200.0 | 0 | 200.0 |

*(On `grounded_coord_simple` under `negative_rewards=True`, the non-signaling heuristic partner guesses recipes without awaiting `BUTTON_RECIPE_INDICATOR` `L` activation and incurs `-87.5`, whereas decentralized observation-fiber warrant gating achieves `+130.0` with zero wrong-recipe deliveries.)*

## Citation

```bibtex
@article{gessler2025overcookedv2,
  title={OvercookedV2: Rethinking Overcooked for Zero-Shot Coordination},
  author={Gessler, Tobias and Rutherford, Alexander and Foerster, Jakob N.},
  journal={arXiv preprint arXiv:2503.17821},
  year={2025}
}

@misc{jain2026standpoint,
  title={Alignment Is Standpoint: Constructive Observation-Fiber Coordination and State-Space Fibration in Cubical Type Theory},
  author={Jain, Avik},
  year={2026},
  url={https://hyperactivity.ai/alignment-is-standpoint}
}
```
