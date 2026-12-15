# Per-object progress during manipulation

Partial reward describes the current valid work. Picking up the next object
must preserve contributions from other released, correctly placed objects.
Regrasping or displacing a credited object removes its contribution. A
structure supported by a held or invalid member cannot retain dependent
placement credit.

Held objects remain in the real collision geometry. They do not count as
released placements, selected arithmetic values, completed support members, or
completed prerequisite stages. Final success retains each task's physical,
semantic, release, and stage-order requirements.

Partial-progress predicates use the eligible objects relevant to each
component. A global requirement that every object be released, flat, or resting
on the table cannot erase independent completed components while another piece
is in transit. Incorrect released placements and genuine collisions remain
subject to the task's rules.

Pad and marked-cell placement tasks use continuous footprint overhang credit:
full containment earns full placement quality, tapering linearly to zero at
30 mm outside the actual boundary. Other placement objectives retain their
30/15/5 mm precision tiers. Reset normalization remains in both profiles.
Reward can decrease when the current arrangement loses valid work; no
historical maximum or accumulated placement bonus is introduced.

Make Pairs assigns each cube to the pad with the greatest positive projected
footprint overlap. A valid single cube contributes half a pair, weighted by its
placement quality. Wrong-color cubes, overfill and duplicate-slot occupancy
cancel only that pad's contribution. Distractor displacement remains a success
constraint without erasing unrelated placement credit.

Placement progress and final success are separate signals. When every required
placement is complete, manipulating an unrelated spare can leave placement
reward at its maximum while the task's release or spare-storage requirements
keep success false. Tasks with an explicit completion component retain it.

## Affected tasks

These 44 tasks had a global grasp gate after the four grid-transform fixes
and the cantilever fix. Forty-three now apply per-object eligibility to
partial progress. Repair symmetry has an explicit grasp-aware hook but retains
its binary one-move completion rule.

| Family | Task |
|---|---|
| A | `reasoning_pnp_a_clear_passage` |
| A | `reasoning_pnp_a_three_steps` |
| A | `reasoning_pnp_a_height_map` |
| A | `reasoning_pnp_a_rectangle` |
| C | `reasoning_pnp_c_pick_requested_quantity` |
| C | `reasoning_pnp_c_complete_ten_frame` |
| C | `reasoning_pnp_c_make_pairs` |
| C | `reasoning_pnp_c_difference_in_counts` |
| C | `reasoning_pnp_c_multicolor_order` |
| C | `reasoning_pnp_c_split_equal_groups` |
| C | `reasoning_pnp_c_balance_two_totals` |
| C | `reasoning_pnp_c_multiplication_array` |
| C | `reasoning_pnp_c_divide_with_remainder` |
| C | `reasoning_pnp_c_build_target_length` |
| D | `reasoning_pnp_d_work_backward` |
| D | `reasoning_pnp_d_measure_line` |
| D | `reasoning_pnp_d_same_area` |
| D | `reasoning_pnp_d_change_unit` |
| D | `reasoning_pnp_d_compare_lengths` |
| D | `reasoning_pnp_d_make_value` |
| D | `reasoning_pnp_d_fewer_blocks` |
| D | `reasoning_pnp_d_shop_budget` |
| D | `reasoning_pnp_d_allocate_teams` |
| D | `reasoning_pnp_d_knapsack` |
| E | `reasoning_pnp_e_layer_by_layer` |
| E | `reasoning_pnp_e_share_pieces` |
| E | `reasoning_pnp_e_fill_gap` |
| E | `reasoning_pnp_e_same_pieces` |
| E | `reasoning_pnp_e_repair_symmetry` |
| E | `reasoning_pnp_e_extend_alternating` |
| E | `reasoning_pnp_e_extend_growing` |
| E | `reasoning_pnp_e_color_height` |
| E | `reasoning_pnp_e_fix_sequence_error` |
| E | `reasoning_pnp_e_interleaved_sequences` |
| F | `reasoning_pnp_f_castle_path` |
| F | `reasoning_pnp_f_bridge_limited` |
| F | `reasoning_pnp_f_replan_supports` |
| F | `reasoning_pnp_f_support_order` |
| F | `reasoning_pnp_f_mirrored_layouts` |
| F | `reasoning_pnp_f_two_towers` |
| F | `reasoning_pnp_f_build_from_description` |
| F | `reasoning_pnp_f_identify_matching` |
| F | `reasoning_pnp_f_place_relative` |
| F | `reasoning_pnp_f_conditional` |

## Related task status

- Mirror image, rotate 90, copy offset, and half-turn already score released
  answer cubes independently.
- Equal towers, Group B, and mixed-shape stacking already use per-object
  release eligibility for partial progress.
- Cantilever separately scores contact, balance, overhang, and released
  completion.
- The single-target control task uses continuous footprint placement credit.
  Its single placement still depends on the other cubes satisfying the supply
  constraints; full release remains a success condition.
- Repair symmetry retains its one-move invariant; its explicit per-object hook
  does not introduce rewards for violating the required unchanged pattern.
- Puzzle and game evaluators use their own event and episode contracts; this
  change does not alter them.
