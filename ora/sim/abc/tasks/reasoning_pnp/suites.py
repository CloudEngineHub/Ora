"""Frozen task sets used by the playground and headless reasoning evaluations."""

V1 = frozenset({
    "reasoning_pnp_a_cantilever",
    "reasoning_pnp_a_clear_passage",
    "reasoning_pnp_a_copy_offset",
    "reasoning_pnp_a_equal_towers",
    "reasoning_pnp_a_half_turn",
    "reasoning_pnp_a_height_map",
    "reasoning_pnp_a_mirror_image",
    "reasoning_pnp_a_rectangle",
    "reasoning_pnp_a_rotate_90",
    "reasoning_pnp_a_three_steps",
    "reasoning_pnp_b_arrange_by_position_clues",
    "reasoning_pnp_b_arrange_with_spacing_clues",
    "reasoning_pnp_b_change_sorting_rule",
    "reasoning_pnp_b_correct_misclassified",
    "reasoning_pnp_b_insert_into_sorted_row",
    "reasoning_pnp_b_order_prisms_by_height",
    "reasoning_pnp_b_select_by_exclusion",
    "reasoning_pnp_b_sort_by_color_then_length",
    "reasoning_pnp_b_sort_by_shape",
    "reasoning_pnp_b_sort_into_four_sets",
    "reasoning_pnp_c_balance_two_totals",
    "reasoning_pnp_c_build_target_length",
    "reasoning_pnp_c_complete_ten_frame",
    "reasoning_pnp_c_difference_in_counts",
    "reasoning_pnp_c_divide_with_remainder",
    "reasoning_pnp_c_make_pairs",
    "reasoning_pnp_c_multicolor_order",
    "reasoning_pnp_c_multiplication_array",
    "reasoning_pnp_c_pick_requested_quantity",
    "reasoning_pnp_c_split_equal_groups",
    "reasoning_pnp_ctrl_move_one_colored_cube",
    "reasoning_pnp_d_allocate_teams",
    "reasoning_pnp_d_change_unit",
    "reasoning_pnp_d_compare_lengths",
    "reasoning_pnp_d_fewer_blocks",
    "reasoning_pnp_d_knapsack",
    "reasoning_pnp_d_make_value",
    "reasoning_pnp_d_measure_line",
    "reasoning_pnp_d_same_area",
    "reasoning_pnp_d_shop_budget",
    "reasoning_pnp_d_work_backward",
    "reasoning_pnp_e_color_height",
    "reasoning_pnp_e_extend_alternating",
    "reasoning_pnp_e_extend_growing",
    "reasoning_pnp_e_fill_gap",
    "reasoning_pnp_e_fix_sequence_error",
    "reasoning_pnp_e_interleaved_sequences",
    "reasoning_pnp_e_layer_by_layer",
    "reasoning_pnp_e_repair_symmetry",
    "reasoning_pnp_e_same_pieces",
    "reasoning_pnp_e_share_pieces",
    "reasoning_pnp_f_bridge_limited",
    "reasoning_pnp_f_build_from_description",
    "reasoning_pnp_f_castle_path",
    "reasoning_pnp_f_conditional",
    "reasoning_pnp_f_identify_matching",
    "reasoning_pnp_f_mirrored_layouts",
    "reasoning_pnp_f_place_relative",
    "reasoning_pnp_f_replan_supports",
    "reasoning_pnp_f_support_order",
    "reasoning_pnp_f_two_towers",
    "stack_mixed_shapes",
})

GAMES_V4 = frozenset({
    "reasoning_pnp_tic_tac_toe",
    "reasoning_pnp_four_in_row",
    "reasoning_pnp_connect_three",
    "reasoning_pnp_tic_tac_toe_amazon",
})
PUZZLES_V1: frozenset[str] = frozenset(
    [
        "reasoning_pnp_equation_completion",
        "reasoning_pnp_maximize_number",
        "reasoning_pnp_count_and_place",
        "reasoning_pnp_occluded_color_recall",
        "reasoning_pnp_observe_then_place",
        "reasoning_pnp_match_discarded_set",
        "reasoning_pnp_language_ordered_placement",
        "reasoning_pnp_language_category_sort",
        "reasoning_pnp_language_pair_transfer",
    ]
)
CATALOGUE: frozenset[str] = V1 | GAMES_V4 | PUZZLES_V1
EVAL_SUITES = ("v1", "games_v4", "puzzles_v1")
_SUITES: dict[str, frozenset[str]] = {
    "v1": V1,
    "games_v4": GAMES_V4,
    "puzzles_v1": PUZZLES_V1,
}


def suite_names(version: str = "v1") -> frozenset[str]:
    """Return the frozen set of catalogue task names in a named suite version."""

    if version not in _SUITES:
        raise KeyError(f"unknown reasoning_pnp suite version {version!r}; have {sorted(_SUITES)}")
    return _SUITES[version]
