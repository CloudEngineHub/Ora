# Reasoning PnP · reward functions

## Partial progress while another object is held

Construction, counting, arithmetic, pattern, and planning tasks score their
valid released contributions independently while another object is manipulated.
Regrasping a credited object removes its own contribution and any work that
depends on its support. Final success retains the task's physical and release
requirements.

See [the complete affected-task list and contract](per_object_progress.md).
The historical equations below describe earlier scoring behavior.

## Historical grid-transform rewards

For current footprint rewards, see [the current contract](per_object_progress.md).

`reasoning_pnp_a_rotate_90`, `reasoning_pnp_a_mirror_image`,
`reasoning_pnp_a_copy_offset`, and `reasoning_pnp_a_half_turn` score each
released answer cube independently. Holding the next cube preserves credit
for cubes that remain correctly placed. Re-grasping, lifting, or displacing a
credited cube removes its own contribution; scores describe the current
arrangement rather than accumulated placement events.

At each radial XY tolerance $\tau\in\{0.030,0.015,0.005\}$ metres, let
$e_i(\tau)$ indicate that answer cube $i$ is released, within $\tau$ of its
colour-matched target, resting on the table, and nonpenetrating:

$$p_\tau=\frac{1}{3}\sum_{i=1}^{3}e_i(\tau)
\qquad
N_\tau(p)=\min\!\left(1,\max\!\left(0,\frac{p-p_{\tau,0}}{1-p_{\tau,0}}\right)\right)$$

$$R=0.3\sum_{\tau\in\{0.030,0.015,0.005\}}N_\tau(p_\tau)
\qquad S=\mathbf{1}[p_{0.030}=1]$$

Each tier retains its own recorded-reset baseline $p_{\tau,0}$. With the
ordinary zero-credit supply reset, one cube earns 0.1 within 30 mm, 0.2 within
15 mm, and 0.3 within 5 mm. Two 0.2 placements therefore retain reward 0.4 while
the third cube is held. Maximum reward is 0.9; practical success requires all
three released placements within 30 mm. The `legacy` profile uses the native
strict tolerance and its reset-normalized placed fraction, with a maximum of
1.0 and the same per-cube release rule.

See [the shared evaluator](../group_a/evaluators.py)
and [precision-tier composition](../placement_reward.py).

## Historical notation and native curves

The following equations and figures record the historical implementation of 72 tasks. The implementation links point to the corresponding Ora files. The figures predate the precision tiers and the per-cube grid release rule above. They use the historical global release multiplier and reference reward of 1.

$R$: returned reward; $Q$: `training_reward` when separately exposed; $S$: complete current success predicate.

$$F(p)=r\left[S+(1-S)\min(1,\max(0,p))\right]\qquad N(x)=\min\!\left(1,\max\!\left(0,\frac{x-p_0}{1-p_0}\right)\right)$$

$$p_0=\text{raw task score at recorded reset}\qquad C(e,d)=1-\min(e/d,1)\qquad I_x=\mathbf{1}[x]$$

$r$: all task objects released; $t$: all relevant pieces at table height; $f$: all flat/upright; $a$: no boundary ambiguity; $v$: all active cubes upright, grounded, with none stacked above; $H$: recorded prerequisite stage; ${}^\star$: target value.

Predicates retain each task's source tolerances. Figures are authored native evaluator snapshots, not robot rollouts; the robot/enclosure are hidden. Curves illustrate one sequence, not every state. All 72 reset scores are zero. Prefilled arrangements enter the per-episode baseline $p_0$. Group B table predicates exclude grasped pieces; other $F$ formulas require all task objects released. Equal towers and mixed shapes retain per-object release scoring.

Figures use seed 0 except color-height (seed 1). Red crosses show an invalid placement; the next point repairs it. Overlapping and unsupported states are authored stress cases.

## A · Construction / transforms

### `reasoning_pnp_a_cantilever`

[Current implementation](../group_a/evaluators.py#L965)

$$R=N\!\left(F\!\left(\frac{1}{2} I_{\mathrm{flat,\ grounded\ base,\ bar\ supported}}\right)\right)$$

Correct overhang completes the goal; the loose base alone contributes zero.

![reasoning_pnp_a_cantilever: reset R=0, reference R=1](figures/reasoning_pnp_a_cantilever-3cea69b08fca.png)

### `reasoning_pnp_a_clear_passage`

[Current implementation](../group_a/evaluators.py#L370)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{supports\ placed}}}{3}\right)\right)$$

Each upright, grounded support fully in the patch contributes $1/3$; valid released beam, width and height complete the goal.

![reasoning_pnp_a_clear_passage: reset R=0, reference R=1](figures/reasoning_pnp_a_clear_passage-515a8e064cfa.png)

### `reasoning_pnp_a_copy_offset`

[Current implementation](../group_a/evaluators.py#L1279)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{correct\ target,\ table}}}{N_{\mathrm{blocks}}}\right)\right)$$

![reasoning_pnp_a_copy_offset: reset R=0, reference R=1](figures/reasoning_pnp_a_copy_offset-d4f96a97e424.png)

### `reasoning_pnp_a_equal_towers`

[Current implementation](../group_a/evaluators.py#L171)

$$R=\frac{c_A+c_B-I_{c_A+c_B=5\,\land\,|h_A-h_B|>0.003}}{5}$$

$c_A,c_B$: longest released, upright, table-rooted chain on each matching patch; $h_A,h_B$: chain heights (m).

![reasoning_pnp_a_equal_towers: reset R=0, reference R=1](figures/reasoning_pnp_a_equal_towers-dc89688fe5a7.png)

### `reasoning_pnp_a_half_turn`

[Current implementation](../group_a/evaluators.py#L1279)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{correct\ target,\ table}}}{N_{\mathrm{blocks}}}\right)\right)$$

![reasoning_pnp_a_half_turn: reset R=0, reference R=1](figures/reasoning_pnp_a_half_turn-ca4110a77fef.png)

### `reasoning_pnp_a_height_map`

[Current implementation](../group_a/evaluators.py#L935)

$$R=N\!\left(F\!\left(\frac{\max(c-e,0)}{\sum_j h_j^\star}\right)\right)$$

$c$: correctly leveled upright cubes in table-rooted prefixes at target sites; $e$: cubes exceeding site heights.

![reasoning_pnp_a_height_map: reset R=0, reference R=1](figures/reasoning_pnp_a_height_map-bfdccb4400b5.png)

### `reasoning_pnp_a_mirror_image`

[Current implementation](../group_a/evaluators.py#L1279)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{correct\ target,\ table}}}{N_{\mathrm{blocks}}}\right)\right)$$

![reasoning_pnp_a_mirror_image: reset R=0, reference R=1](figures/reasoning_pnp_a_mirror_image-fada31cd9fa8.png)

### `reasoning_pnp_a_rectangle`

[Current implementation](../group_a/evaluators.py#L1085)

$$R=N\!\left(F\!\left([1-\min(u+e+o,1)]ft\right)\right)$$

$u,e,o$: uncovered, excess and overlap fractions of the target rectangle.

![reasoning_pnp_a_rectangle: reset R=0, reference R=1](figures/reasoning_pnp_a_rectangle-3e31fb6cdd5d.png)

### `reasoning_pnp_a_rotate_90`

[Current implementation](../group_a/evaluators.py#L1279)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{correct\ target,\ table}}}{N_{\mathrm{blocks}}}\right)\right)$$

![reasoning_pnp_a_rotate_90: reset R=0, reference R=1](figures/reasoning_pnp_a_rotate_90-704239012744.png)

### `reasoning_pnp_a_three_steps`

[Current implementation](../group_a/evaluators.py#L801)

$$R=N\!\left(F\!\left(\frac{\max(c-e,0)}{\sum_j h_j^\star}\right)\right)$$

$c$: correctly leveled upright cubes in table-rooted prefixes at target sites; $e$: cubes exceeding site heights.

![reasoning_pnp_a_three_steps: reset R=0, reference R=1](figures/reasoning_pnp_a_three_steps-071221f7b459.png)

## B · Sorting / ordering

### `reasoning_pnp_b_arrange_by_position_clues`

[Current implementation](../group_b/task_034_arrange_by_position_clues.py#L166)

$$R=N\!\left(\frac{1}{2}\left[(1-Bt)\frac{n_{\mathrm{unique,\ supported\ slots}}}{N}+Bt\left(1+\frac{n_{\mathrm{clues\ satisfied}}}{\max(N_{\mathrm{clues}},1)}\right)\right]\right)$$

$B$: one-to-one slot assignment; each credited slot has exactly one released piece resting on the table.

![reasoning_pnp_b_arrange_by_position_clues: reset R=0, reference R=1](figures/reasoning_pnp_b_arrange_by_position_clues-7633409396b7.png)

### `reasoning_pnp_b_arrange_with_spacing_clues`

[Current implementation](../group_b/task_035_arrange_with_spacing_clues.py#L172)

$$R=N\!\left(\frac{1}{2}\left[(1-Bt)\frac{n_{\mathrm{unique,\ supported\ slots}}}{N}+Bt\left(1+\frac{n_{\mathrm{clues\ satisfied}}}{\max(N_{\mathrm{clues}},1)}\right)\right]\right)$$

$B$: one-to-one slot assignment; each credited slot has exactly one released piece resting on the table.

![reasoning_pnp_b_arrange_with_spacing_clues: reset R=0, reference R=1](figures/reasoning_pnp_b_arrange_with_spacing_clues-e450d8e8c4ca.png)

### `reasoning_pnp_b_change_sorting_rule`

[Current implementation](../group_b/task_028_change_sorting_rule.py#L251)

$$R=N\!\left(\frac{1}{2}\left[(1-H)\frac{c_1}{N}+H\left(1+\frac{c_2}{N}\right)\right]\right)$$

$c_j$: released, non-overlapping blocks correctly sorted under rule $j$; $H$: first rule fully demonstrated.

![reasoning_pnp_b_change_sorting_rule: reset R=0, reference R=1](figures/reasoning_pnp_b_change_sorting_rule-a8ab62be9252.png)

### `reasoning_pnp_b_correct_misclassified`

[Current implementation](../group_b/task_031_correct_misclassified.py#L395)

$$R=N\!\left(\frac{n_{\mathrm{correct\ region,\ table,\ clear}}}{N_{\mathrm{blocks}}}\right)$$

Clear: the piece's planar footprint does not penetrate another piece.

![reasoning_pnp_b_correct_misclassified: reset R=0, reference R=1](figures/reasoning_pnp_b_correct_misclassified-8f103c3c2caa.png)

### `reasoning_pnp_b_insert_into_sorted_row`

[Current implementation](../group_b/task_033_insert_into_sorted_row.py#L181)

$$R=N\!\left(\frac{n_{\mathrm{ranked\ slot,\ table,\ yaw}}}{N_{\mathrm{bars}}}\right)$$

![reasoning_pnp_b_insert_into_sorted_row: reset R=0, reference R=1](figures/reasoning_pnp_b_insert_into_sorted_row-f796822a4788.png)

### `reasoning_pnp_b_order_prisms_by_height`

[Current implementation](../group_b/task_032_order_prisms_by_height.py#L202)

$$R=N\!\left(\frac{n_{\mathrm{ranked,\ table,\ upright}}+n_{\mathrm{distractors\ clear}}}{N_{\mathrm{eligible}}+N_{\mathrm{distractors}}}\right)$$

![reasoning_pnp_b_order_prisms_by_height: reset R=0, reference R=1](figures/reasoning_pnp_b_order_prisms_by_height-2a2f9ad2bea8.png)

### `reasoning_pnp_b_select_by_exclusion`

[Current implementation](../group_b/task_030_select_by_exclusion.py#L241)

$$R=N\!\left(\frac{n_{\mathrm{qualifying\ in\ result}}+n_{\mathrm{disqualified\ in\ source}}}{N_{\mathrm{blocks}}}\right)$$

Both counts require table height, release, and no footprint overlap; source pieces already correct at reset enter $p_0$.

![reasoning_pnp_b_select_by_exclusion: reset R=0, reference R=1](figures/reasoning_pnp_b_select_by_exclusion-cb1a178a8fd8.png)

### `reasoning_pnp_b_sort_by_color_then_length`

[Current implementation](../group_b/task_036_sort_by_color_then_length.py#L201)

$$R=N\!\left(\frac{n_{\mathrm{color+length\ slot,\ table,\ yaw}}}{N_{\mathrm{bars}}}\right)$$

![reasoning_pnp_b_sort_by_color_then_length: reset R=0, reference R=1](figures/reasoning_pnp_b_sort_by_color_then_length-d70fb04347cc.png)

### `reasoning_pnp_b_sort_by_shape`

[Current implementation](../group_b/task_027_sort_by_shape.py#L178)

$$R=N\!\left(\frac{n_{\mathrm{correct\ region,\ table,\ clear}}}{N_{\mathrm{blocks}}}\right)$$

Clear: the piece's planar footprint does not penetrate another piece.

![reasoning_pnp_b_sort_by_shape: reset R=0, reference R=1](figures/reasoning_pnp_b_sort_by_shape-f464c3cfaf8a.png)

### `reasoning_pnp_b_sort_into_four_sets`

[Current implementation](../group_b/task_029_sort_into_four_sets.py#L204)

$$R=N\!\left(\frac{n_{\mathrm{correct\ region,\ table,\ clear}}}{N_{\mathrm{blocks}}}\right)$$

Clear: the piece's planar footprint does not penetrate another piece.

![reasoning_pnp_b_sort_into_four_sets: reset R=0, reference R=1](figures/reasoning_pnp_b_sort_into_four_sets-fab6d3fca349.png)

## C · Counting / arithmetic

### `reasoning_pnp_c_balance_two_totals`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(\frac{5b+2p}{7}va\right)\right)$$

$b=2\min(V_A,V_B)/V_{\mathrm{inventory}}$; $p=n_{\mathrm{placed}}/N$; $V$: summed cube values.

![reasoning_pnp_c_balance_two_totals: reset R=0, reference R=1](figures/reasoning_pnp_c_balance_two_totals-fb57d7f79b65.png)

### `reasoning_pnp_c_build_target_length`

[Current implementation](../group_c/evaluator.py#L1238)

$$R=N\!\left(F\!\left(C(|L-L^\star|,L^\star)\min\!\left(\frac{L_{\mathrm{connected}}}{L^\star},1\right)\frac{1+I_{\mathrm{ends}}}{2}I_{\mathrm{supported,\ spare}}\right)\right)$$

$L$: nominal length in lane; $L_{\mathrm{connected}}$: supported, aligned prefix from start; both endpoints must align for $I_{\mathrm{ends}}=1$.

![reasoning_pnp_c_build_target_length: reset R=0, reference R=1](figures/reasoning_pnp_c_build_target_length-a87ebe52d432.png)

### `reasoning_pnp_c_complete_ten_frame`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(C(N_{\mathrm{target}}-n_{\mathrm{filled}}+n_{\mathrm{extra}},N_{\mathrm{target}})vI_{\mathrm{prefill\ preserved}}\right)\right)$$

$n_{\mathrm{filled}}$: target cells with exactly one clear cube; $n_{\mathrm{extra}}$: other cubes overlapping frame/board. Prefill enters $p_0$.

![reasoning_pnp_c_complete_ten_frame: reset R=0, reference R=1](figures/reasoning_pnp_c_complete_ten_frame-5083d6a10ba9.png)

### `reasoning_pnp_c_difference_in_counts`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(C(2|p-p^\star|+|m-m^\star|+n_{\mathrm{minority}},N)vI_{\mathrm{correct\ mark\ colors,\ distractors\ preserved}}\right)\right)$$

$p$: complete red/blue columns; $m$: majority cubes in result; $m^\star$: required surplus.

![reasoning_pnp_c_difference_in_counts: reset R=0, reference R=1](figures/reasoning_pnp_c_difference_in_counts-60a177a38bb5.png)

### `reasoning_pnp_c_divide_with_remainder`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(C(g|k-k^\star|+|n_{\mathrm{rem}}-n_{\mathrm{rem}}^\star|,N)vI_{\mathrm{distractors\ preserved}}\right)\right)$$

$g$: group size; $k$: groups containing exactly $g$ clear cubes.

![reasoning_pnp_c_divide_with_remainder: reset R=0, reference R=1](figures/reasoning_pnp_c_divide_with_remainder-ad1ed1e70eec.png)

### `reasoning_pnp_c_make_pairs`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(C(2|p-p^\star|+|n_{\mathrm{rem}}-n_{\mathrm{rem}}^\star|,N)vI_{\mathrm{distractors\ preserved}}\right)\right)$$

$p$: complete pairs of clear cubes; $n_{\mathrm{rem}}$: clear cubes in remainder.

![reasoning_pnp_c_make_pairs: reset R=0, reference R=1](figures/reasoning_pnp_c_make_pairs-9c7bd449b9bb.png)

### `reasoning_pnp_c_multicolor_order`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(C\!\left(\sum_c|n_c-q_c|,\sum_c q_c\right)vaI_{\mathrm{prefill,\ distractors\ preserved}}\right)\right)$$

$n_c$: delivered clear cubes of color $c$; $q_c$: ordered count; supplied deliveries enter $p_0$.

![reasoning_pnp_c_multicolor_order: reset R=0, reference R=1](figures/reasoning_pnp_c_multicolor_order-ecb28d4fd3fc.png)

### `reasoning_pnp_c_multiplication_array`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(C(N_{\mathrm{target}}-n_{\mathrm{filled}}+n_{\mathrm{extra}},N_{\mathrm{target}})v\right)\right)$$

$n_{\mathrm{filled}}$: target cells with exactly one clear cube; $n_{\mathrm{extra}}$: other cubes overlapping frame/board. Prefill enters $p_0$.

![reasoning_pnp_c_multiplication_array: reset R=0, reference R=1](figures/reasoning_pnp_c_multiplication_array-4e92ce548482.png)

### `reasoning_pnp_c_pick_requested_quantity`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(C(|n-q|,q)va\right)\right)$$

$n$: clear cubes inside result; $q$: requested count.

![reasoning_pnp_c_pick_requested_quantity: reset R=0, reference R=1](figures/reasoning_pnp_c_pick_requested_quantity-fcd70bf106c9.png)

### `reasoning_pnp_c_split_equal_groups`

[Current implementation](../group_c/evaluator.py#L241)

$$R=N\!\left(F\!\left(\frac{\min(n_A,q)+\min(n_B,q)}{N}vaI_{\mathrm{distractors\ preserved}}\right)\right)$$

$q=N/2$; $n_A,n_B$: clear cubes inside each group.

![reasoning_pnp_c_split_equal_groups: reset R=0, reference R=1](figures/reasoning_pnp_c_split_equal_groups-9c3b8f47614c.png)

## D · Quantities / staged reasoning

### `reasoning_pnp_d_allocate_teams`

[Current implementation](../group_d/task_060_allocate_teams.py#L290)

$$R=N\!\left(F\!\left(C\!\left(\sum_c|n_{A,c}-q_{A,c}|+\sum_c|n_{B,c}-q_{B,c}|,\sum_c(q_{A,c}+q_{B,c})\right)ta\right)\right)$$

$n_{A,c},n_{B,c}$: region counts; $q_{A,c},q_{B,c}$: requested team inventories.

![reasoning_pnp_d_allocate_teams: reset R=0, reference R=1](figures/reasoning_pnp_d_allocate_teams-6895eed6ec22.png)

### `reasoning_pnp_d_change_unit`

[Current implementation](../group_d/task_054_change_unit.py#L422)

$$R=N\!\left(F\!\left(\frac{H}{2}(1+I_{\mathrm{long\ lane\ valid}}I_{\mathrm{short\ lane\ valid}})ft\right)\right)$$

$H$: long-only phase demonstrated and its selected long-bar arrangement preserved. Completion also requires both lanes valid now, including spare exclusion.

![reasoning_pnp_d_change_unit: reset R=0, reference R=1](figures/reasoning_pnp_d_change_unit-650d88850c28.png)

### `reasoning_pnp_d_compare_lengths`

[Current implementation](../group_d/task_056_compare_lengths.py#L332)

$$R=N\!\left(F\!\left(\frac{H}{2}(1+I_{\mathrm{long\ in\ result,\ short\ aligned}})t\right)\right)$$

$H$: both lengths demonstrated at the common start; revoked if the short-bar reference is disturbed.

![reasoning_pnp_d_compare_lengths: reset R=0, reference R=1](figures/reasoning_pnp_d_compare_lengths-90887f7b13ab.png)

### `reasoning_pnp_d_fewer_blocks`

[Current implementation](../group_d/task_058_fewer_blocks.py#L249)

$$R=N\!\left(F\!\left(\frac{5C(|V-V^\star|,V^\star)+2C(|n-n^\star|,n^\star)}{7}ta\right)\right)$$

$V$: selected value; $n$: selected count; $n^\star$: minimum count.

![reasoning_pnp_d_fewer_blocks: reset R=0, reference R=1](figures/reasoning_pnp_d_fewer_blocks-ebccc941aec0.png)

### `reasoning_pnp_d_knapsack`

[Current implementation](../group_d/task_061_knapsack.py#L236)

$$R=N\!\left(F\!\left(C(|V-V^\star|,\max(V^\star,1))I_{\mathrm{weight}\leq\mathrm{capacity}}ta\right)\right)$$

$V$: selected score; $V^\star$: optimal score.

![reasoning_pnp_d_knapsack: reset R=0, reference R=1](figures/reasoning_pnp_d_knapsack-6bba74a64688.png)

### `reasoning_pnp_d_make_value`

[Current implementation](../group_d/task_057_make_value.py#L209)

$$R=N\!\left(F\!\left(C(|V-V^\star|,\max(V^\star,1))ta\right)\right)$$

$V$: denominations summed inside answer.

![reasoning_pnp_d_make_value: reset R=0, reference R=1](figures/reasoning_pnp_d_make_value-a9915dc81ff7.png)

### `reasoning_pnp_d_measure_line`

[Current implementation](../group_d/task_052_measure_line.py#L207)

$$R=N\!\left(F\!\left(\frac{\min(c,k)}{k}C(|n-k|,k)\frac{1+I_{\mathrm{end}}}{2}fta\right)\right)$$

$n$: bars in lane; $k$: requested units; $c$: connected, aligned prefix from start.

![reasoning_pnp_d_measure_line: reset R=0, reference R=1](figures/reasoning_pnp_d_measure_line-1f492d0db660.png)

### `reasoning_pnp_d_same_area`

[Current implementation](../group_d/task_053_same_area.py#L218)

$$R=N\!\left(F\!\left((1-H)\frac{p_{\mathrm{grid}}}{2}+H\frac{1+p_{\mathrm{row}}}{2}\right)\right)$$

$p$: occupied-site fractions, zero when any block is off the table; $H$: full released grid previously demonstrated.

![reasoning_pnp_d_same_area: reset R=0, reference R=1](figures/reasoning_pnp_d_same_area-3bca70ae2e0d.png)

### `reasoning_pnp_d_shop_budget`

[Current implementation](../group_d/task_059_shop_budget.py#L303)

$$R=N\!\left(F\!\left(\frac{k_{\mathrm{categories}}}{K}I_{\mathrm{cost}\leq\mathrm{budget}}ta\right)\right)$$

![reasoning_pnp_d_shop_budget: reset R=0, reference R=1](figures/reasoning_pnp_d_shop_budget-4c632bf15757.png)

### `reasoning_pnp_d_work_backward`

[Current implementation](../group_d/task_051_work_backward.py#L208)

$$R=N\!\left(F\!\left(C(|n+\sum_j\Delta_j-y^\star|,\max(y^\star,1))ta\right)\right)$$

$n$: grounded answer cubes; $\Delta_j$: arithmetic operations; $y^\star$: required final count.

![reasoning_pnp_d_work_backward: reset R=0, reference R=1](figures/reasoning_pnp_d_work_backward-780bf0eaa55e.png)

## E · Patterns / tiling

### `reasoning_pnp_e_color_height`

[Current implementation](../group_e/task_024_color_height.py#L231)

$$R=N\!\left(F\!\left(C(|n-h^\star|,h^\star)I_{\mathrm{correct\ color,\ stack\ supported,\ spares\ valid}}a\right)\right)$$

$n$: cubes fully inside the patch; $h^\star$: requested height in cubes. Excess cubes reduce credit. Figure: seed 1, $h^\star=1$.

![reasoning_pnp_e_color_height: reset R=0, reference R=1](figures/reasoning_pnp_e_color_height-56f31e9270fe.png)

### `reasoning_pnp_e_extend_alternating`

[Current implementation](../group_e/task_022_extend_alternating.py#L200)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{correct\ color\ sites}}}{N_{\mathrm{sites}}}\right)\right)$$

![reasoning_pnp_e_extend_alternating: reset R=0, reference R=1](figures/reasoning_pnp_e_extend_alternating-d0a457fd0357.png)

### `reasoning_pnp_e_extend_growing`

[Current implementation](../group_e/task_023_extend_growing.py#L220)

$$R=N\!\left(F\!\left(C(|n-n^\star|,n^\star)I_{\mathrm{separated,\ spares\ outside}}t\right)\right)$$

$n$: supported answer cubes; $n^\star$: requested count.

![reasoning_pnp_e_extend_growing: reset R=0, reference R=1](figures/reasoning_pnp_e_extend_growing-0d8a0c5a63da.png)

### `reasoning_pnp_e_fill_gap`

[Current implementation](../group_e/task_015_fill_gap.py#L325)

$$R=N\!\left(F\!\left(I_{\mathrm{cover,\ one\ candidate,\ others\ outside}}ft\right)\right)$$

![reasoning_pnp_e_fill_gap: reset R=0, reference R=1](figures/reasoning_pnp_e_fill_gap-3b8c91fae98e.png)

### `reasoning_pnp_e_fix_sequence_error`

[Current implementation](../group_e/task_025_fix_sequence_error.py#L271)

$$R=N\!\left(F\!\left(\frac{\max(n_{\mathrm{correct,\ preserved\ sites}}+I_{\mathrm{wrong\ cube\ discarded}}-n_{\mathrm{invalid\ spares}},0)}{N_{\mathrm{sites}}+1}\right)\right)$$

Originally correct cubes must remain within 4 mm of their own sites. Unused pieces must rest in the workspace, outside the row and discard patch.

![reasoning_pnp_e_fix_sequence_error: reset R=0, reference R=1](figures/reasoning_pnp_e_fix_sequence_error-827af14e6f64.png)

### `reasoning_pnp_e_interleaved_sequences`

[Current implementation](../group_e/task_026_interleaved_sequences.py#L209)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{correct\ color\ sites}}}{N_{\mathrm{sites}}}I_{\mathrm{spares\ outside}}t\right)\right)$$

![reasoning_pnp_e_interleaved_sequences: reset R=0, reference R=1](figures/reasoning_pnp_e_interleaved_sequences-743d8921ad75.png)

### `reasoning_pnp_e_layer_by_layer`

[Current implementation](../group_e/task_011_layer_by_layer.py#L223)

$$R=N\!\left(F\!\left(\frac{\max(c-e,0)}{N_{\mathrm{cubes}}}\right)\right)$$

$c$: supported prefixes in the required color order; $e$: cubes exceeding column capacities.

![reasoning_pnp_e_layer_by_layer: reset R=0, reference R=1](figures/reasoning_pnp_e_layer_by_layer-114cb9ca70b5.png)

### `reasoning_pnp_e_repair_symmetry`

[Current implementation](../group_e/task_021_repair_symmetry.py#L237)

$$R=N\!\left(F\!\left(I_{\mathrm{symmetry,\ exactly\ one\ moved}}t\right)\right)$$

![reasoning_pnp_e_repair_symmetry: reset R=0, reference R=1](figures/reasoning_pnp_e_repair_symmetry-e4fd460dd6bd.png)

### `reasoning_pnp_e_same_pieces`

[Current implementation](../group_e/task_016_same_pieces.py#L326)

$$R=N\!\left(F\!\left(\frac{H}{2}(1+I_{\mathrm{final\ strip}})\right)\right)$$

$H$: valid released square previously demonstrated.

![reasoning_pnp_e_same_pieces: reset R=0, reference R=1](figures/reasoning_pnp_e_same_pieces-7fba3b9092d5.png)

### `reasoning_pnp_e_share_pieces`

[Current implementation](../group_e/task_014_share_pieces.py#L312)

$$R=N\!\left(F\!\left(\frac{\max(1-u_A-e_A-o_A,0)+\max(1-u_B-e_B-o_B,0)}{2}ft\right)\right)$$

$u_j,e_j,o_j$: uncovered, excess and overlap fractions in region $j$.

![reasoning_pnp_e_share_pieces: reset R=0, reference R=1](figures/reasoning_pnp_e_share_pieces-2e8e9edb2f19.png)

## F · Structures / spatial reasoning

### `reasoning_pnp_f_bridge_limited`

[Current implementation](../group_f/task_079_bridge_limited.py#L222)

**Current Bridge Limited criterion:** Success requires the inner beam-end edges to be within **8 mm** over the
clear tower gap. Their face normals need not oppose. Each beam must rest on
its tower, the plate must bear on both beams, the assembly must be connected,
supported, flat and released, and distractors must stay outside the build area.
Partial-progress precision tiers use 15/8/5 mm; success uses the 8 mm tier.

**Historical native reward:**

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{required\ pieces\ bearing\ on\ towers}}+I_{\mathrm{route}}}{N_{\mathrm{required}}+1}I_{\mathrm{distractors\ clear}}\right)\right)$$

![reasoning_pnp_f_bridge_limited: reset R=0, reference R=1](figures/reasoning_pnp_f_bridge_limited-9a5bf36def6d.png)

### `reasoning_pnp_f_build_from_description`

[Current implementation](../group_f/task_097_build_from_description.py#L235)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{spatial\ constraints\ satisfied}}}{N_{\mathrm{constraints}}}t\right)\right)$$

![reasoning_pnp_f_build_from_description: reset R=0, reference R=1](figures/reasoning_pnp_f_build_from_description-a9ccd256d0ea.png)

### `reasoning_pnp_f_castle_path`

[Current implementation](../group_f/task_077_castle_path.py#L160)

$$R=N\!\left(F\!\left(\frac{3I_{\mathrm{route}}+2I_{\mathrm{beams\ on\ towers}}+2I_{\mathrm{ends\ meet}}+2I_{\mathrm{plate\ on\ both}}}{9}f\right)\right)$$

![reasoning_pnp_f_castle_path: reset R=0, reference R=1](figures/reasoning_pnp_f_castle_path-46862a869542.png)

### `reasoning_pnp_f_conditional`

[Current implementation](../group_f/task_100_conditional.py#L242)

$$R=N\!\left(F\!\left(\frac{3I_{\mathrm{two\ stacks}}+I_{\mathrm{selected\ branch}}}{4}\right)\right)$$

Branch: valid stacks with the beam supported on them or parked, as prompted.

![reasoning_pnp_f_conditional: reset R=0, reference R=1](figures/reasoning_pnp_f_conditional-73b58c22f0cb.png)

### `reasoning_pnp_f_identify_matching`

[Current implementation](../group_f/task_098_identify_matching.py#L217)

$$R=N\!\left(F\!\left(I_{\mathrm{target\ in\ answer,\ table,\ all\ others\ stayed}}\right)\right)$$

![reasoning_pnp_f_identify_matching: reset R=0, reference R=1](figures/reasoning_pnp_f_identify_matching-2d3be194a940.png)

### `reasoning_pnp_f_mirrored_layouts`

[Current implementation](../group_f/task_095_mirrored_layouts.py#L280)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{color\ matched\ target,\ table}}}{N_{\mathrm{blocks}}}\right)\right)$$

![reasoning_pnp_f_mirrored_layouts: reset R=0, reference R=1](figures/reasoning_pnp_f_mirrored_layouts-b2a2934da175.png)

### `reasoning_pnp_f_place_relative`

[Current implementation](../group_f/task_099_place_relative.py#L231)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{correct\ target,\ table}}}{N_{\mathrm{blocks}}}\right)\right)$$

![reasoning_pnp_f_place_relative: reset R=0, reference R=1](figures/reasoning_pnp_f_place_relative-8e99b011a37f.png)

### `reasoning_pnp_f_replan_supports`

[Current implementation](../group_f/task_080_replan_supports.py#L243)

$$R=N\!\left(F\!\left(\frac{n_{\mathrm{caps\ matched\ to\ distinct\ seams}}+I_{\mathrm{route}}}{N_{\mathrm{caps}}+1}f\right)\right)$$

![reasoning_pnp_f_replan_supports: reset R=0, reference R=1](figures/reasoning_pnp_f_replan_supports-59264e9231d9.png)

### `reasoning_pnp_f_support_order`

[Current implementation](../group_f/task_081_support_order.py#L253)

$$R=N\!\left(F\!\left(\frac{H}{2}(1+I_{\mathrm{final\ castle}})\right)\right)$$

$H$: pedestals placed and released while the bridge remained on the table.

![reasoning_pnp_f_support_order: reset R=0, reference R=1](figures/reasoning_pnp_f_support_order-d7a9b064fb34.png)

### `reasoning_pnp_f_two_towers`

[Current implementation](../group_f/task_096_two_towers.py#L352)

$$R=N\!\left(F\!\left(\frac{\max(c-e,0)}{N_{\mathrm{cubes}}}\right)\right)$$

$c$: supported tower prefixes with correct color order; $e$: cubes exceeding target tower sizes.

![reasoning_pnp_f_two_towers: reset R=0, reference R=1](figures/reasoning_pnp_f_two_towers-ef2a8aecb7bc.png)

## Control / mixed shapes

### `reasoning_pnp_ctrl_move_one_colored_cube`

[Current implementation](../group_ctrl/task_move_one_colored_cube.py#L265)

$$R=N\!\left(F\!\left(I_{\mathrm{exactly\ one\ target,\ supported,\ others\ clear}}\right)\right)$$

![reasoning_pnp_ctrl_move_one_colored_cube: reset R=0, reference R=1](figures/reasoning_pnp_ctrl_move_one_colored_cube-13add058eed8.png)

### `stack_mixed_shapes`

[Current implementation](../stack_mixed_shapes/evaluator.py#L47)

$$R=S+(1-S)\frac{\max(m-1,0)}{3}$$

$m$: largest connected component of released non-roof pieces with support paths to table; $S$: full valid roof-uppermost tower.

![stack_mixed_shapes: reset R=0, reference R=1](figures/stack_mixed_shapes-994b8675dc59.png)

## Puzzles / game

### `reasoning_pnp_equation_completion`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{1}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (one valid missing symbol); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_equation_completion: reset R=0, reference R=1](figures/reasoning_pnp_equation_completion-dfed0affd2e7.png)

### `reasoning_pnp_maximize_number`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{4}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (four digits in optimal order); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_maximize_number: reset R=0, reference R=1](figures/reasoning_pnp_maximize_number-8721240afe3f.png)

### `reasoning_pnp_count_and_place`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{6}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (four placements + two confirmations); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_count_and_place: reset R=0, reference R=1](figures/reasoning_pnp_count_and_place-7ff529d05433.png)

### `reasoning_pnp_occluded_color_recall`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{6}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (three covers + three ordered reveals); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_occluded_color_recall: reset R=0, reference R=1](figures/reasoning_pnp_occluded_color_recall-ed55c9ba9203.png)

### `reasoning_pnp_observe_then_place`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{5}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (five remembered cues); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_observe_then_place: reset R=0, reference R=1](figures/reasoning_pnp_observe_then_place-50620ec00b71.png)

### `reasoning_pnp_match_discarded_set`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{3}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (three matching tiles; distractors stay valid in supply); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_match_discarded_set: reset R=0, reference R=1](figures/reasoning_pnp_match_discarded_set-f7bc15a7dd06.png)

### `reasoning_pnp_language_ordered_placement`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{3}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (three color-to-slot assignments; any placement order); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_language_ordered_placement: reset R=0, reference R=1](figures/reasoning_pnp_language_ordered_placement-3911522b0e5f.png)

### `reasoning_pnp_language_category_sort`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{6}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (six picture tiles in their categories); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_language_category_sort: reset R=0, reference R=1](figures/reasoning_pnp_language_category_sort-6715774ff6be.png)

### `reasoning_pnp_language_pair_transfer`

[Current implementation](../puzzles/task.py#L140)

$$R=Q=E\frac{k}{3}-0.1M,\qquad R_{\mathrm{benchmark}}=S$$

$k$: committed correct events (three ordered color-to-target transfers); $M$: cumulative mistakes; $E$: valid phase/history, physical state, and supply.

![reasoning_pnp_language_pair_transfer: reset R=0, reference R=1](figures/reasoning_pnp_language_pair_transfer-3911522b0e5f.png)

### `reasoning_pnp_tic_tac_toe`

[Current implementation](../tic_tac_toe/task.py#L85)

$$R=E\left(I_{\mathrm{win}}+\frac{1}{2}I_{\mathrm{draw}}\right)$$

$$Q=E\left(I_{\mathrm{win}}+\frac{1}{2}I_{\mathrm{draw}}+I_{\mathrm{active}}\frac{k}{5}\frac{v_{\mathrm{last\ X}}+1}{2}\right)$$

$k$: accepted X moves; $v_{\mathrm{last\ X}}\in\{-1,0,1\}$: minimax value after the last X move; $E$: legal consistent board, no rejected move, and valid physical placements. Loss/invalid: $R=Q=0$.

![reasoning_pnp_tic_tac_toe: reset R=0, reference R=1](figures/reasoning_pnp_tic_tac_toe-e5753cda0000.png)
