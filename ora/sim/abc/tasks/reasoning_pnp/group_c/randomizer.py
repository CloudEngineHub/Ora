"""Scene randomizers for the ``reasoning_pnp_c`` group.

A randomizer owns one task's ``Layout``.
On reset it calls the layout's deterministic ``generate(seed)`` to produce an
``Instance`` (target + scatter +
pre-placed/held-out objects + recolouring), writes the object poses into
``data.qpos``, recolours the per-object materials via ``model.mat_rgba`` for the
policy's cameras, publishes the delivered prompt on ``env.prompt``, and returns a
``RandomizationState`` whose ``metadata`` carries the prompt and the serialisable
goal the evaluator reads back.

The pool is fixed topology, so there is no XML reload: a given seed maps to an
identical scene (same scatter, same recolour, same target), which makes replay and
the 20-distinct-seed baseline reproducible.
"""

from __future__ import annotations

from copy import copy
from typing import Any

import mujoco
import numpy as np
from abc_sim.randomization.core import RandomizationState, SceneRandomizer

from ora.sim.abc.tasks.reasoning_pnp.group_c.layouts import BarLengthLayout, Instance, Layout, QuantityLayout
from ora.sim.abc.tasks.reasoning_pnp.protocol import ReasoningSceneRandomizer, ReferenceCertificationCache


class GroupCRandomizer(ReasoningSceneRandomizer):
    """Apply a layout's seeded instance to the live scene."""

    # The custom randomize() does all placement; the base perturbation sampler is unused.
    perturbations: list = []

    def __init__(self, layout: Layout) -> None:
        super().__init__()
        self._layout = layout
        self._certificates = ReferenceCertificationCache()

    def clone(self) -> "SceneRandomizer":
        return type(self)(self._layout)

    def _material_id(self, model: mujoco.MjModel, name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name))

    def _layout_for(self, model: mujoco.MjModel) -> Layout:
        """The layout whose geometry is compiled into ``model``; the registry layout by default."""

        return self._layout

    def _recolor(self, model: mujoco.MjModel, colors: dict[str, tuple], layout: Layout | None = None) -> None:
        # Each object cube/bar <idx> has material s30c_<stem>_m<idx>; map by object order.
        layout = self._layout if layout is None else layout
        for idx, name in enumerate(layout.object_names):
            rgba = colors[name]
            mat_id = self._material_id(model, f"s30c_{self._layout.stem}_m{idx}")
            if mat_id < 0:
                raise ValueError(
                    f"reasoning_pnp_c: material for object {name!r} missing from scene {self._layout.stem!r}"
                )
            model.mat_rgba[mat_id] = np.asarray(rgba, dtype=np.float32)

    def _reposition_markers(self, model: mujoco.MjModel, marker_positions: dict[str, tuple[float, float]]) -> None:
        # Every movable welded marker receives its absolute pose on every reset.
        for name, (x, y) in marker_positions.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise ValueError(f"reasoning_pnp_c: marker body {name!r} missing from scene {self._layout.stem!r}")
            model.body_pos[bid, :2] = (float(x), float(y))

    def _apply_appearance(self, model, instance, layout):
        self._recolor(model, {k: tuple(v) for k, v in instance.colors.items()}, layout)

    def _generate_instance(self, layout: Layout, seed: int, request: Any | None):
        if request is None:
            return layout.generate(seed)
        if layout.kind != "ten_frame" or not isinstance(request, dict) or set(request) != {"configuration"}:
            raise ValueError("explicit configuration requests are supported only for ten_frame")
        if request["configuration"] is None:
            raise ValueError("an explicit configuration cannot be null")
        return layout.generate(seed, configuration=request["configuration"])

    def prepare_reset(
        self,
        *,
        request: Any = None,
        randomize: bool = True,
        seed: int | None = None,
        keep_arm_state: bool = False,
    ) -> None:
        """Validate the actual seeded request on a candidate native scene."""
        if request is None:
            return
        if not randomize:
            raise ValueError("explicit Group C options require randomize=True")
        env = self._env_ref
        if env is None:
            raise RuntimeError("Group C reset preflight requires a bound native environment")
        candidate = copy(env.model)
        staged = mujoco.MjData(candidate)
        if keep_arm_state:
            for name, values in env._get_reset_robot_qpos().items():
                staged.qpos[env._robot_qpos_slices[name]] = values
        else:
            env._write_policy_qpos(staged.qpos, env.get_init_q().astype(np.float32, copy=True))
        self.clone().randomize(candidate, staged, seed=seed, request=request)

    def randomize(
        self,
        model: Any,
        data: Any,
        seed: int | None = None,
        request: Any | None = None,
    ) -> RandomizationState:
        layout = self._layout_for(model)
        instance = self._generate_instance(layout, int(seed) if seed is not None else 0, request)

        for joint, (x, y, z, yaw) in instance.placements.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            if jid < 0:
                raise ValueError(f"reasoning_pnp_c: joint {joint!r} missing from scene {self._layout.stem!r}")
            adr = int(model.jnt_qposadr[jid])
            w = np.cos(yaw / 2.0)
            qz = np.sin(yaw / 2.0)
            data.qpos[adr : adr + 3] = [x, y, z]
            data.qpos[adr + 3 : adr + 7] = [w, 0.0, 0.0, qz]
        data.qvel[:] = 0.0
        self._apply_appearance(model, instance, layout)
        self._reposition_markers(model, instance.marker_positions)
        metadata = instance.metadata()
        drift = self._certificates.check(
            model,
            metadata["reference_poses"],
            seconds=float(instance.goal["reference_settle_seconds"]),
            max_drift_m=float(instance.goal["max_drift_m"]),
        )
        metadata["reference_drift_m"] = drift

        if self._env_ref is not None:
            self._env_ref.prompt = instance.prompt
        mujoco.mj_forward(model, data)

        state = RandomizationState(
            seed=seed or 0,
            object_states=instance.object_states(),
            metadata=metadata,
        )
        return self.finalize_state(model, state)


class DivideRandomizer(GroupCRandomizer):
    """Apply an exact full divide configuration through native reset options."""

    def _generate_instance(self, layout: Layout, seed: int, request: Any | None):
        if request is None:
            return layout.generate(seed)
        if not isinstance(request, dict) or set(request) != {"configuration"}:
            raise ValueError("divide reset request must contain exactly configuration")
        if not isinstance(request["configuration"], dict):
            raise ValueError("divide configuration must be a complete mapping, not null")
        return layout.generate(seed, configuration=request["configuration"])


class BalanceRandomizer(GroupCRandomizer):
    """Accept complete deterministic configurations through native reset options."""

    model_state_fields = (*ReasoningSceneRandomizer.model_state_fields, "mat_texid")

    def _apply_appearance(self, model, instance, layout):
        super()._apply_appearance(model, instance, layout)
        for index, name in enumerate(instance.goal["textures"]):
            texture = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, f"s30c_balance_{name}")
            if texture < 0:
                raise ValueError(f"balance scene is missing texture {name!r}; regenerate its XML")
            material = self._material_id(model, f"s30c_balance_m{index}")
            model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture

    def _generate_instance(self, layout: Layout, seed: int, request: Any | None):
        if request is None:
            return layout.generate(seed)
        if not isinstance(request, dict) or set(request) != {"configuration"}:
            raise ValueError("balance reset request must contain exactly configuration")
        if not isinstance(request["configuration"], dict):
            raise ValueError("configuration must be a complete mapping, not null")
        return layout.generate(seed, configuration=request["configuration"])


class BarLengthRandomizer(GroupCRandomizer):
    """Build a Target Length, with scene variants that change the five bar lengths."""

    def _generate_instance(self, layout: BarLengthLayout, seed: int, request: Any) -> Any:
        if isinstance(request, dict) and "configuration" in request:
            if set(request) != {"configuration"}:
                raise ValueError("explicit bar request must contain only configuration")
            return layout.generate_explicit(request["configuration"], seed=seed)
        return super()._generate_instance(layout, seed, request)

    @staticmethod
    def scene_xml(seed: int) -> str:
        """Build a complete scene with scene variant ``seed``'s bar set."""

        return BarLengthLayout.variant(seed).build_scene_xml()

    def _layout_for(self, model: mujoco.MjModel) -> Layout:
        return self._layout.for_model(model)


class QuantityRandomizer(GroupCRandomizer):
    """Pick the Requested Quantity, with scene variants that resize the result region."""

    def _generate_instance(self, layout: QuantityLayout, seed: int, request: Any | None) -> Instance:
        if request is not None and not isinstance(request, dict):
            raise ValueError("quantity reset request must be an options object")
        return layout.generate(seed, options=request)

    @staticmethod
    def scene_xml(seed: int, options: dict[str, Any] | None = None) -> str:
        """Build a complete scene whose result region has scene variant ``seed``'s size."""

        layout = QuantityLayout.variant(seed)
        if options is not None:
            if not isinstance(options, dict):
                raise ValueError("quantity scene options must be an object")
            layout = QuantityLayout(
                (
                    options.get("half_x_mm", layout.result_half_mm[0]),
                    options.get("half_y_mm", layout.result_half_mm[1]),
                )
            )
            layout.generate(seed, options=options)
        return layout.build_scene_xml()

    def _layout_for(self, model: mujoco.MjModel) -> Layout:
        return self._layout.for_model(model)


class ArrayRandomizer(GroupCRandomizer):
    """Apply exact Multiplication Array options through the native reset boundary."""

    def _generate_instance(self, layout: Layout, seed: int, request: Any | None) -> Instance:
        if request is None:
            return layout.generate(seed)
        if not isinstance(request, dict) or set(request) != {"array_options"}:
            raise ValueError("array reset request must contain exactly array_options")
        if not isinstance(request["array_options"], dict):
            raise ValueError("array_options must be an object, not null")
        return layout.generate(seed, overrides=request["array_options"])


class OrderRandomizer(GroupCRandomizer):
    """Apply exact Multicolor Order configurations through the native reset boundary."""

    def _generate_instance(self, layout: Layout, seed: int, request: Any | None) -> Instance:
        if request is None:
            return layout.generate(seed)
        if not isinstance(request, dict) or set(request) != {"configuration"}:
            raise ValueError("order reset request must contain exactly configuration")
        if not isinstance(request["configuration"], dict):
            raise ValueError("order configuration must be an object, not null")
        return layout.generate(seed, configuration=request["configuration"])


class PairsRandomizer(GroupCRandomizer):
    """Apply exact Make Pairs options through the native reset boundary."""

    def _generate_instance(self, layout: Layout, seed: int, request: Any | None) -> Instance:
        if request is None:
            return layout.generate(seed)
        if not isinstance(request, dict) or set(request) != {"pairs_options"}:
            raise ValueError("Make Pairs reset request must contain exactly pairs_options")
        return layout.generate_explicit(seed, request["pairs_options"])


class SplitRandomizer(GroupCRandomizer):
    """Apply exact Split into Equal Groups keyword selections at native reset."""

    @staticmethod
    def _validate_request(request: Any) -> None:
        fields = {"count", "color", "area_dx", "supply_xy", "active_yaws"}
        if not isinstance(request, dict) or not set(request) <= fields:
            raise ValueError(f"split reset options must be a dictionary with only {sorted(fields)}")
        if any(value is None for value in request.values()):
            raise ValueError("split reset options cannot be null; omit a field to retain its seeded default")

    def _generate_instance(self, layout: Layout, seed: int, request: Any | None) -> Instance:
        if request is None:
            return layout.generate(seed)
        self._validate_request(request)
        return layout.generate(seed, **request)


class ColumnsRandomizer(GroupCRandomizer):
    """Generate native Difference in Counts resets from exact option overrides."""

    def _generate_instance(self, layout: Layout, seed: int, request: Any) -> Instance:
        return layout.generate(seed, overrides=request)


__all__ = [
    "ArrayRandomizer",
    "BalanceRandomizer",
    "BarLengthRandomizer",
    "ColumnsRandomizer",
    "DivideRandomizer",
    "GroupCRandomizer",
    "OrderRandomizer",
    "PairsRandomizer",
    "QuantityRandomizer",
    "SplitRandomizer",
]
