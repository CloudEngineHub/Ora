"""Optional task delivery lifecycle, independent of native simulator imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import mujoco

ObservationToken = tuple[int, int]


@runtime_checkable
class ObservationPhaseRuntime(Protocol):
    """Optional task capability for demonstrations paced by delivered observations."""

    def start_observation_phase(self, data: mujoco.MjData, *, paced: bool = True) -> None:
        """Start a demonstration, retaining each cue until it is acknowledged."""

    def observation_token(self, data: mujoco.MjData) -> ObservationToken | None:
        """Read an opaque delivery identity from the captured native state."""

    def acknowledge_observation(self, data: mujoco.MjData, token: ObservationToken) -> bool:
        """Acknowledge a selected capture on the physics owner; reject stale identities."""
