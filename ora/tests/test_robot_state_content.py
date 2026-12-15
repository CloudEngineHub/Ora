"""Unit tests for the RobotStateContent contract on BaseObservation.

Covers the new message-item state contract: from_vla_prompt's construction
branches (state bound / state deferred / no state), the robot_state() accessor,
and its single-item invariant.
"""

import pytest
import torch

from ora.data.types import (
    BaseObservation,
    Message,
    RobotActionContent,
    RobotStateContent,
    TextContent,
)

pytestmark = pytest.mark.cpu

_STATS = {"q01": [0.0] * 7, "q99": [1.0] * 7}


class TestFromVlaPromptState:
    def test_proprios_and_stats_bind_a_state_item(self):
        obs = BaseObservation.from_vla_prompt(images=[], prompt="do it", proprios=torch.randn(7), state_stats=_STATS)
        rs = obs.robot_state()
        assert rs is not None
        assert "stats" in rs
        assert rs["stats"] is _STATS
        assert rs["state"].shape == (7,)

    def test_proprios_without_stats_defers_binding(self):
        # The inference wire path builds the item without stats; AdapterPolicy
        # binds them later. The item exists but carries no "stats" key yet.
        obs = BaseObservation.from_vla_prompt(images=[], prompt="do it", proprios=torch.randn(7))
        rs = obs.robot_state()
        assert rs is not None
        assert "stats" not in rs

    def test_no_proprios_means_no_state_item(self):
        obs = BaseObservation.from_vla_prompt(images=[], prompt="do it")
        assert obs.robot_state() is None


class TestRobotStateAccessor:
    def test_returns_none_when_absent(self):
        obs = BaseObservation(
            kind="vlm", messages=[Message(role="user", content=[TextContent(type="text", text="hi")])]
        )
        assert obs.robot_state() is None

    def test_raises_on_more_than_one_state_item(self):
        # A well-formed sample carries at most one state item; two is a
        # construction bug and must surface loudly rather than pick one.
        msg = Message(
            role="user",
            content=[
                RobotStateContent(type="robot_state", state=torch.zeros(7), stats=_STATS),
                RobotStateContent(type="robot_state", state=torch.ones(7), stats=_STATS),
            ],
        )
        obs = BaseObservation(kind="vla", messages=[msg])
        with pytest.raises(ValueError, match="at most one"):
            obs.robot_state()


class TestRobotActionContent:
    """RobotActionContent is a message-content item mirroring RobotStateContent.

    It can appear more than once (past-action in the user turn, future-action in
    the assistant turn), so there is no single-item accessor — these tests pin
    the item's shape as a valid Content member.
    """

    def test_lives_in_message_content(self):
        past = RobotActionContent(
            type="robot_action",
            actions=torch.zeros(4, 7),
            action_mask=torch.ones(4, 7, dtype=torch.bool),
            stats=_STATS,
        )
        future = RobotActionContent(
            type="robot_action",
            actions=torch.ones(8, 7),
            action_mask=torch.ones(8, 7, dtype=torch.bool),
            stats=_STATS,
        )
        obs = BaseObservation(
            kind="vla",
            messages=[
                Message(role="user", content=[TextContent(type="text", text="do it"), past]),
                Message(role="assistant", content=[future]),
            ],
        )
        items = [p for m in obs.messages for p in m["content"] if p["type"] == "robot_action"]
        assert len(items) == 2
        assert items[0]["actions"].shape == (4, 7)
        assert items[1]["actions"].shape == (8, 7)

    def test_stats_is_optional(self):
        # Mirrors RobotStateContent: stats may be bound later (NotRequired).
        item = RobotActionContent(
            type="robot_action",
            actions=torch.zeros(4, 7),
            action_mask=torch.ones(4, 7, dtype=torch.bool),
        )
        assert "stats" not in item
