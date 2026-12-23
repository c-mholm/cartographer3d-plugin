from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@pytest.mark.parametrize(
    ("toolhead", "kinematics", "expected"),
    [
        ({"max_velocity": 300.0}, {"max_z_velocity": 15.0, "max_z_accel": 350.0}, (15.0, 350.0)),
        # Lowered at runtime with SET_VELOCITY_LIMIT
        ({"max_velocity": 1.0}, {"max_z_velocity": 15.0, "max_z_accel": 350.0}, (1.0, 350.0)),
        # Unknown limits must not look like high ones
        ({"max_velocity": 300.0}, {}, (0.0, 0.0)),
        ({}, {"max_z_velocity": 15.0, "max_z_accel": 350.0}, (0.0, 350.0)),
    ],
)
def test_effective_z_limits(
    mocker: MockerFixture,
    toolhead: dict[str, float],
    kinematics: dict[str, float],
    expected: tuple[float, float],
) -> None:
    _ = mocker.patch.dict("sys.modules", {"extras.homing": mocker.Mock(), "extras.manual_probe": mocker.Mock()})
    from cartographer.adapters.klipper_like.toolhead import KlipperLikeToolhead

    fake = mocker.Mock()
    fake.toolhead = SimpleNamespace(**toolhead, get_kinematics=lambda: SimpleNamespace(**kinematics))
    assert KlipperLikeToolhead.get_z_limits(fake) == expected
