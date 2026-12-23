"""Travel limits for touch moves on firmware that requires them."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, cast

import pytest

from cartographer.interfaces.configuration import Configuration, TouchModelConfiguration
from cartographer.interfaces.printer import Mcu, Position, Sample, TemperatureStatus, Toolhead
from cartographer.macros.touch import TouchHomeMacro
from cartographer.macros.touch.calibrate import CalibrationTouchMode
from cartographer.probe.touch_mode import TouchMode, TouchModeConfiguration

if TYPE_CHECKING:
    from unittest.mock import Mock

    from pytest_mock import MockerFixture

    from cartographer.interfaces.printer import MacroParams


@pytest.fixture
def start_touch(mocker: MockerFixture, mcu: Mcu, toolhead: Toolhead) -> Mock:
    """Make probing moves call home_start, as Klipper does, and return the mocked MCU call."""
    mcu.requires_touch_limit = mocker.Mock(return_value=True)

    def collect_samples(min_time: float, count: int, *, timeout: float) -> list[Sample]:
        del timeout
        return [
            Sample(frequency=3e6, time=min_time + i, position=None, temperature=40.0, raw_count=1) for i in range(count)
        ]

    mcu.collect_samples = mocker.Mock(side_effect=collect_samples)
    mcu.start_homing_touch = mocker.Mock()
    toolhead.get_axis_limits = mocker.Mock(return_value=(-2.5, 250.0))
    toolhead.get_position = mocker.Mock(return_value=Position(50, 50, 2.0))
    toolhead.get_extruder_temperature = mocker.Mock(return_value=TemperatureStatus(150, 150))

    def probing_move(endstop: TouchMode, **_kwargs: object) -> float:
        _ = endstop.home_start(10.0)
        return 0.0

    toolhead.z_probing_move = mocker.Mock(side_effect=probing_move)
    return mcu.start_homing_touch


def make_mode(
    mcu: Mcu, toolhead: Toolhead, config: Configuration, distance: Callable[[Sample], float | None] | None
) -> TouchMode:
    model = TouchModelConfiguration(name="t", speed=2, threshold=1000, z_offset=0)
    mode_config = replace(TouchModeConfiguration.from_config(config), models={"t": model})
    mode = TouchMode(mcu, toolhead, mode_config, scan_distance_fn=distance)
    mode.load_model("t")
    return mode


def test_time_limit_matches_planned_travel(
    start_touch: Mock, mcu: Mcu, toolhead: Toolhead, config: Configuration, params: MacroParams
) -> None:
    mode = make_mode(mcu, toolhead, config, lambda _s: 2.0)
    _ = mode.perform_probe(gcmd=params)
    # 2.0 mm to the bed + 0.5 mm limit at 2 mm/s, plus ramps (0.02 s) and margin (0.02 s)
    assert math.isclose(start_touch.call_args.kwargs["max_duration"], 1.29, abs_tol=1e-9)
    # The limit is cleared afterwards, so a stray touch move cannot reuse it
    _ = mode.home_start(10.0)
    assert start_touch.call_args.kwargs["max_duration"] is None


@pytest.mark.parametrize("distance", [None, float("inf"), float("-inf"), float("nan"), -0.1])
def test_refuses_without_usable_scan_distance(
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    distance: float | None,
) -> None:
    mode = make_mode(mcu, toolhead, config, lambda _s: distance)
    with pytest.raises(RuntimeError, match="Touch refused"):
        _ = mode.perform_probe(gcmd=params)
    start_touch.assert_not_called()


def test_refuses_when_no_fresh_samples_arrive(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
) -> None:
    mcu.collect_samples = mocker.Mock(side_effect=RuntimeError("No valid Cartographer samples"))
    # A cached reading must never be used instead
    mcu.get_last_sample = mocker.Mock(
        return_value=Sample(frequency=3e6, time=1e9, position=None, temperature=40.0, raw_count=1)
    )
    mode = make_mode(mcu, toolhead, config, lambda _s: 2.0)
    with pytest.raises(RuntimeError, match="No valid Cartographer samples"):
        _ = mode.perform_probe(gcmd=params)
    start_touch.assert_not_called()


def test_refuses_unstable_scan_distance(
    start_touch: Mock, mcu: Mcu, toolhead: Toolhead, config: Configuration, params: MacroParams
) -> None:
    readings = iter([2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 2.0, 2.0])
    mode = make_mode(mcu, toolhead, config, lambda _s: next(readings))
    with pytest.raises(RuntimeError, match="unstable"):
        _ = mode.perform_probe(gcmd=params)
    start_touch.assert_not_called()


@pytest.mark.parametrize("limits", [(15.0, 50.0), (1.5, 350.0)])
def test_refuses_slower_z_axis_than_assumed(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    limits: tuple[float, float],
) -> None:
    toolhead.get_z_limits = mocker.Mock(return_value=limits)
    mode = make_mode(mcu, toolhead, config, lambda _s: 2.0)
    with pytest.raises(RuntimeError, match="max_z_accel"):
        _ = mode.perform_probe(gcmd=params)
    start_touch.assert_not_called()


class FakeZ:
    """Tracks the commanded Z so that any descent is visible."""

    def __init__(self, mocker: MockerFixture, toolhead: Toolhead, *, z: float, homed: bool) -> None:
        self.z = z
        self.homed = homed
        self.bed = 0.0
        self.descents: list[tuple[float, float]] = []
        toolhead.is_homed = mocker.Mock(side_effect=self.is_homed)
        toolhead.z_probing_move = mocker.Mock(side_effect=self.touch)
        toolhead.get_position = mocker.Mock(side_effect=lambda: Position(50, 50, self.z))
        toolhead.move = mocker.Mock(side_effect=self.move)
        toolhead.set_z_position = mocker.Mock(side_effect=self.set_z)
        toolhead.clear_z_homing_state = mocker.Mock(side_effect=self.clear)

    def is_homed(self, axis: str) -> bool:
        return axis != "z" or self.homed

    def move(self, *, x: float | None = None, y: float | None = None, z: float | None = None, speed: float) -> None:
        del x, y, speed
        if z is None:
            return
        if z < self.z:
            self.descents.append((self.z, z))
        self.z = z

    def set_z(self, z: float) -> None:
        self.z = z
        self.homed = True

    def clear(self) -> None:
        self.homed = False

    def touch(self, *_args: object, **_kwargs: object) -> float:
        """Guarded probing move that stops on the bed."""
        self.z = self.bed
        return self.bed


def make_home_macro(mode: TouchMode, toolhead: Toolhead) -> TouchHomeMacro:
    return TouchHomeMacro(mode, toolhead, home_position=(50, 50), lift_speed=5, travel_speed=50, random_radius=0)


@pytest.mark.parametrize("distance", [2.0, float("inf")])
def test_touch_home_never_descends_unguarded_when_z_is_unhomed(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    distance: float,
) -> None:
    """force_home_z() claims Z=240 whatever the real height is, so no plain move may go down."""
    axis = FakeZ(mocker, toolhead, z=0.0, homed=False)
    # 250 mm axis: forced to 240, hopped to 242, with the bed really 2 mm away
    axis.bed = 240.0
    mode = make_mode(mcu, toolhead, config, lambda _s: distance if math.isinf(distance) else axis.z - axis.bed)
    macro = make_home_macro(mode, toolhead)
    probing = cast("Mock", toolhead.z_probing_move)
    if math.isinf(distance):
        with pytest.raises(RuntimeError, match="Touch refused"):
            macro.run(params)
        probing.assert_not_called()
    else:
        macro.run(params)
        assert probing.call_count >= 3
        assert all(call.kwargs["min_z"] == 239.5 for call in probing.call_args_list)
    assert axis.descents == []
    del start_touch


def test_touch_home_lowers_into_scan_range_when_z_is_homed(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
) -> None:
    del start_touch
    axis = FakeZ(mocker, toolhead, z=10.0, homed=True)
    mode = make_mode(mcu, toolhead, config, lambda _s: axis.z - axis.bed if axis.z < 5 else float("inf"))
    make_home_macro(mode, toolhead).run(params)
    assert axis.descents[0] == (12.0, 3.0)


def test_calibration_is_limited_and_never_moves_on_a_fake_home(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
) -> None:
    """Calibration may run with a forced Z home, so it must not do absolute approach moves."""
    toolhead.get_position = mocker.Mock(return_value=Position(50, 50, 240.0))
    move = mocker.spy(toolhead, "move")
    mode = CalibrationTouchMode(
        mcu,
        toolhead,
        TouchModeConfiguration.from_config(config),
        threshold=1000,
        speed=2,
        scan_distance_fn=lambda _s: float("inf"),
    )
    with pytest.raises(RuntimeError, match="Touch refused"):
        _ = mode.collect_samples(1000, 1, gcmd=params)
    move.assert_not_called()
    start_touch.assert_not_called()


def test_calibration_uses_the_limit(
    start_touch: Mock, mcu: Mcu, toolhead: Toolhead, config: Configuration, params: MacroParams
) -> None:
    mode = CalibrationTouchMode(
        mcu,
        toolhead,
        TouchModeConfiguration.from_config(config),
        threshold=1000,
        speed=2,
        scan_distance_fn=lambda _s: 2.0,
    )
    _ = mode.collect_samples(1000, 1, gcmd=params)
    _ = mode.perform_touch_probe(gcmd=params)
    assert start_touch.call_count > 1
    assert all(math.isclose(call.kwargs["max_duration"], 1.29) for call in start_touch.call_args_list)
    probing = cast("Mock", toolhead.z_probing_move)
    assert all(math.isclose(call.kwargs["min_z"], -0.5) for call in probing.call_args_list)
