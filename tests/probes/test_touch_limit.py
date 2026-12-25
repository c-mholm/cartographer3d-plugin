"""Travel limits for touch moves on firmware that requires them."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, cast

import pytest

from cartographer.interfaces.configuration import Configuration, TouchModelConfiguration
from cartographer.interfaces.printer import Mcu, Position, Sample, TemperatureStatus, Toolhead, TouchSampleInfo
from cartographer.macros.axis_twist_compensation import AxisTwistCompensationMacro
from cartographer.macros.touch import TouchHomeMacro, TouchProbeMacro
from cartographer.macros.touch.calibrate import CalibrationTouchMode
from cartographer.probe.touch_mode import TouchMode, TouchModeConfiguration
from tests.mocks.params import MockParams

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
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    distance: Callable[[Sample], float | None] | None,
    z_offset: float = 0,
) -> TouchMode:
    model = TouchModelConfiguration(name="t", speed=2, threshold=1000, z_offset=z_offset)
    mode_config = replace(TouchModeConfiguration.from_config(config), models={"t": model})
    mode = TouchMode(mcu, toolhead, mode_config, scan_distance_fn=distance)
    mode.load_model("t")
    return mode


def test_time_limit_matches_planned_travel(
    start_touch: Mock, mcu: Mcu, toolhead: Toolhead, config: Configuration, params: MacroParams
) -> None:
    mode = make_mode(mcu, toolhead, config, lambda _s: 2.0)
    _ = mode.perform_probe(gcmd=params)
    # 2.0 mm to the bed + 0.5 mm limit at 2 mm/s, plus ramps (0.02 s) and margin (0.05 s)
    assert math.isclose(start_touch.call_args.kwargs["max_duration"], 1.32, abs_tol=1e-9)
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

    def __init__(self, mocker: MockerFixture, mcu: Mcu, toolhead: Toolhead, *, z: float, homed: bool) -> None:
        self.mcu = mcu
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

    def touch(self, endstop: TouchMode, *, speed: float, gcmd: MacroParams, min_z: float | None = None) -> float:
        """Guarded probing move: needs an armed limit, and the bed must be within it."""
        del gcmd
        _ = endstop.home_start(10.0)
        duration = cast("Mock", self.mcu.start_homing_touch).call_args.kwargs["max_duration"]
        assert min_z is not None
        assert self.z - self.bed <= duration * speed <= self.z - self.bed + 0.65
        assert self.bed - 0.55 <= min_z <= self.bed
        self.z = self.bed
        return self.bed


def make_home_macro(mode: TouchMode, toolhead: Toolhead) -> TouchHomeMacro:
    return TouchHomeMacro(mode, toolhead, home_position=(50, 50), lift_speed=5, travel_speed=50, random_radius=0)


def make_axis_mode(
    mcu: Mcu, toolhead: Toolhead, config: Configuration, axis: FakeZ, *, scale: float = 1.0, scan_range: float = 5.5
) -> TouchMode:
    """Scan model that sees the real distance (times `scale`) within `scan_range`."""

    def distance(_sample: Sample) -> float:
        real = axis.z - axis.bed
        return real * scale if real <= scan_range else math.inf

    return make_mode(mcu, toolhead, config, distance)


@pytest.mark.parametrize("homed", [False, True], ids=["forced_home", "stale_fake_home"])
@pytest.mark.parametrize("gap", [1.0, 2.0, 3.0, 20.0])
def test_touch_home_never_trusts_the_z_coordinate(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    homed: bool,
    gap: float,
) -> None:
    """Z can claim 240 mm with the bed right below, during calibration or after an aborted one."""
    axis = FakeZ(mocker, mcu, toolhead, z=240.0, homed=homed)
    axis.bed = 240.0 - gap
    macro = make_home_macro(make_axis_mode(mcu, toolhead, config, axis), toolhead)
    if gap > 5.5:
        with pytest.raises(RuntimeError, match="cannot see the bed"):
            macro.run(params)
        start_touch.assert_not_called()
        assert axis.descents == []
    else:
        macro.run(params)
        assert start_touch.call_count >= 3
        # Plain moves never go closer than touch height, FakeZ checks the guarded ones
        assert all(end - axis.bed >= 2.99 for _, end in axis.descents)


def test_scan_model_that_does_not_match_the_coil_is_refused(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
) -> None:
    axis = FakeZ(mocker, mcu, toolhead, z=2.5, homed=True)
    mode = make_axis_mode(mcu, toolhead, config, axis, scale=2.0)
    with pytest.raises(RuntimeError, match="Recalibrate scan"):
        _ = mode.perform_probe(gcmd=params)
    start_touch.assert_not_called()
    assert axis.z >= 1.5


@pytest.mark.parametrize("overtravel", [float("nan"), float("inf"), -5.0, 50.0])
def test_invalid_overtravel_is_refused(
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    overtravel: float,
) -> None:
    mode = make_mode(mcu, toolhead, config, lambda _s: 2.0)
    mode._config = replace(mode._config, max_overtravel=overtravel)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RuntimeError, match="invalid travel limit"):
        _ = mode.perform_probe(gcmd=params)
    start_touch.assert_not_called()


@pytest.mark.parametrize("answered", [True, False])
def test_failed_touch_releases_the_nozzle_only_when_position_is_known(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    answered: bool,
) -> None:
    del start_touch
    axis = FakeZ(mocker, mcu, toolhead, z=2.0, homed=True)
    info = TouchSampleInfo(triggered=False, fault=True, onset_ofs16=0, noise=1, slope=1)
    mcu.get_last_touch_info = mocker.Mock(return_value=info if answered else None)

    def failed_touch(endstop: TouchMode, **_kwargs: object) -> float:
        _ = endstop.home_start(10.0)
        axis.z = -0.4
        msg = "Touch aborted by the firmware time limit"
        raise RuntimeError(msg)

    toolhead.z_probing_move = mocker.Mock(side_effect=failed_touch)
    mode = make_axis_mode(mcu, toolhead, config, axis)
    with pytest.raises(RuntimeError, match="time limit"):
        _ = mode.perform_probe(gcmd=params)
    assert math.isclose(axis.z, 1.6 if answered else -0.4)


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
    assert all(math.isclose(call.kwargs["max_duration"], 1.32) for call in start_touch.call_args_list)
    probing = cast("Mock", toolhead.z_probing_move)
    assert all(math.isclose(call.kwargs["min_z"], -0.5) for call in probing.call_args_list)


def test_refused_attempt_does_not_lift_on_an_old_result(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
) -> None:
    axis = FakeZ(mocker, mcu, toolhead, z=2.0, homed=True)
    mcu.get_last_touch_info = mocker.Mock(
        return_value=TouchSampleInfo(triggered=True, fault=False, onset_ofs16=0, noise=1, slope=1)
    )
    mode = make_axis_mode(mcu, toolhead, config, axis)
    _ = mode.perform_probe(gcmd=params)
    before = axis.z, start_touch.call_count
    toolhead.get_z_limits = mocker.Mock(return_value=(1.0, 350.0))
    with pytest.raises(RuntimeError, match="max_z_accel"):
        _ = mode.perform_probe(gcmd=params)
    assert (axis.z, start_touch.call_count) == before
    # Nor when the touch move could not be started
    toolhead.get_z_limits = mocker.Mock(return_value=(15.0, 350.0))
    start_touch.side_effect = RuntimeError("send failed")
    with pytest.raises(RuntimeError, match="send failed"):
        _ = mode.perform_probe(gcmd=params)
    assert axis.z == before[0]


@pytest.mark.parametrize("with_model", [True, False])
def test_single_touch_makes_one_contact_and_keeps_nothing(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    with_model: bool,
) -> None:
    axis = FakeZ(mocker, mcu, toolhead, z=3.0, homed=True)
    mode = make_axis_mode(mcu, toolhead, config, axis)
    macro = TouchProbeMacro(mode, toolhead, max_samples=10)
    single = MockParams()
    single.params = {"SINGLE": "1", "THRESHOLD": "700"}
    calibrated = mode.get_model() if with_model else None
    if not with_model:
        mode._loaded_model = None  # pyright: ignore[reportPrivateUsage]
    macro.run(single)
    start_touch.assert_called_once()
    assert start_touch.call_args.args[1] == 700
    assert start_touch.call_args.kwargs["max_duration"] is not None
    assert mode.has_model() == with_model
    if with_model:
        assert mode.get_model() is calibrated
    assert mode.last_z_result is None
    assert macro.last_trigger_position is None
    assert axis.z == 2.0


def test_axis_twist_never_moves_down_to_reach_move_height(
    mocker: MockerFixture, mcu: Mcu, toolhead: Toolhead, config: Configuration
) -> None:
    """The coordinate may claim 240 mm, so going to an absolute 5 mm could hit the bed."""
    axis = FakeZ(mocker, mcu, toolhead, z=240.0, homed=True)
    macro = AxisTwistCompensationMacro(mocker.Mock(), toolhead, mocker.Mock(move_height=5.0, speed=50.0), config)
    macro._move_nozzle_to("x", 50.0, 50.0)  # pyright: ignore[reportPrivateUsage]
    assert axis.descents == []
    axis.z = 2.0
    macro._move_nozzle_to("x", 50.0, 50.0)  # pyright: ignore[reportPrivateUsage]
    assert axis.z == 5.0


@pytest.mark.parametrize("z_offset", [-0.05, 0.0, 0.025, 0.1])
def test_z_offset_does_not_change_travel_or_time_limit(
    mocker: MockerFixture,
    start_touch: Mock,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    z_offset: float,
) -> None:
    probing = mocker.spy(toolhead, "z_probing_move")
    mode = make_mode(mcu, toolhead, config, lambda _s: 2.0, z_offset)
    assert mode.perform_probe(gcmd=params) == pytest.approx(-z_offset)
    assert all(math.isclose(call.kwargs["min_z"], -0.5) for call in probing.call_args_list)
    assert math.isclose(start_touch.call_args.kwargs["max_duration"], 1.32, abs_tol=1e-9)


@pytest.mark.parametrize(("z_offset", "min_z"), [(-0.05, None), (0.0, None), (0.025, -2.475)])
def test_positive_offset_does_not_lower_the_floor_on_old_firmware(
    mocker: MockerFixture,
    mcu: Mcu,
    toolhead: Toolhead,
    config: Configuration,
    params: MacroParams,
    z_offset: float,
    min_z: float | None,
) -> None:
    toolhead.get_axis_limits = mocker.Mock(return_value=(-2.5, 250.0))
    toolhead.get_position = mocker.Mock(return_value=Position(50, 50, 2.0))
    probing = mocker.Mock(return_value=0.0)
    toolhead.z_probing_move = probing
    mode = make_mode(mcu, toolhead, config, None, z_offset)
    _ = mode.perform_probe(gcmd=params)
    assert all(
        call.kwargs.get("min_z") == (None if min_z is None else pytest.approx(min_z)) for call in probing.call_args_list
    )


def test_probe_after_home_does_not_see_the_offset(
    mocker: MockerFixture, start_touch: Mock, mcu: Mcu, toolhead: Toolhead, config: Configuration, params: MacroParams
) -> None:
    """Touch home puts contact at the offset, so a later touch on the same spot must read 0."""
    mode = make_mode(mcu, toolhead, config, lambda _s: 2.0, 0.025)
    set_z = mocker.patch.object(toolhead, "set_z_position")
    TouchHomeMacro(mode, toolhead, home_position=(50, 50), lift_speed=5, travel_speed=50, random_radius=0).run(params)
    # Contact at 0.0 in the old frame, toolhead at 2.0: the shift is +0.025
    assert set_z.call_args.args[0] == pytest.approx(2.025)

    def contact(endstop: TouchMode, **_kwargs: object) -> float:
        _ = endstop.home_start(10.0)
        return 0.025

    toolhead.z_probing_move = mocker.Mock(side_effect=contact)
    assert mode.perform_probe(gcmd=params) == pytest.approx(0.0)
    start_touch.assert_called()
