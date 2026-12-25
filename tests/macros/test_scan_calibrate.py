from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from cartographer.interfaces.printer import Position
from cartographer.macros.scan_calibrate import ScanCalibrateMacro
from tests.mocks.params import MockParams

if TYPE_CHECKING:
    from unittest.mock import Mock

    from pytest_mock import MockerFixture

    from cartographer.interfaces.configuration import Configuration
    from cartographer.interfaces.printer import Toolhead
    from cartographer.probe.probe import Probe


def test_touch_calibration_preserves_command(
    mocker: MockerFixture, probe: Probe, toolhead: Toolhead, config: Configuration
) -> None:
    params = MockParams()
    params.params["METHOD"] = "touch"
    probe.touch.perform_probe = mocker.Mock(return_value=0.5)
    probe.touch.get_model = mocker.Mock(return_value=mocker.Mock(z_offset=0.0))
    macro = ScanCalibrateMacro(probe, toolhead, config)
    calibrate = mocker.patch.object(macro, "_calibrate")

    macro.run(params)

    probe.touch.perform_probe.assert_called_once_with(gcmd=params)
    assert probe.touch.perform_probe.call_args.kwargs["gcmd"] is params
    calibrate.assert_called_once_with("default")


@pytest.mark.parametrize("position", [Position(1, 2, 3), None])
def test_manual_calibration_forwards_initiating_command_and_accepts_completion(
    mocker: MockerFixture, probe: Probe, toolhead: Toolhead, config: Configuration, position: Position | None
) -> None:
    params = MockParams()
    params.params["MODEL"] = "Custom"
    completing = MockParams()
    manual_probe = cast("Mock", toolhead.manual_probe)
    clear_homing = cast("Mock", toolhead.clear_z_homing_state)
    set_z = cast("Mock", toolhead.set_z_position)
    macro = ScanCalibrateMacro(probe, toolhead, config)
    calibrate = mocker.patch.object(macro, "_calibrate")

    macro.run(params)

    manual_probe.assert_called_once()
    assert manual_probe.call_args.kwargs["gcmd"] is params
    calibrate.assert_not_called()
    set_z.assert_called_once_with(z=90)
    manual_probe.call_args.args[0](position, completing)
    if position is None:
        clear_homing.assert_called_once_with()
        calibrate.assert_not_called()
    else:
        clear_homing.assert_not_called()
        assert set_z.call_args.args == (0.1,)
        calibrate.assert_called_once_with("custom")


@pytest.mark.parametrize(
    ("z_offset", "expected_z"),
    # The touch result is contact - z_offset. Contact is at z=1.0 and the toolhead at z=3.0.
    [(0.0, 2.0), (0.025, 2.0), (0.1, 2.0), (-0.05, 1.95)],
)
def test_touch_calibration_never_puts_zero_below_contact(
    mocker: MockerFixture,
    toolhead: Toolhead,
    config: Configuration,
    probe: Probe,
    z_offset: float,
    expected_z: float,
) -> None:
    params = MockParams()
    params.params["METHOD"] = "touch"
    toolhead.get_position = lambda: Position(10, 10, 3.0)
    probe.touch.perform_probe = mocker.Mock(return_value=1.0 - z_offset)
    probe.touch.get_model = mocker.Mock(return_value=mocker.Mock(z_offset=z_offset))
    macro = ScanCalibrateMacro(probe, toolhead, config)
    mocker.patch.object(macro, "_calibrate")
    set_z = mocker.patch.object(toolhead, "set_z_position")

    macro.run(params)

    set_z.assert_called_once_with(pytest.approx(expected_z))
