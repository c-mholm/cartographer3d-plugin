from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import override

from cartographer.interfaces.configuration import (
    TouchModelConfiguration,
)
from cartographer.interfaces.printer import (
    Endstop,
    HomingState,
    Mcu,
    Position,
    ProbeMode,
    Toolhead,
)
from cartographer.probe.touch_model import TouchModelSelectorMixin

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from cartographer.interfaces.configuration import (
        Configuration,
    )
    from cartographer.interfaces.printer import MacroParams, Sample

logger = logging.getLogger(__name__)


TOUCH_ACCEL = 100
MAX_TOUCH_TEMPERATURE_EPSILON = 2
_TOUCH_DECEL_MARGIN_MM = 0.02
# Distance to the bed to start a touch from, and how to get there from further away
_TOUCH_HEIGHT_MM = 3.0
_APPROACH_STEP_MM = 1.0
_MAX_OVERTRAVEL_MM = 2.0
# Slack on the firmware time limit, for homing start delay and scheduling
_TOUCH_TIME_MARGIN_S = 0.05
# Fresh samples used to locate the bed before a touch, and how well they must agree
_BED_SAMPLES = 8
_BED_SAMPLES_TIMEOUT_S = 3.0
_BED_SAMPLES_MAX_RANGE_MM = 0.1


@dataclass(frozen=True)
class TouchModeConfiguration:
    samples: int
    max_samples: int
    max_noisy_samples: int

    x_offset: float
    y_offset: float
    mesh_min: tuple[float, float]
    mesh_max: tuple[float, float]
    max_touch_temperature: int
    lift_speed: float

    retract_distance: float
    models: dict[str, TouchModelConfiguration]
    sample_range: float
    max_overtravel: float

    @staticmethod
    def from_config(config: Configuration) -> TouchModeConfiguration:
        return TouchModeConfiguration(
            samples=config.touch.samples,
            max_samples=config.touch.max_samples,
            max_noisy_samples=config.touch.max_noisy_samples,
            models=config.touch.models,
            x_offset=config.general.x_offset,
            y_offset=config.general.y_offset,
            mesh_min=config.bed_mesh.mesh_min,
            mesh_max=config.bed_mesh.mesh_max,
            max_touch_temperature=config.touch.max_touch_temperature,
            lift_speed=config.general.lift_speed,
            retract_distance=config.touch.retract_distance,
            sample_range=config.touch.sample_range,
            max_overtravel=config.touch.max_overtravel,
        )


class TouchError(RuntimeError):
    pass


def run_probe_sequence(
    probe_fn: Callable[[], float],
    *,
    samples: int,
    max_samples: int,
    max_window: int,
    sample_range: float,
) -> float:
    """
    Collect touch samples and find a consistent subset.

    Uses a sliding window of the most recent max_window samples
    to prevent cherry-picking good samples from across a noisy
    sequence. Exits early as soon as a valid subset is found.
    """
    collected: list[float] = []

    logger.debug(
        "Starting touch sequence for %d samples within %d touches (window=%d)...",
        samples,
        max_samples,
        max_window,
    )

    for i in range(max_samples):
        trigger_pos = probe_fn()
        collected.append(trigger_pos)
        logger.debug("Touch %d: %.4f", i + 1, trigger_pos)

        if len(collected) < samples:
            continue

        window = collected[-max_window:]
        best = find_best_subset(window, samples)
        if best is None:
            continue

        best_range = compute_range(best)
        if best_range > sample_range:
            continue

        median = float(np.median(best))

        logger.debug(
            "Acceptable samples found: (%s)\nrange %.4f (limit %.4f), min %.4f, max %.4f,\nmean %.4f, median %.4f",
            ", ".join(f"{s:.4f}" for s in best),
            best_range,
            sample_range,
            min(best),
            max(best),
            float(np.mean(best)),
            median,
        )

        return median

    msg = (
        f"Unable to find {samples:d} samples within "
        f"{sample_range:.3f}mm in a window of {max_window:d} "
        f"after {max_samples:d} touches"
    )
    raise TouchError(msg)


@dataclass(frozen=True)
class TouchBoundaries:
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    def is_within(self, *, x: float, y: float) -> bool:
        epsilon = 0.01
        in_x_bounds = (self.min_x - epsilon) <= x <= (self.max_x + epsilon)
        in_y_bounds = (self.min_y - epsilon) <= y <= (self.max_y + epsilon)
        return in_x_bounds and in_y_bounds

    @staticmethod
    def from_config(config: TouchModeConfiguration) -> TouchBoundaries:
        mesh_min_x, mesh_min_y = config.mesh_min
        mesh_max_x, mesh_max_y = config.mesh_max
        x_offset = config.x_offset
        y_offset = config.y_offset

        min_x = mesh_min_x - min(x_offset, 0)
        min_y = mesh_min_y - min(y_offset, 0)
        max_x = mesh_max_x - max(x_offset, 0)
        max_y = mesh_max_y - max(y_offset, 0)

        return TouchBoundaries(
            min_x=min_x,
            max_x=max_x,
            min_y=min_y,
            max_y=max_y,
        )


def compute_range(samples: Sequence[float]) -> float:
    """Compute the range (max - min) of samples."""
    if len(samples) < 2:
        return float("inf")
    return max(samples) - min(samples)


def find_best_subset(
    samples: Sequence[float],
    size: int,
) -> Sequence[float] | None:
    """Find the subset of samples with the smallest range."""
    result = heapq.nsmallest(
        1,
        combinations(samples, size),
        key=compute_range,
    )
    return result[0] if result else None


class TouchMode(TouchModelSelectorMixin, ProbeMode, Endstop):
    """Implementation for Survey Touch."""

    @property
    @override
    def offset(self) -> Position:
        return Position(0.0, 0.0, 0.0)

    @property
    @override
    def is_ready(self) -> bool:
        return self.has_model()

    @property
    @override
    def last_homing_time(self) -> float:
        return self._last_homing_time

    def __init__(
        self,
        mcu: Mcu,
        toolhead: Toolhead,
        config: TouchModeConfiguration,
        *,
        scan_distance_fn: Callable[[Sample], float | None] | None = None,
    ) -> None:
        super().__init__(config.models)
        self._last_homing_time: float = 0.0
        self._toolhead: Toolhead = toolhead
        self._mcu: Mcu = mcu
        self._config: TouchModeConfiguration = config
        self._scan_distance_fn: Callable[[Sample], float | None] | None = scan_distance_fn

        self.boundaries: TouchBoundaries = TouchBoundaries.from_config(config)
        self.last_z_result: float | None = None
        # Time limit for the touch move in progress, None outside of one
        self._max_duration: float | None = None
        # Whether the current attempt got as far as starting the touch move
        self._touch_started: bool = False

    @override
    def get_status(self, eventtime: float) -> dict[str, object]:
        return {
            "current_model": (self.get_model().name if self.has_model() else "none"),
            "models": ", ".join(self._config.models.keys()),
            "last_z_result": round(self.last_z_result, 6) if self.last_z_result is not None else None,
        }

    @override
    def perform_probe(self, max_samples: int | None = None, *, gcmd: MacroParams, speed: float | None = None) -> float:
        del speed  # touch always runs at the model's speed: its threshold was calibrated there
        if not self._toolhead.is_homed("z"):
            msg = "Z axis must be homed before probing"
            raise RuntimeError(msg)

        model = self.get_model()
        effective_samples = model.samples
        effective_max = max_samples if max_samples is not None else self._config.max_samples
        if effective_max < effective_samples:
            msg = (
                f"max_samples ({effective_max}) must be >= the effective samples ({effective_samples}) "
                f"required by the current model"
            )
            raise RuntimeError(msg)

        if self._toolhead.get_position().z < self._config.retract_distance:
            self._toolhead.move(z=self._config.retract_distance, speed=self._config.lift_speed)
        self._toolhead.wait_moves()
        self.last_z_result = self._run_probe(max_samples=max_samples, gcmd=gcmd)
        return self.last_z_result

    def perform_single_touch(self, threshold: int, *, gcmd: MacroParams) -> float:
        """
        Touch exactly once, with every check of a normal touch, and keep no result.

        Uses its own model, so it works before the first touch calibration.
        """
        if not self._toolhead.is_homed("z"):
            msg = "Z axis must be homed before probing"
            raise RuntimeError(msg)
        previous = self._loaded_model
        self._loaded_model = self._create_model(
            TouchModelConfiguration(name="single", speed=2.0, z_offset=0, threshold=threshold)
        )
        try:
            return self._perform_single_probe(gcmd=gcmd)
        finally:
            self._loaded_model = previous

    def _run_probe(self, max_samples: int | None = None, *, gcmd: MacroParams) -> float:
        model = self.get_model()
        samples = model.samples
        sample_range = model.sample_range
        effective_max = max_samples if max_samples is not None else self._config.max_samples
        max_window = samples + self._config.max_noisy_samples
        return run_probe_sequence(
            lambda: self._perform_single_probe(gcmd=gcmd),
            samples=samples,
            max_samples=effective_max,
            max_window=max_window,
            sample_range=sample_range,
        )

    def _perform_single_probe(self, *, gcmd: MacroParams) -> float:
        model = self.get_model()
        if self._toolhead.get_position().z < self._config.retract_distance:
            self._toolhead.move(z=self._config.retract_distance, speed=self._config.lift_speed)
        self._toolhead.wait_moves()

        max_accel = self._toolhead.get_max_accel()
        self._toolhead.set_max_accel(TOUCH_ACCEL, gcmd=gcmd)
        axis_min = 0.0
        z_min = 0.0
        target_z = 0.0
        self._touch_started = False

        try:
            axis_min, _ = self._toolhead.get_axis_limits("z")
            # A positive offset puts Z0 below the contact point. Keep the lowest position where it was.
            z_min = axis_min + max(0.0, model.z_offset)
            if self._mcu.requires_touch_limit():
                self._verify_motion_profile(model.speed)
                self._verify_touch_position()
                travel = self._limited_travel(self._lower_to_touch_height())
                target_z = max(z_min, self._toolhead.get_position().z - travel)
                self._max_duration = travel / model.speed + model.speed / TOUCH_ACCEL + _TOUCH_TIME_MARGIN_S
            else:
                # Wait for a single new sample
                # This seems to help avoid triggering prior to move
                time = self._toolhead.get_last_move_time()
                with self._mcu.start_session(lambda sample: sample.time >= time):
                    pass
                target_z = self._compute_probe_target_z(z_min=z_min, min_sample_time=time)

            if target_z > axis_min:
                trigger_pos = self._toolhead.z_probing_move(self, speed=model.speed, gcmd=gcmd, min_z=target_z)
            else:
                trigger_pos = self._toolhead.z_probing_move(self, speed=model.speed, gcmd=gcmd)
        except RuntimeError as e:
            self._lift_after_failed_touch()
            if target_z > z_min and "No trigger" in str(e):
                msg = (
                    f"{e} (stopped at scan-estimated Z travel limit {target_z:.3f}mm; "
                    "recalibrate scan model if bed or nozzle height changed)"
                )
                raise RuntimeError(msg) from e
            raise
        finally:
            self._max_duration = None
            self._toolhead.set_max_accel(max_accel, gcmd=gcmd)

        info = self._mcu.get_last_touch_info()
        if info is not None and info.triggered:
            logger.debug(
                "Touch telemetry: slope=%d noise=%d snr=%.1f onset_ofs16=%d",
                info.slope,
                info.noise,
                info.snr,
                info.onset_ofs16,
            )

        pos = self._toolhead.get_position()
        self._toolhead.move(
            z=max(pos.z + self._config.retract_distance, self._config.retract_distance),
            speed=self._config.lift_speed,
        )

        # Reject triggers inside the planned end-of-travel deceleration ramp
        # where any slope-break detector can fire on Z slowing to a stop.
        decel_dist = (model.speed * model.speed) / (2.0 * TOUCH_ACCEL)
        floor_guard = target_z + decel_dist + _TOUCH_DECEL_MARGIN_MM
        if trigger_pos <= floor_guard:
            self._toolhead.wait_moves()
            limit_desc = "scan-estimated Z travel limit" if target_z > z_min else "Z movement floor"
            msg = (
                f"Probe triggered at or near the {limit_desc} "
                f"(z={trigger_pos:.6f}, limit={target_z:.6f}, guard={floor_guard:.6f})"
            )
            raise RuntimeError(msg)

        return trigger_pos - model.z_offset

    def _lower_to_touch_height(self) -> float:
        """
        Bring the nozzle to touch height and return the measured distance to the bed.

        The Z coordinate is never trusted, it can be made up while calibrating.
        Every step is based on a measurement, and must change that measurement by
        about as much as the nozzle moved. That catches a scan model that does not
        belong to this coil, but not a constant error: the travel limit is only as
        accurate as the scan calibration.
        """
        distance = self._measure_bed_distance(self._toolhead.get_last_move_time())
        while distance > _TOUCH_HEIGHT_MM + _BED_SAMPLES_MAX_RANGE_MM:
            step = min(distance - _TOUCH_HEIGHT_MM, _APPROACH_STEP_MM)
            self._toolhead.move(z=self._toolhead.get_position().z - step, speed=self._config.lift_speed)
            self._toolhead.wait_moves()
            previous = distance
            distance = self._measure_bed_distance(self._toolhead.get_last_move_time())
            if not abs(previous - distance - step) <= _BED_SAMPLES_MAX_RANGE_MM + 0.3 * step:
                msg = (
                    f"Touch refused: moved {step:.2f} mm down but the scan distance changed by "
                    f"{previous - distance:.2f} mm. Recalibrate scan"
                )
                raise RuntimeError(msg)
        return distance

    def _compute_probe_target_z(self, *, z_min: float, min_sample_time: float) -> float:
        scan_dist = self._estimate_bed_distance(min_sample_time)
        if scan_dist is None:
            return z_min
        cur_z = self._toolhead.get_position().z
        return max(z_min, cur_z - (scan_dist + self._config.max_overtravel))

    def _verify_touch_position(self) -> None:
        pos = self._toolhead.get_position()
        if not self.boundaries.is_within(x=pos.x, y=pos.y):
            msg = (
                f"Position ({pos.x:.2f}, {pos.y:.2f}) is outside touch boundaries. "
                f"Valid range: X=[{self.boundaries.min_x:.2f}, {self.boundaries.max_x:.2f}], "
                f"Y=[{self.boundaries.min_y:.2f}, {self.boundaries.max_y:.2f}]"
            )
            raise RuntimeError(msg)

    def _verify_motion_profile(self, speed: float) -> None:
        """The time limit and deceleration guard assume the touch runs at `speed` and TOUCH_ACCEL."""
        max_velocity, max_accel = self._toolhead.get_z_limits()
        # Written so that nan fails
        if not (max_velocity >= speed and max_accel >= TOUCH_ACCEL):
            msg = (
                f"Touch refused: needs max_velocity and max_z_velocity >= {speed:g} "
                f"and max_z_accel >= {TOUCH_ACCEL:g}, "
                f"got {max_velocity:g} and {max_accel:g}"
            )
            raise RuntimeError(msg)

    def _measure_bed_distance(self, min_time: float) -> float:
        """Measure the scan distance from fresh samples, or refuse to touch."""
        samples = self._mcu.collect_samples(min_time, _BED_SAMPLES, timeout=_BED_SAMPLES_TIMEOUT_S)
        distances = [self._scan_distance_fn(sample) if self._scan_distance_fn else None for sample in samples]
        valid = [d for d in distances if d is not None and math.isfinite(d) and d >= 0.0]
        if len(valid) < _BED_SAMPLES or len(valid) != len(distances):
            msg = (
                "Touch refused: the scan model cannot see the bed from here. "
                f"Calibrate scan and start about {_TOUCH_HEIGHT_MM:g} mm above the bed"
            )
            raise RuntimeError(msg)
        if compute_range(valid) > _BED_SAMPLES_MAX_RANGE_MM:
            msg = f"Touch refused: scan distance is unstable (range {compute_range(valid):.3f} mm)"
            raise RuntimeError(msg)
        return float(np.median(valid))

    def _limited_travel(self, bed_distance: float) -> float:
        travel = bed_distance + self._config.max_overtravel
        # Written so that nan fails
        if not 0.0 < travel <= _TOUCH_HEIGHT_MM + _BED_SAMPLES_MAX_RANGE_MM + _MAX_OVERTRAVEL_MM:
            msg = f"Touch refused: invalid travel limit ({travel})"
            raise RuntimeError(msg)
        return travel

    def _lift_after_failed_touch(self) -> None:
        """
        Release the nozzle from the bed after a failed touch.

        Only when the probe answered after the move: then communication works and
        Klipper has the real halt position. Otherwise the position is not known.
        """
        if not self._mcu.requires_touch_limit() or not self._touch_started:
            return
        if self._mcu.get_last_touch_info() is None:
            return
        try:
            z = self._toolhead.get_position().z
            self._toolhead.move(z=z + self._config.retract_distance, speed=self._config.lift_speed)
            self._toolhead.wait_moves()
        except Exception:
            logger.exception("Could not lift the nozzle after a failed touch")

    def _estimate_bed_distance(self, min_sample_time: float) -> float | None:
        sample = self._mcu.get_last_sample()
        if sample is None or sample.time < min_sample_time:
            return None
        return self._scan_distance(sample)

    def _scan_distance(self, sample: Sample) -> float | None:
        if self._scan_distance_fn is None:
            return None
        try:
            scan_dist = self._scan_distance_fn(sample)
        except Exception:
            logger.debug("Scan distance estimate failed", exc_info=True)
            return None
        if scan_dist is None or not math.isfinite(scan_dist) or scan_dist < 0.0:
            return None
        return scan_dist

    @override
    def home_start(self, print_time: float) -> object:
        model = self.get_model()
        if model.threshold <= 0:
            msg = "Threshold must positive"
            raise RuntimeError(msg)

        self._verify_touch_position()

        nozzle_temperature = max(self._toolhead.get_extruder_temperature())
        max_temp = self._config.max_touch_temperature
        if nozzle_temperature > max_temp + MAX_TOUCH_TEMPERATURE_EPSILON:
            msg = f"Nozzle temperature must be below {max_temp:d}C, was {nozzle_temperature:.1f}C"
            raise RuntimeError(msg)
        completion = self._mcu.start_homing_touch(print_time, model.threshold, max_duration=self._max_duration)
        self._touch_started = True
        return completion

    @override
    def on_home_end(self, homing_state: HomingState) -> None:
        if not homing_state.is_homing_z():
            return
        self._last_homing_time = self._toolhead.get_last_move_time()

    @override
    def note_homing_complete(self) -> None:
        self._last_homing_time = self._toolhead.get_last_move_time()

    @override
    def home_wait(self, home_end_time: float) -> float:
        return self._mcu.stop_homing(home_end_time)

    @override
    def query_is_triggered(self, print_time: float) -> bool:
        return False

    @override
    def get_endstop_position(self) -> float:
        return self.offset.z
