import math

import numpy as np
import pytest

from puppy_agent.flight import Airframe, FlightController, rotation


def test_disarmed_drone_has_no_motor_force():
    control = FlightController()
    control.set_target([0, 0, 1])
    f, t = control.wrench([0, 0, 0.13], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert not np.any(f) and not np.any(t)


def test_hover_collective_balances_weight_without_lateral_force():
    control = FlightController()
    control.set_target([0, 0, 1])
    control.armed = True
    f, t = control.wrench([0, 0, 1], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert f == pytest.approx([0, 0, control.airframe.mass_kg*9.81])
    assert t == pytest.approx([0, 0, 0])


def test_sideways_waypoint_commands_tilt_not_a_sideways_magic_force():
    control = FlightController()
    control.set_target([1, 0, 1])
    control.armed = True
    f, t = control.wrench([0, 0, 1], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert f[:2] == pytest.approx([0, 0])
    assert t[1] > 0  # pitch body Z toward +X


def test_vertical_flight_converges_with_gravity_and_limited_thrust():
    control = FlightController()
    control.set_target([0, 0, 1])
    control.armed = True
    z, vz, dt = 0.13, 0.0, 0.005
    for _ in range(2400):
        f, _ = control.wrench([0, 0, z], [1, 0, 0, 0], [0, 0, vz], [0, 0, 0])
        vz += (f[2]/control.airframe.mass_kg-9.81)*dt
        z += vz*dt
    assert z == pytest.approx(1.0, abs=0.01) and abs(vz) < 0.01


@pytest.mark.parametrize("target", [[0, 0, -1], [0, 0, 3], [0, 0, math.nan], [0, 1]])
def test_invalid_flight_targets_are_rejected(target):
    with pytest.raises(ValueError):
        FlightController().set_target(target)


@pytest.mark.parametrize("values", [{"mass_kg": 0}, {"arm_m": -1}, {"max_speed_m_s": math.inf},
                                    {"max_altitude_m": 0.1}, {"rotor_radius_m": 0.3}])
def test_invalid_airframe_is_rejected(values):
    with pytest.raises(ValueError):
        Airframe(**values)


def test_quaternion_normalization_and_invalid_orientation():
    assert rotation([2, 0, 0, 0]) == pytest.approx(np.eye(3))
    with pytest.raises(ValueError):
        rotation([0, 0, 0, 0])
