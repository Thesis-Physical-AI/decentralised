"""Generic quadrotor position/attitude controller for simulation, not PX4 or FMUK66 firmware.

World coordinates are metres, Z up; quaternions are wxyz. The controller produces
collective thrust along body Z and an attitude torque, never teleports the vehicle.
Airframe values below are provisional and must not be used to configure hardware.
"""
from dataclasses import dataclass
import math

import numpy as np


def vector(value, size, name):
    out = np.asarray(value, dtype=float)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return out


def rotation(quaternion):
    q = vector(quaternion, 4, "quaternion")
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        raise ValueError("quaternion must have nonzero norm")
    w, x, y, z = q / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass(frozen=True)
class Airframe:
    mass_kg: float = 1.5
    arm_m: float = 0.23  # centre to motor
    rotor_radius_m: float = 0.10
    max_speed_m_s: float = 0.5
    max_altitude_m: float = 2.0
    ground_z_m: float = 0.13  # body origin when the landing feet rest on the floor

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("airframe dimensions and limits must be positive and finite")
        if self.max_altitude_m <= self.ground_z_m:
            raise ValueError("maximum altitude must exceed landed body height")
        if self.rotor_radius_m >= self.arm_m / 2:
            raise ValueError("rotor radius must be less than half the arm length")


class FlightController:
    def __init__(self, airframe=None):
        self.airframe = airframe or Airframe()
        self.target = None
        self.armed = False
        self.yaw = 0.0

    def set_target(self, position, yaw=0.0):
        target = vector(position, 3, "target")
        if not self.airframe.ground_z_m <= target[2] <= self.airframe.max_altitude_m:
            raise ValueError("target altitude is outside the configured flight envelope")
        if not math.isfinite(yaw):
            raise ValueError("yaw must be finite")
        self.target, self.yaw = target.copy(), float(yaw)

    def wrench(self, position, quaternion, velocity, angular_velocity):
        p, v = vector(position, 3, "position"), vector(velocity, 3, "velocity")
        omega = vector(angular_velocity, 3, "angular velocity")
        r = rotation(quaternion)
        if not self.armed or self.target is None:
            return np.zeros(3), np.zeros(3)
        desired_v = 1.5 * (self.target - p)
        speed = np.linalg.norm(desired_v)
        if speed > self.airframe.max_speed_m_s:
            desired_v *= self.airframe.max_speed_m_s / speed
        acceleration = 3.0 * (desired_v - v)
        acceleration[:2] = np.clip(acceleration[:2], -2.0, 2.0)
        acceleration[2] = np.clip(acceleration[2], -3.0, 3.0) + 9.81
        z = acceleration / np.linalg.norm(acceleration)
        heading = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        y = np.cross(z, heading)
        y /= np.linalg.norm(y)
        desired_r = np.column_stack((np.cross(y, z), y, z))
        error_matrix = (desired_r.T @ r - r.T @ desired_r) / 2
        error = np.array([error_matrix[2, 1], error_matrix[0, 2], error_matrix[1, 0]])
        torque_body = -1.6 * error - 0.35 * (r.T @ omega)
        torque_body = np.clip(torque_body, -1.0, 1.0)
        thrust = np.clip(self.airframe.mass_kg * np.dot(acceleration, r[:, 2]),
                         0.0, 2.5 * self.airframe.mass_kg * 9.81)
        return r[:, 2] * thrust, r @ torque_body
