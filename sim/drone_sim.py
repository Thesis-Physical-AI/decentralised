"""Optional generic quadcopter in PuppySim's stage and physics clock.

Six-DOF PhysX body with collisions, gravity, aggregate rotor thrust and attitude
torque. No PX4 link, motor model, aerodynamic drag or hardware-specific tuning yet.
"""
import math

import numpy as np
import omni.replicator.core as rep
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

from puppy_agent.flight import Airframe, FlightController, rotation, vector

DRONE_PATH = "/World/Drone"


class DroneSim:
    def __init__(self, stage, spec, resolution=(320, 240)):
        unknown = set(spec) - {"id", "start", "airframe"}
        if unknown or spec.get("id", "drone_1") != "drone_1":
            raise ValueError("drone config supports drone_1, start and airframe only")
        self.airframe = Airframe(**spec.get("airframe", {}))
        start = vector(spec.get("start", [-0.8, 0.9, self.airframe.ground_z_m, 0.0]), 4, "drone start")
        if start[2] < self.airframe.ground_z_m or start[2] > self.airframe.max_altitude_m:
            raise ValueError("drone spawn altitude is outside the flight envelope")
        self.control = FlightController(self.airframe)
        body = UsdGeom.Xform.Define(stage, DRONE_PATH)
        UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(*start[:3]))
        UsdGeom.Xformable(body).AddRotateZOp().Set(float(start[3]))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(self.airframe.mass_kg)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.018, 0.018, 0.03))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
        physics = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
        physics.CreateEnableCCDAttr(True)
        self._box(stage, "Body", (0, 0, 0), (0.18, 0.12, 0.07), (0.12, 0.15, 0.18))
        arm_xy = self.airframe.arm_m / math.sqrt(2)
        self._rotors = []
        for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            angle = math.degrees(math.atan2(sy, sx))
            self._box(stage, f"Arm{i}", (sx*arm_xy/2, sy*arm_xy/2, 0),
                      (self.airframe.arm_m, 0.025, 0.025), (0.25, 0.25, 0.25), angle)
            self._box(stage, f"Foot{i}", (sx*arm_xy, sy*arm_xy, -0.075),
                      (0.025, 0.025, 0.11), (0.15, 0.15, 0.15))
            rotor = UsdGeom.Cylinder.Define(stage, f"{DRONE_PATH}/Rotor{i}")
            rotor.CreateRadiusAttr(self.airframe.rotor_radius_m)
            rotor.CreateHeightAttr(0.008)
            xf = UsdGeom.Xformable(rotor)
            xf.AddTranslateOp().Set(Gf.Vec3d(sx*arm_xy, sy*arm_xy, 0.04))
            spin = xf.AddRotateZOp()
            self._rotors.append(spin)
            rotor.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.12, 0.05) if sx == 1 else Gf.Vec3f(0.08, 0.08, 0.08)])
            # A blade makes rotation visible; the disc itself is rotationally symmetric.
            self._box(stage, f"Rotor{i}/Blade", (0, 0, 0.005),
                      (self.airframe.rotor_radius_m*2, 0.018, 0.005), (0.5, 0.5, 0.5), collide=False)
        camera = UsdGeom.Camera.Define(stage, DRONE_PATH + "/FrontCamera")
        camera.CreateFocalLengthAttr(12.0)
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateVerticalApertureAttr(20.955 * resolution[1] / resolution[0])
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        UsdGeom.Xformable(camera).AddTransformOp().Set(
            Gf.Matrix4d(0, -1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0.12, 0, 0.015, 1))
        self._rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self._rgb.attach([rep.create.render_product(str(camera.GetPath()), resolution)])
        self.body = RigidPrim(DRONE_PATH)
        self._spin = 0.0
        self.landing = False
        # Render/camera updates can step physics too; thrust must run on every physics step.
        self._callback = SimulationManager.register_callback(self.update, event=SimulationEvent.PHYSICS_PRE_STEP)

    @staticmethod
    def _box(stage, name, center, size, color, angle=0, collide=True):
        cube = UsdGeom.Cube.Define(stage, f"{DRONE_PATH}/{name}")
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*center))
        xf.AddRotateZOp().Set(float(angle))
        xf.AddScaleOp().Set(Gf.Vec3d(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    def state(self):
        p, q = self.body.get_world_poses()
        v, w = self.body.get_velocities()
        return tuple(a.numpy()[0].astype(float) for a in (p, q, v, w))

    def takeoff(self, altitude=1.0):
        if self.control.armed:
            raise ValueError("drone is already armed")
        p, q, _, _ = self.state()
        if altitude <= p[2] + 0.1:
            raise ValueError("takeoff altitude must be at least 0.1 m above current position")
        self.goto([p[0], p[1], altitude], yaw=self.yaw(q), require_armed=False)
        self.control.armed, self.landing = True, False

    def goto(self, position, yaw=0.0, require_armed=True):
        if require_armed and not self.control.armed:
            raise ValueError("take off before sending a flight waypoint")
        self.control.set_target(position, yaw)
        self.landing = False

    def land(self):
        if not self.control.armed:
            raise ValueError("drone is not airborne")
        p, q, _, _ = self.state()
        self.goto([p[0], p[1], self.airframe.ground_z_m], self.yaw(q))
        self.landing = True

    @staticmethod
    def yaw(q):
        r = rotation(q)
        return math.atan2(r[1, 0], r[0, 0])

    def update(self, dt, context=None):
        if not self.control.armed:
            return
        p, q, v, w = self.state()
        force, torque = self.control.wrench(p, q, v, w)
        self.body.apply_forces_and_torques_at_pos(forces=[force], torques=[torque])
        self._spin = (self._spin + 9000 * dt) % 360
        for i, spin in enumerate(self._rotors):
            spin.Set(self._spin if i in (0, 3) else -self._spin)
        if self.landing and p[2] <= self.airframe.ground_z_m + 0.025 and np.linalg.norm(v) < 0.08:
            self.control.armed, self.landing = False, False

    def safety(self):
        p, q, v, w = self.state()
        if not all(np.isfinite(x).all() for x in (p, q, v, w)):
            return "invalid flight state"
        if p[2] < 0.04 or p[2] > self.airframe.max_altitude_m + 0.2:
            return "altitude outside flight envelope"
        if rotation(q)[2, 2] < math.cos(math.radians(55)):
            return "drone tilt exceeds 55 degrees"
        return ""

    def capture(self):
        rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
        return np.asarray(self._rgb.get_data())[:, :, :3].copy()

    def close(self):
        SimulationManager.deregister_callback(self._callback)
