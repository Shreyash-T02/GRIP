"""Real hardware I/O (laptop only): SO-101 follower through LeRobot 0.6.1, RealSense cameras through pyrealsense2.

Same interface as io_sim: read() / write(q6) / sleep(dt) / close() in SIM radians, and cameras with
read() -> (rgb uint8 HxWx3, depth_m float32 HxW or None), K (3x3), dist (5,).
"""
import time, types
from pathlib import Path
import numpy as np
import cv2

from .core import JointMap
from .kin import ARM
from .voltage import VoltageGuard, VoltageError  # noqa: F401  (VoltageError re-exported for scripts)

MOTORS = ARM + ["gripper"]


def _safe_configure(self):
    """LeRobot 0.6.1 configuration with calibration validation and raw goal-position seeding.
    Enable torque only after every configuration operation succeeds; failures leave torque off."""
    from lerobot.motors.feetech import OperatingMode
    # Reject a missing/mismatched calibration before any settings or torque changes.
    if not self.bus.is_calibrated:
        raise RuntimeError("Motor calibration differs from the saved calibration; refusing torque enable")
    profiles = getattr(self, "_grip_motor_profiles", {})
    for name, profile in profiles.items():
        if name not in self.bus.motors:
            raise ValueError(f"Unknown motor profile: {name}")
        if not 1 <= profile["acceleration"] <= 254 or not 1 <= profile["speed_ticks_s"] <= 50:
            raise ValueError(f"Invalid conservative motor profile for {name}")
        if not self.bus.read("Phase", name, normalize=False) & 4:
            raise RuntimeError(f"{name}: speed unit is not ticks/second")
    self.bus.disable_torque()
    try:
        self.bus.configure_motors()
        for motor in self.bus.motors:
            self.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
            self.bus.write("P_Coefficient", motor, self.config.position_p_coefficient)
            self.bus.write("I_Coefficient", motor, self.config.position_i_coefficient)
            self.bus.write("D_Coefficient", motor, self.config.position_d_coefficient)
            if motor == "gripper":
                self.bus.write("Max_Torque_Limit", motor, 500)
                self.bus.write("Protection_Current", motor, 250)
                self.bus.write("Overload_Torque", motor, 25)
        for name, profile in profiles.items():
            self.bus.write("Acceleration", name, profile["acceleration"], normalize=False)
            self.bus.write("Goal_Velocity", name, profile["speed_ticks_s"], normalize=False)
        pos = self.bus.sync_read("Present_Position", normalize=False)
        self.bus.sync_write("Goal_Position", pos, normalize=False)
        self.bus.enable_torque()
    except BaseException:
        self.bus.disable_torque()
        raise


class RealIO:
    simulated = False

    def __init__(self, cfg):
        import lerobot
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        if lerobot.__version__ != "0.6.1":     # _safe_configure mirrors 0.6.1's SOFollower.configure()
            raise RuntimeError(f"tested with lerobot 0.6.1, found {lerobot.__version__}; re-check io_real._safe_configure")
        rc = cfg["robot"]
        calibration_dir = rc.get("calibration_dir")
        if calibration_dir is not None:
            calibration_dir = Path(calibration_dir)
            if not calibration_dir.is_absolute():
                calibration_dir = (Path(__file__).resolve().parents[1] / calibration_dir).resolve()
            if not (calibration_dir / f"{rc['id']}.json").is_file():
                raise FileNotFoundError(f"Missing calibration for {rc['id']} in {calibration_dir}")
        self.jm = JointMap(cfg["jointmap"])
        self.robot = SO101Follower(SO101FollowerConfig(port=rc["port"], id=rc["id"], calibration_dir=calibration_dir, use_degrees=True,
                                                       max_relative_target=float(rc["max_relative_target_deg"]),
                                                       disable_torque_on_disconnect=True))
        self.robot._grip_motor_profiles = rc.get("motor_profiles", {})
        self.vguard = VoltageGuard(cfg.get("voltage"), log=self._vlog); self._nwrite = 0
        self.robot.configure = types.MethodType(_safe_configure, self.robot)
        try:
            self.robot.connect(calibrate=False)
            if not self.robot.is_calibrated:
                raise RuntimeError("arm not calibrated: run lerobot-calibrate first (same --robot.id)")
            self.check_voltage()                                         # before any motion
        except BaseException:
            if self.robot.bus.is_connected:
                self.robot.bus.disconnect(disable_torque=True)
            raise

    # raw LeRobot units: arm degrees, gripper 0..100
    def read_raw(self):
        p = self.robot.bus.sync_read("Present_Position"); return np.array([p[m] for m in ARM]), float(p["gripper"])

    def _vlog(self, e):
        print(f"[voltage] {e['kind']}: " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                                   for k, v in e.items() if k not in ("kind", "t")), flush=True)

    def read_voltage(self):
        """{motor: V}. Present_Voltage is one byte in 0.1 V units."""
        return {m: v / 10.0 for m, v in self.robot.bus.sync_read("Present_Voltage", normalize=False).items()}

    def check_voltage(self):
        """Raises VoltageError on a real sag (grip_live/voltage.py). Events are kept in self.vguard.events."""
        self.vguard.check(self.read_voltage())

    def write_raw(self, deg5, grip):
        self._nwrite += 1                                                # every check_every-th command (10 Hz at
        if self.vguard.pending or self._nwrite % self.vguard.check_every == 0:   # 30 fps), every one while suspect
            self.check_voltage()                                         # raises BEFORE the command is sent
        a = {f"{m}.pos": float(v) for m, v in zip(ARM, deg5)}; a["gripper.pos"] = float(grip)
        self.robot.send_action(a)

    def read(self):
        deg, g = self.read_raw(); return self.jm.to_sim(deg, g)

    def range_why(self, q6):
        """None if every arm joint target lies inside its servo's calibrated range, else the reason. Outside it the
        servo stops at its position limit and LeRobot clamps every command (2026-12-08: observe pan past the limit)."""
        deg, _ = self.jm.to_real(q6)
        for m, v in zip(ARM, deg):
            c = self.robot.bus.calibration[m]; mid = (c.range_min + c.range_max) / 2
            lo, hi = (c.range_min - mid) * 360 / 4095, (c.range_max - mid) * 360 / 4095
            if not lo - 0.5 <= v <= hi + 0.5:
                return f"{m} target {v:.1f} deg outside the servo's calibrated range [{lo:.1f}, {hi:.1f}]"
        return None

    def write(self, q6):
        deg, g = self.jm.to_real(q6); self.write_raw(deg, g)

    def sleep(self, dt):
        time.sleep(dt)

    def close(self):
        self.robot.disconnect()


class RSCamera:
    """Intel RealSense through LeRobot's official RealSenseCamera (the same class lerobot-record uses).

    LeRobot streams colour and depth at the same resolution but does NOT align them: depth stays in the
    depth sensor's frame. We read the factory calibration from the running pipeline profile
    (pyrealsense2: colour/depth intrinsics, depth->colour extrinsics, depth scale) and reproject depth
    into the colour camera, so read() returns (rgb, depth_m aligned to rgb) like the sim camera.
    """

    def __init__(self, serial, width=640, height=480, fps=30, depth=True, warmup_s=2):
        import pyrealsense2 as rs
        from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
        self.cam = RealSenseCamera(RealSenseCameraConfig(serial_number_or_name=str(serial), fps=fps, width=width,
                                                         height=height, use_depth=depth, warmup_s=warmup_s))
        self.cam.connect()
        prof = self.cam.rs_profile; self.use_depth = depth; self.serial = str(serial)
        cs = prof.get_stream(rs.stream.color).as_video_stream_profile(); ci = cs.get_intrinsics()
        self.K = np.array([[ci.fx, 0, ci.ppx], [0, ci.fy, ci.ppy], [0, 0, 1.0]]); self.dist = np.array(ci.coeffs[:5], float)
        self.color_model = str(ci.model); self.w, self.h = ci.width, ci.height
        if depth:
            ds = prof.get_stream(rs.stream.depth).as_video_stream_profile(); di = ds.get_intrinsics()
            self.Kd = np.array([[di.fx, 0, di.ppx], [0, di.fy, di.ppy], [0, 0, 1.0]]); self.dist_d = np.array(di.coeffs[:5], float)
            ex = ds.get_extrinsics_to(cs)
            self.R_dc = np.array(ex.rotation, float).reshape(3, 3).T      # librealsense stores column-major
            self.t_dc = np.array(ex.translation, float)
            self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
            v, u = np.mgrid[0:di.height, 0:di.width]
            self._rays = np.stack([(u - di.ppx) / di.fx, (v - di.ppy) / di.fy, np.ones_like(u, float)], -1).reshape(-1, 3)

    def info(self):
        d = dict(serial=self.serial, K=self.K.tolist(), dist=self.dist.tolist(), color_model=self.color_model)
        if self.use_depth:
            d.update(Kd=self.Kd.tolist(), R_depth_to_color=self.R_dc.tolist(), t_depth_to_color=self.t_dc.tolist(), depth_scale=self.scale)
        return d

    def depth_points(self, raw):
        """raw uint16 depth (H,W[,1]) -> Nx3 points [m] in the COLOUR camera frame (OpenCV axes)."""
        z = raw.reshape(-1).astype(np.float64) * self.scale; ok = z > 0
        P = self._rays[ok] * z[ok, None]
        return P @ self.R_dc.T + self.t_dc

    def align(self, raw):
        """Depth reprojected into the colour image (z-buffer; 0 = no data)."""
        P = self.depth_points(raw)
        uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), self.K, self.dist); uv = np.round(uv.reshape(-1, 2)).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < self.w) & (uv[:, 1] >= 0) & (uv[:, 1] < self.h)
        flat = uv[ok, 1] * self.w + uv[ok, 0]; out = np.full(self.w * self.h, np.inf)
        np.minimum.at(out, flat, P[ok, 2]); out[np.isinf(out)] = 0
        return out.reshape(self.h, self.w).astype(np.float32)

    def read(self):
        rgb = self.cam.read()
        dep = self.align(self.cam.read_latest_depth()) if self.use_depth else None
        return rgb, dep

    def peek(self):
        """Newest buffered frame, non-blocking (for recording during motion): (rgb, raw depth uint16 mm in the DEPTH
        sensor frame, unaligned, or None)."""
        rgb = self.cam.read_latest(max_age_ms=200)
        return rgb, (self.cam.read_latest_depth(max_age_ms=200)[..., 0] if self.use_depth else None)

    def close(self):
        self.cam.disconnect()
