"""Real hardware I/O (laptop only): SO-101 follower through LeRobot 0.6.1, RealSense cameras through pyrealsense2.

Same interface as io_sim: read() / write(q6) / sleep(dt) / close() in SIM radians, and cameras with
read() -> (rgb uint8 HxWx3, depth_m float32 HxW or None), K (3x3), dist (5,).
"""
import time, types
import numpy as np

from .core import JointMap
from .kin import ARM

MOTORS = ARM + ["gripper"]


def _safe_configure(self):
    """LeRobot's configure() plus: set Goal_Position = Present_Position BEFORE torque is re-enabled, so a stale
    goal from an earlier session (arm moved by hand since) cannot make the arm jump."""
    from lerobot.motors.feetech import OperatingMode
    with self.bus.torque_disabled():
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
        pos = self.bus.sync_read("Present_Position")
        self.bus.sync_write("Goal_Position", pos)


class RealIO:
    simulated = False

    def __init__(self, cfg):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        rc = cfg["robot"]
        self.jm = JointMap(cfg["jointmap"])
        self.robot = SO101Follower(SO101FollowerConfig(port=rc["port"], id=rc["id"], use_degrees=True,
                                                       max_relative_target=float(rc["max_relative_target_deg"]),
                                                       disable_torque_on_disconnect=True))
        self.robot.configure = types.MethodType(_safe_configure, self.robot)
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            self.robot.disconnect(); raise RuntimeError("arm not calibrated: run lerobot-calibrate first (same --robot.id)")

    # raw LeRobot units: arm degrees, gripper 0..100
    def read_raw(self):
        p = self.robot.bus.sync_read("Present_Position"); return np.array([p[m] for m in ARM]), float(p["gripper"])

    def write_raw(self, deg5, grip):
        a = {f"{m}.pos": float(v) for m, v in zip(ARM, deg5)}; a["gripper.pos"] = float(grip)
        self.robot.send_action(a)

    def read(self):
        deg, g = self.read_raw(); return self.jm.to_sim(deg, g)

    def write(self, q6):
        deg, g = self.jm.to_real(q6); self.write_raw(deg, g)

    def sleep(self, dt):
        time.sleep(dt)

    def close(self):
        self.robot.disconnect()


class RSCamera:
    """Intel RealSense (D415 / D435) colour, optionally with depth aligned to colour."""

    def __init__(self, serial, width=640, height=480, fps=30, depth=True, warmup=30):
        import pyrealsense2 as rs
        self.rs = rs; self.pipe = rs.pipeline(); c = rs.config()
        if serial: c.enable_device(str(serial))
        c.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.use_depth = depth
        if depth: c.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        prof = self.pipe.start(c)
        self.align = rs.align(rs.stream.color) if depth else None
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale() if depth else None
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]]); self.dist = np.array(intr.coeffs[:5], float)
        self.serial = prof.get_device().get_info(rs.camera_info.serial_number)
        for _ in range(warmup): self.pipe.wait_for_frames()        # auto-exposure settle

    def read(self):
        f = self.pipe.wait_for_frames()
        if self.align is not None: f = self.align.process(f)
        rgb = np.asanyarray(f.get_color_frame().get_data()).copy()
        dep = np.asanyarray(f.get_depth_frame().get_data()).astype(np.float32) * self.scale if self.use_depth else None
        return rgb, dep

    def close(self):
        self.pipe.stop()
