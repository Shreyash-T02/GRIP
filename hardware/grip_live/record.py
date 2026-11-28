"""Per-trial recording of the camera streams, synchronised with the 30 Hz control loop.

Works with whatever cameras are configured: today only the D415 (scene RGB + depth); the D435 wrist camera is
added by filling cameras.d435.serial in cell.json, no code change.

On every control tick (each streamed waypoint, via Controller.move_to's log) the recorder grabs the NEWEST frame
of every camera without blocking (LeRobot's RealSenseCamera runs its own read thread; read_latest peeks), so
recording never slows the arm. Per trial it writes into runs/grasp_*/trials/NNNN/:
  <cam>.mp4            RGB at the control rate (mp4v, 640x480)
  <cam>_depth.npz      raw depth (uint16 mm, depth-sensor frame, 2x downsampled) at every `depth_every`-th tick
                       + tick indices; align offline with the camera info in session.json (RSCamera.align)
  frames.json          per tick: time, phase, measured q, commanded q (sim rad), and which frame each camera gave
The trial record (trials.jsonl) carries the label, perturbation and phase timestamps as before.
"""
import json, time
from pathlib import Path
import numpy as np
import cv2


class TickLog(list):
    """List passed as Controller.move_to(log=...): every appended (t, q_meas, q_cmd) also triggers a recorder tick."""

    def __init__(self, rec, phase_fn):
        super().__init__(); self.rec, self.phase_fn = rec, phase_fn

    def append(self, item):
        super().append(item)
        if self.rec is not None and self.rec.active: self.rec.tick(item, self.phase_fn())


class Recorder:
    def __init__(self, cams, depth_every=3, depth_down=2, fps=30):
        """cams: dict name -> camera with peek() -> (rgb uint8 HxWx3, depth_raw uint16 HxW or None)."""
        self.cams, self.depth_every, self.depth_down, self.fps = cams, depth_every, depth_down, fps
        self.active = False
        self.live = None                      # optional LiveStatus (grip_live/live.py): newest frame + phase, never blocks

    def start(self, out_dir):
        self.dir = Path(out_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.writers, self.depth, self.depth_idx, self.meta, self.n = {}, {k: [] for k in self.cams}, {k: [] for k in self.cams}, [], 0
        self.t_cost = []; self.active = True

    def tick(self, item, phase):
        t0 = time.perf_counter(); t, qm, qc = item; row = dict(t=float(t), phase=phase, q=np.round(qm, 5).tolist(),
                                                                 cmd=np.round(qc, 5).tolist(), cams={})
        for name, cam in self.cams.items():
            try:
                rgb, draw = cam.peek()
            except Exception as e:            # a dropped frame must not stop the robot
                row["cams"][name] = f"error: {e}"; continue
            w = self.writers.get(name)
            if w is None:
                h, wd = rgb.shape[:2]
                w = self.writers[name] = cv2.VideoWriter(str(self.dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (wd, h))
            w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            row["cams"][name] = "ok"
            if draw is not None and self.n % self.depth_every == 0:
                self.depth[name].append(draw[::self.depth_down, ::self.depth_down].copy()); self.depth_idx[name].append(self.n)
            if self.live is not None: self.live.frame(name, rgb)
        if self.live is not None: self.live.tick(phase, row["q"], row["cams"])
        self.meta.append(row); self.n += 1; self.t_cost.append(time.perf_counter() - t0)

    def stop(self):
        self.active = False
        for w in self.writers.values(): w.release()
        for name, D in self.depth.items():
            if D: np.savez_compressed(self.dir / f"{name}_depth.npz", depth=np.stack(D), tick=np.array(self.depth_idx[name]),
                                      down=self.depth_down)
        json.dump(dict(fps=self.fps, n_ticks=self.n, cams=list(self.cams), ticks=self.meta), open(self.dir / "frames.json", "w"))
        c = np.array(self.t_cost) * 1000 if self.t_cost else np.zeros(1)
        return dict(n_ticks=self.n, tick_ms_mean=float(c.mean()), tick_ms_p99=float(np.percentile(c, 99)))
