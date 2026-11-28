"""Live status of a running grasp session, for watching from the server or from another program on the laptop.

The executor updates a LiveStatus object; a background thread writes, inside the session folder,
  live.json        state, phase, trial number, counts, last trial line, joint values, camera health (every 0.5 s)
  live_<cam>.jpg   newest camera image, 320x240 (every 1 s)
Both files are replaced atomically, so a reader never sees half a file. sync_runs.py streams them to the
server (runs/LIVE.json + runs/<session>/live_*.jpg there).

Cost inside the 30 Hz loop: `frame()` keeps a reference to at most one image per camera per second (one copy);
all JPEG encoding and file writing happens in the background thread. Every call is wrapped so that a status
problem can never stop the robot.
"""
import json, os, threading, time
from pathlib import Path
import numpy as np
import cv2


class LiveStatus:
    def __init__(self, session_dir, info=None, peek_cams=None, every=0.5, img_every=1.0):
        """peek_cams: cameras the thread may read by itself when no trial is recording (thread-safe ones only:
        RealSense yes, MuJoCo no)."""
        self.dir = Path(session_dir); self.every, self.img_every = every, img_every
        self.s = dict(session=self.dir.name, state="starting", phase=None, trial=None, trials_done=0, held_vision=0,
                      resets=0, message="", last_trial="", q=None, cams={}, info=info or {}, t_start=time.time())
        self.frames, self.t_frame, self.peek_cams = {}, {}, peek_cams or {}
        self.lock = threading.Lock(); self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    # ---- called by the executor / recorder (cheap) ----
    def set(self, **kw):
        try:
            with self.lock: self.s.update(kw)
        except Exception: pass

    def tick(self, phase, q, cams):
        try: self.s["phase"], self.s["q"], self.s["cams"] = phase, q, cams
        except Exception: pass

    def frame(self, name, rgb):
        try:
            now = time.time()
            if now - self.t_frame.get(name, 0) >= self.img_every:
                self.frames[name] = rgb.copy(); self.t_frame[name] = now
        except Exception: pass

    def close(self, state="ended"):
        self.set(state=state); self.stop_ev.set(); self.th.join(timeout=3); self._write(force_img=False)

    # ---- background thread ----
    def _atomic(self, path, data):
        tmp = path.with_name(path.name + ".tmp"); tmp.write_bytes(data); os.replace(tmp, path)

    def _write(self, force_img=False):
        with self.lock:
            s = dict(self.s); s["t"] = time.time(); s["t_str"] = time.strftime("%H:%M:%S"); s["uptime_s"] = round(s["t"] - s["t_start"])
        self._atomic(self.dir / "live.json", json.dumps(s, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)).encode())
        for name, rgb in list(self.frames.items()):
            if rgb is None: continue
            im = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (320, 240), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{s['t_str']} {s.get('phase') or s['state']}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok: self._atomic(self.dir / f"live_{name}.jpg", buf.tobytes())
            self.frames[name] = None

    def _loop(self):
        while not self.stop_ev.wait(self.every):
            try:
                if self.s.get("phase") in (None, "end") or self.s["state"] != "trial":    # recorder idle: peek ourselves
                    now = time.time()
                    for name, cam in self.peek_cams.items():
                        if now - self.t_frame.get(name, 0) >= self.img_every:
                            try: self.frames[name] = cam.peek()[0]; self.t_frame[name] = now
                            except Exception: pass
                self._write()
            except Exception:
                pass                                        # never let the status thread die
