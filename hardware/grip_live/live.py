"""Live status of a running grasp session, pushed the moment something happens (no polling).

The executor and recorder update a LiveStatus object. A background thread wakes on every change and
  1. sends it as a UDP datagram to 127.0.0.1:LIVE_PORT. sync_runs.py listens there and forwards it at once over
     its open SSH connection. UDP on localhost never blocks; if nothing listens, the datagram is simply dropped;
  2. writes, inside the session folder (for anything on the laptop that wants to read it, e.g. Codex):
       live.json        state, phase, trial, counts, last trial line, joint values, camera health
       live_<cam>.jpg   newest camera image, 320x240
     Both are replaced atomically, so a reader never sees half a file.
Events: every state / phase / message change (immediately), joint values (<= 10 Hz), camera images (img_hz),
and 'trial_done' (tells sync_runs.py to send that trial's recording right away).

Cost inside the 30 Hz loop: `frame()` copies at most img_hz images per second per camera; JPEG encoding, file
writes and sends happen in the background thread. Every call is wrapped so a status problem never stops the robot.
"""
import base64, json, os, socket, threading, time
from pathlib import Path
import numpy as np
import cv2

LIVE_PORT = 47615
MAX_DGRAM = 60000


def _js(o):
    return json.dumps(o, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))


class LiveStatus:
    def __init__(self, session_dir, info=None, peek_cams=None, img_hz=4.0, q_hz=10.0, port=LIVE_PORT):
        """peek_cams: cameras the thread may read by itself between trials (thread-safe ones only: RealSense yes,
        MuJoCo no)."""
        self.dir = Path(session_dir); self.img_dt, self.q_dt = 1.0 / img_hz, 1.0 / q_hz
        self.s = dict(session=self.dir.name, state="starting", phase=None, trial=None, trials_done=0, held_vision=0,
                      resets=0, message="", last_trial="", q=None, cams={}, info=info or {}, t_start=time.time(), seq=0)
        self.frames, self.t_frame, self.peek_cams = {}, {}, peek_cams or {}
        self.events = []                                    # one-off events (trial_done), sent once
        self.lock = threading.Lock(); self.wake = threading.Event(); self.stop_ev = threading.Event()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.sock.setblocking(False)
        self.addr = ("127.0.0.1", port); self.t_q = 0.0
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    # ---- called by the executor / recorder (cheap, never raise) ----
    def set(self, **kw):
        try:
            with self.lock: self.s.update(kw)
            self.wake.set()
        except Exception: pass

    def event(self, kind, **kw):
        try:
            with self.lock: self.events.append(dict(kind=kind, session=self.dir.name, t=time.time(), **kw))
            self.wake.set()
        except Exception: pass

    def tick(self, phase, q, cams):
        try:
            changed = phase != self.s["phase"] or cams != self.s["cams"]
            self.s["phase"], self.s["q"], self.s["cams"] = phase, q, cams
            now = time.time()
            if changed or now - self.t_q >= self.q_dt: self.t_q = now; self.wake.set()
        except Exception: pass

    def frame(self, name, rgb):
        try:
            now = time.time()
            if now - self.t_frame.get(name, 0) >= self.img_dt:
                self.frames[name] = rgb.copy(); self.t_frame[name] = now; self.wake.set()
        except Exception: pass

    def close(self, state="ended"):
        self.set(state=state); time.sleep(0.2); self.stop_ev.set(); self.wake.set(); self.th.join(timeout=3)
        try: self.sock.close()
        except Exception: pass

    # ---- background thread ----
    def _send(self, msg):
        b = _js(msg).encode()
        if len(b) <= MAX_DGRAM:
            try: self.sock.sendto(b, self.addr)
            except OSError: pass                           # nobody listening / buffer full: drop, never block

    def _atomic(self, path, data):
        try:
            tmp = path.with_name(path.name + ".tmp"); tmp.write_bytes(data); os.replace(tmp, path)
        except OSError: pass                               # Windows: a reader holds the file open; next update wins

    def _flush(self):
        with self.lock:
            self.s["seq"] += 1; s = dict(self.s); ev, self.events = self.events, []
        s["t"] = time.time(); s["t_str"] = time.strftime("%H:%M:%S"); s["uptime_s"] = round(s["t"] - s["t_start"])
        self._send(dict(kind="status", live=s))
        for e in ev: self._send(e)
        self._atomic(self.dir / "live.json", _js(s).encode())
        for name, rgb in list(self.frames.items()):
            if rgb is None: continue
            self.frames[name] = None
            im = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (320, 240), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"{s['t_str']} {s.get('phase') or s['state']}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if not ok: continue
            b = buf.tobytes(); self._atomic(self.dir / f"live_{name}.jpg", b)
            self._send(dict(kind="image", session=self.dir.name, cam=name, t=s["t"], jpg=base64.b64encode(b).decode()))

    def _loop(self):
        while not self.stop_ev.is_set():
            self.wake.wait(min(1.0, self.img_dt) if self.peek_cams else 1.0); self.wake.clear()   # at once on a change; heartbeat otherwise
            try:
                if self.s["state"] != "trial" or self.s.get("phase") in (None, "end"):   # recorder idle: peek ourselves
                    now = time.time()
                    for name, cam in self.peek_cams.items():
                        if now - self.t_frame.get(name, 0) >= self.img_dt:
                            try: self.frames[name] = cam.peek()[0]; self.t_frame[name] = now
                            except Exception: pass
                self._flush()
                time.sleep(0.02)                             # at most ~50 sends/s however often it is woken
            except Exception:
                pass                                          # never let the status thread die
        try: self._flush()
        except Exception: pass
