"""Servo supply-voltage guard used by RealIO during motion (MuJoCo- and LeRobot-free, unit-tested).

Why not a plain threshold: wrist_roll (ID 5) reports isolated 6.2-6.4 V samples while the other servos read
7.2-7.3 V, with torque off and zero current. In 15k logged samples every low value was a single sample that
cleared within ~2 ms, and the gripper (downstream on the power chain) read normal in the same sync read, so it
is a sensing glitch, not a rail drop (laptop_workspace/docs/voltage-dip-investigation.md). A one-sample cutoff
stops every run; lowering the cutoff would also hide real sags. This guard aborts on:

  1. supply sag    median over all servos < low_v                        (immediate)
  2. hard floor    any servo < hard_floor_v                              (immediate)
  3. sustained     one servo outside [low_v, high_v] for >= sustain_s    (one bad sample never aborts)

and logs every tolerated outlier.
"""
import statistics, time


class VoltageError(RuntimeError):
    pass


class VoltageGuard:
    DEFAULTS = dict(low_v=6.5, high_v=8.0, hard_floor_v=5.5, sustain_s=0.3, check_every=3)

    def __init__(self, cfg=None, clock=time.monotonic, log=None):
        c = {**self.DEFAULTS, **{k: v for k, v in (cfg or {}).items() if not k.startswith("_")}}
        self.low_v, self.high_v, self.hard_floor_v = float(c["low_v"]), float(c["high_v"]), float(c["hard_floor_v"])
        self.sustain_s, self.check_every = float(c["sustain_s"]), int(c["check_every"])
        self.clock, self.log = clock, log
        self.bad_since = {}            # motor -> time of first out-of-range sample in the current run of them
        self.events = []               # tolerated outliers and the abort, as dicts (also passed to log)

    @property
    def pending(self):
        """True while some servo is out of range but not yet for sustain_s: the caller should re-read soon."""
        return bool(self.bad_since)

    def _event(self, **e):
        self.events.append(e)
        if self.log: self.log(e)

    def check(self, volts):
        """volts: {motor: V} from ONE bus read. Raises VoltageError on abort; returns None otherwise."""
        now = self.clock()
        med = statistics.median(volts.values())
        if med < self.low_v:
            self._event(t=now, kind="abort_sag", median=med, volts=dict(volts))
            raise VoltageError(f"supply sag: median servo voltage {med:.2f} V < {self.low_v} V {volts}")
        for m, v in volts.items():
            if v < self.hard_floor_v:
                self._event(t=now, kind="abort_floor", motor=m, v=v, median=med)
                raise VoltageError(f"{m} {v:.2f} V < hard floor {self.hard_floor_v} V")
            if self.low_v <= v <= self.high_v:
                self.bad_since.pop(m, None); continue
            t0 = self.bad_since.setdefault(m, now)
            if now - t0 >= self.sustain_s:
                self._event(t=now, kind="abort_sustained", motor=m, v=v, median=med, for_s=now - t0)
                raise VoltageError(f"{m} {v:.2f} V outside [{self.low_v}, {self.high_v}] V for {now - t0:.2f} s")
            self._event(t=now, kind="outlier", motor=m, v=v, median=med)
