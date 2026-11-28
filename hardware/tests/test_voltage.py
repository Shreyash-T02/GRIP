"""No-hardware tests of the voltage guard (grip_live/voltage.py) and its use in RealIO.write_raw."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grip_live.voltage import VoltageGuard, VoltageError
from grip_live.io_real import RealIO

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def volts(**over):
    v = {m: 7.3 for m in MOTORS}; v["gripper"] = 7.2; v.update(over); return v


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.clk = Clock(); self.g = VoltageGuard(clock=self.clk)

    def feed(self, seq, dt=0.033):
        for v in seq:
            self.g.check(v); self.clk.t += dt

    def test_normal_is_silent(self):
        self.feed([volts()] * 100)
        self.assertEqual(self.g.events, []); self.assertFalse(self.g.pending)

    def test_single_dip_logged_not_fatal(self):
        # the observed wrist_roll pattern: one 6.2 V sample, then normal again
        self.feed([volts()] * 10 + [volts(wrist_roll=6.2)] + [volts()] * 10)
        self.assertEqual([e["kind"] for e in self.g.events], ["outlier"])
        self.assertEqual(self.g.events[0]["motor"], "wrist_roll"); self.assertFalse(self.g.pending)

    def test_repeated_isolated_dips_never_accumulate(self):
        self.feed(([volts()] * 5 + [volts(wrist_roll=6.3)]) * 50)
        self.assertTrue(all(e["kind"] == "outlier" for e in self.g.events))

    def test_pending_after_dip(self):
        self.g.check(volts(wrist_roll=6.2)); self.assertTrue(self.g.pending)
        self.g.check(volts()); self.assertFalse(self.g.pending)

    def test_sustained_dip_aborts(self):
        with self.assertRaises(VoltageError):
            self.feed([volts(wrist_roll=6.2)] * 20)          # 0.3 s reached after ~10 samples
        self.assertEqual(self.g.events[-1]["kind"], "abort_sustained")
        self.assertGreaterEqual(self.clk.t, 0.3 - 1e-9)

    def test_sustained_overvoltage_aborts(self):
        with self.assertRaises(VoltageError):
            self.feed([volts(shoulder_lift=8.4)] * 20)

    def test_bus_sag_aborts_immediately(self):
        with self.assertRaises(VoltageError):
            self.g.check({m: 6.3 for m in MOTORS})
        self.assertEqual(self.g.events[-1]["kind"], "abort_sag")

    def test_hard_floor_aborts_immediately(self):
        with self.assertRaises(VoltageError):
            self.g.check(volts(wrist_roll=5.0))
        self.assertEqual(self.g.events[-1]["kind"], "abort_floor")

    def test_cfg_doc_keys_ignored(self):
        g = VoltageGuard({"_doc": "x", "low_v": 6.0, "check_every": 5})
        self.assertEqual((g.low_v, g.check_every, g.sustain_s), (6.0, 5, 0.3))


class Bus:
    def __init__(self, seq): self.seq, self.reads = list(seq), 0
    def sync_read(self, name, normalize=True):
        assert name == "Present_Voltage" and normalize is False
        self.reads += 1; v = self.seq.pop(0) if self.seq else volts()
        return {m: round(x * 10) for m, x in v.items()}


def fake_io(seq, clock):
    io = RealIO.__new__(RealIO)                              # no hardware: skip __init__
    io.robot = SimpleNamespace(bus=Bus(seq), sent=[]); io.robot.send_action = io.robot.sent.append
    io.vguard = VoltageGuard(clock=clock); io._nwrite = 0
    return io


class RealIOTests(unittest.TestCase):
    def test_checks_every_third_command(self):
        io = fake_io([], Clock())
        for _ in range(9): io.write_raw([0] * 5, 50)
        self.assertEqual(io.robot.bus.reads, 3); self.assertEqual(len(io.robot.sent), 9)

    def test_rechecks_every_command_while_pending_then_relaxes(self):
        io = fake_io([volts(wrist_roll=6.2)], Clock())
        for _ in range(3): io.write_raw([0] * 5, 50)          # 3rd command reads the dip -> pending
        for _ in range(2): io.write_raw([0] * 5, 50)          # 4th re-reads (normal), 5th skips
        self.assertEqual(io.robot.bus.reads, 2); self.assertEqual(len(io.robot.sent), 5)

    def test_sag_blocks_the_command(self):
        io = fake_io([{m: 6.0 for m in MOTORS}], Clock())
        io.write_raw([0] * 5, 50); io.write_raw([0] * 5, 50)
        with self.assertRaises(VoltageError): io.write_raw([0] * 5, 50)
        self.assertEqual(len(io.robot.sent), 2)                # the 3rd command was never sent


if __name__ == "__main__":
    unittest.main()
