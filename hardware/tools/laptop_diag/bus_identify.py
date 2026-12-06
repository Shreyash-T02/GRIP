"""READ-ONLY: list every servo on COM8 at every baud and print its identity registers. Nothing is written or moved.
1/345 follower servos so far: Max_Volt 8.0 V, Phase 12. The known 1/191 (old elbow): Max_Volt 12.0 V, Phase 76."""
from lerobot.motors.feetech import FeetechMotorsBus

for baud in (1_000_000, 500_000, 250_000, 115_200, 57_600):
    b = FeetechMotorsBus(port="COM8", motors={}); b._connect(handshake=False); b.set_baudrate(baud)
    ids = b.broadcast_ping() or {}
    ph, pk = b.port_handler, b.packet_handler
    for sid, model in sorted(ids.items()):
        R1 = lambda a: pk.read1ByteTxRx(ph, sid, a)[0]; R2 = lambda a: pk.read2ByteTxRx(ph, sid, a)[0]
        ph1, mv = R1(18), R1(14) / 10
        guess = "1/345-like" if (ph1, mv) == (12, 8.0) else ("1/191-like (old elbow profile)" if (ph1, mv) == (76, 12.0) else "UNKNOWN profile")
        print(f"baud {baud:7d}  id {sid}  model {model}  phase {ph1:3d}  max_volt {mv:4.1f}  P {R1(21)}  "
              f"min_startup {R2(24)}  prot_cur {R2(28)}  homing {R2(31)}  torque {R1(40)}  pos {R2(56) & 4095}  "
              f"{R1(62) / 10} V  {R1(63)} C   -> {guess}")
    ph.closePort()
print("scan done")
