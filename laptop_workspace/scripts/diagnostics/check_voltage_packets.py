"""Read-only packet audit; never enables torque or changes registers."""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/calibration'))
from pose_sequence import Hardware, load_cfg, atomic_json


def main():
    folder = ROOT / 'config/calibration/verified_20261128T031737Z'
    hw = Hardware(load_cfg(folder / 'rebuilt/cell.json'),
                  json.loads((folder / 'grip_so101_follower.json').read_text()), None)
    bus = hw.bus
    report = {'mode': 'read_only_torque_off', 'samples': []}
    packets = []
    original_rx = bus.packet_handler.rxPacket

    def receive(port):
        packet, result = original_rx(port)
        packets.append({'bytes': list(packet), 'result': result})
        return packet, result

    try:
        hw.connect()
        bus.packet_handler.rxPacket = receive
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            if any(bus.sync_read('Torque_Enable', normalize=False).values()):
                raise RuntimeError('Torque is on; stopping read-only audit')
            for mode in ('sync', 'direct', 'block'):
                packets.clear()
                sample = {'time': time.time(), 'mode': mode}
                if mode == 'sync':
                    sample['values'] = bus.sync_read('Present_Voltage', normalize=False)
                else:
                    start, length = (62, 1) if mode == 'direct' else (56, 15)
                    data, result, error = bus.packet_handler.readTxRx(bus.port_handler, 5, start, length)
                    sample.update(data=data, result=result, error=error)
                    if result != 0 or error or len(data) != length:
                        raise RuntimeError(f'Invalid {mode} reply: {sample}')
                    sample['values'] = {'wrist_roll': data[62 - start]}
                sample['packets'] = list(packets)
                report['samples'].append(sample)
            time.sleep(.02)
        report['torque_off'] = not any(bus.sync_read('Torque_Enable', normalize=False).values())
    except BaseException as exc:
        report['error'] = str(exc)
    finally:
        bus.packet_handler.rxPacket = original_rx
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
        out = ROOT / 'logs/diagnostics' / ('voltage_packets_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json')
        atomic_json(out, report)
        summary = {k: v for k, v in report.items() if k != 'samples'}
        summary.update(file=str(out), samples=len(report['samples']))
        for mode in ('sync', 'direct', 'block'):
            samples = [s for s in report['samples'] if s['mode'] == mode]
            values = [s['values']['wrist_roll'] for s in samples]
            summary[mode] = {'range_raw': [min(values), max(values)] if values else [],
                             'low_samples': [s for s in samples if s['values']['wrist_roll'] < 65]}
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
