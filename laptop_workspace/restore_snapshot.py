"""Restore tracked snapshot into the expected workspace; never touches devices."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    destination = args.destination.resolve()
    expected_repo = destination / 'repos/grip'
    if expected_repo.resolve() != source.parent:
        parser.error('Clone this repository at <destination>/repos/grip first.')
    entries = json.loads((source / 'snapshot_manifest.json').read_text())
    pending = []
    for entry in entries:
        stored = (source / entry['stored']).resolve()
        target = (destination / entry['source']).resolve()
        if not stored.is_relative_to(source) or not target.is_relative_to(destination):
            raise ValueError('Snapshot path escapes its root')
        raw = stored.read_bytes()
        if stored.suffix == '.gz':
            raw = gzip.decompress(raw)
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise ValueError(f'Snapshot checksum mismatch: {stored}')
        if target.exists():
            if target.read_bytes() != raw:
                raise FileExistsError(f'Refusing to overwrite different existing file: {target}')
        else:
            pending.append((target, raw))
    for target, raw in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    print(f'Verified {len(entries)} files; restored {len(pending)}. No hardware accessed.')


if __name__ == '__main__':
    main()
