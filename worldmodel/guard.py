"""Registration guard for Part B scripts that touch internal Alkatt closes (splits/protocol_wm.json, gates).

Internal closes may only be imagined / evaluated by scripts whose sha256 is listed in a REGISTERED amendment
(splits/protocol_wm_amend*.json, key "script_sha256") committed before the run. External sets are not guarded.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INTERNAL = {"actS", "smolS", "actU", "act100U"}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def registered_hashes():
    out = {}
    for f in sorted((ROOT / "splits").glob("protocol_wm_amend*.json")):
        a = json.loads(f.read_text())
        if str(a.get("status", "")).startswith("REGISTERED"):
            out.update(a.get("script_sha256", {}))
    return out


def require_registered(sets, *scripts):
    """Exit unless every script is registered with its current hash, when any set is internal."""
    if not set(sets) & INTERNAL: return
    reg = registered_hashes()
    bad = [s for s in scripts if reg.get(str(Path(s).resolve().relative_to(ROOT))) != sha(s)]
    if bad:
        raise SystemExit(f"GUARD: internal closes need registered scripts; not registered with the current hash: {bad}")
