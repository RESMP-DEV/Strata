#!/usr/bin/env python3
"""Artifact-placement domain logic: which artifact classes may live on which device.

This is the library half of the artifact-placement guard. It owns the vocabulary, the
path-to-device resolution, the artifact-class inference, and the policy and declaration
validation. It never walks the tree and never prints: run `scripts/check_artifact_placement.py`.

The rule is structural, not a word list. A unit violates the guard when it names a concrete
absolute path that resolves to a rotational device and the path's artifact class is not in
that device's allow list, and the unit's own section carries no `strata_artifact_placement`
declaration naming the pair. Media, cold archives, and append-only logs belong on the HDD;
model shards, PLE tables, offload folders, calibration scratch, and inference caches do not.

Contract:
    python3 scripts/check_artifact_placement.py            # exit 0 clean, 1 with violations

Worked example:
    python3 scripts/check_artifact_placement.py --config /path/to/server.json

Anti-pattern this guard exists to stop:
    offload_folder = offload_folder or "/mnt/resmp-24tb/rco-offload"
    # a GPU job's scratch on a rotational HDD
"""

from __future__ import annotations

import json
import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "scripts" / "storage_device_manifest.json"
POLICY_PATH = ROOT / "scripts" / "artifact_placement_policy.json"
POLICY_SCHEMA = "strata-artifact-placement-policy-v1"
DECLARATION_KEY = "strata_artifact_placement"

# Artifact classes, most specific first is irrelevant here because classification is by rule
# order, but the tuple is the closed vocabulary a policy row may name.
ARTIFACT_CLASSES = (
    "serving-model",
    "training-scratch",
    "inference-cache",
    "media",
    "cold-archive",
    "logs",
    "unknown",
)
REQUIRED_DECLARATION_KEYS = ("device_key", "artifact_class")

# Ordered (pattern, class) rules. First match wins, so the specific families come first and
# the fallback never does. Patterns are matched against the normalized lowercased path.
_CLASS_RULES: tuple[tuple[str, str], ...] = (
    (r"/torrents?/", "media"),
    (r"/jellyfin", "media"),
    (r"/media/", "media"),
    (r"/archives?/", "cold-archive"),
    (r"backup", "cold-archive"),
    (r"/cold-storage/", "cold-archive"),
    (r"\.log$", "logs"),
    (r"/logs?/", "logs"),
    (r"/hf-weights/", "serving-model"),
    (r"/models?/", "serving-model"),
    (r"\.gguf$", "serving-model"),
    (r"\.safetensors$", "serving-model"),
    (r"/pack-iq/", "serving-model"),
    (r"expert-profile", "serving-model"),
    (r"/tokenizer", "serving-model"),
    (r"offload", "training-scratch"),
    (r"scratch", "training-scratch"),
    (r"builds", "training-scratch"),
    (r"/rco-", "training-scratch"),
    (r"calibration", "training-scratch"),
    (r"/checkpoints?/", "training-scratch"),
    (r"[-/]kv", "inference-cache"),
    (r"sessions?", "inference-cache"),
)

# Config flags whose value is a path, mapped to the artifact class that path serves.
CONFIG_FLAG_CLASSES: dict[str, str] = {
    "--native": "serving-model",
    "--ple-gguf": "serving-model",
    "--pack": "serving-model",
    "--expert-profile": "serving-model",
    "--tokenizer": "serving-model",
    "--model": "serving-model",
    "--offload-folder": "training-scratch",
    "--cache-dir": "training-scratch",
}

# A token that looks like an absolute POSIX path. Deliberately permissive: resolution, not
# extraction, decides whether it matters.
_PATH_TOKEN = re.compile(r"/[A-Za-z0-9._~+@/-]+")


def _norm(path: str) -> str:
    """Normalize a path string without touching the filesystem."""
    return posixpath.normpath(path)


def _match_len(prefix: str, path: str) -> int:
    """Length of `prefix` when it is a path-segment prefix of `path`, else 0.

    Segment-aware: `/mnt/optane` matches `/mnt/optane/x` but never `/mnt/optane_fake/x`.
    """
    p = _norm(prefix)
    if p == "/":
        return 1 if path.startswith("/") else 0
    if path == p:
        return len(p)
    if path.startswith(p + "/"):
        return len(p)
    return 0


def manifest() -> dict:
    """The storage-device manifest, or `{}` when it is missing or malformed."""
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def policy() -> dict:
    """The placement policy, or `{}` when it is missing or malformed."""
    try:
        return json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _devices(doc: dict | None = None, host: str | None = None) -> dict:
    """The device table for one host.

    Host selection is mandatory, not cosmetic: B550 and Tetra both mount a device at
    `/mnt/optane`, so a bare path cannot be resolved to a device without knowing which host
    it is on. An unknown host yields an empty table rather than falling back to another
    host's devices.
    """
    full = doc if doc is not None else manifest()
    selected = host or full.get("default_host")
    return {
        key: value
        for key, value in (full.get("devices") or {}).items()
        if isinstance(value, dict) and value.get("host") == selected
    }


def _prefixes(entry: dict) -> list[tuple[str, int]]:
    """(prefix, priority) pairs for one device: mounts outrank path-like aliases on a tie."""
    out: list[tuple[str, int]] = []
    for mount in entry.get("mounts") or []:
        if isinstance(mount, str) and mount.startswith("/"):
            out.append((mount, 1))
    for alias in entry.get("aliases") or []:
        if isinstance(alias, str) and alias.startswith("/"):
            out.append((alias, 0))
    return out


def resolve_device(
    path: str, doc: dict | None = None, host: str | None = None
) -> tuple[str | None, int]:
    """Resolve an absolute path string to a manifest device key by longest prefix.

    Mounts and path-like aliases are both candidates; a mount wins a tie in length. Prose
    aliases never participate. The root mount `/` matches every absolute path, so the alias
    stage must still be consulted whenever it yields a strictly longer match, otherwise
    `/mnt/weights/...` would resolve to the root NVMe and every HDD placement would pass.
    """
    if not isinstance(path, str) or not path.startswith("/"):
        return None, 0
    norm = _norm(path)
    best: tuple[str | None, int, int] = (None, 0, -1)
    for key, entry in _devices(doc, host).items():
        if not isinstance(entry, dict):
            continue
        for prefix, priority in _prefixes(entry):
            length = _match_len(prefix, norm)
            if length == 0:
                continue
            if length > best[1] or (length == best[1] and priority > best[2]):
                best = (key, length, priority)
    return best[0], best[1]


def classify_path(path: str) -> str:
    """Infer the artifact class a path serves, or `"unknown"` when nothing matches."""
    if not isinstance(path, str):
        return "unknown"
    norm = _norm(path).lower()
    for pattern, cls in _CLASS_RULES:
        if re.search(pattern, norm):
            return cls
    return "unknown"


def paths_in(unit: str) -> list[str]:
    """Absolute POSIX path tokens that appear in one unit of text."""
    return [m.group(0) for m in _PATH_TOKEN.finditer(unit)]


def is_placement_claim(unit: str, doc: dict | None = None, host: str | None = None) -> bool:
    """True when a unit names a concrete placement on a guarded device.

    A bare mount root is not a placement: it names a device, not an artifact on it, so the path
    must carry at least one segment beyond the matched prefix. A placement on an unguarded
    device can never violate the policy, so it is not a claim this guard reasons about.
    """
    for raw in paths_in(unit):
        key, length = resolve_device(raw, doc, host)
        if key is None or length == 0 or not is_guarded(key, doc, host):
            continue
        if len(_norm(raw)) > length + 1:
            return True
    return False


def placements_in(
    unit: str, doc: dict | None = None, host: str | None = None
) -> list[tuple[str, str, str]]:
    """(path, device_key, artifact_class) for every concrete placement a unit names."""
    out: list[tuple[str, str, str]] = []
    for raw in paths_in(unit):
        key, length = resolve_device(raw, doc, host)
        if key is None or length == 0:
            continue
        if len(_norm(raw)) <= length + 1:
            continue
        out.append((raw, key, classify_path(raw)))
    return out


def config_placements(
    doc: dict, manifest_doc: dict | None = None, host: str | None = None
) -> list[tuple[str, str, str]]:
    """(path, device_key, artifact_class) for the path-valued flags of a serving config.

    A config's `args` array is the authoritative statement of what a lane actually opens, so
    the class comes from the flag rather than from the path's shape. The host comes from the
    config's own top-level `host` key when present, because a path alone cannot say.
    """
    host = host or doc.get("host")
    args = doc.get("args")
    if not isinstance(args, list):
        return []
    out: list[tuple[str, str, str]] = []
    for i, token in enumerate(args):
        cls = CONFIG_FLAG_CLASSES.get(token) if isinstance(token, str) else None
        if cls is None or i + 1 >= len(args):
            continue
        value = args[i + 1]
        if not isinstance(value, str) or not value.startswith("/"):
            continue
        key, _ = resolve_device(value, manifest_doc, host)
        out.append((value, key or "", cls))
    return out


def is_guarded(device_key: str, doc: dict | None = None, host: str | None = None) -> bool:
    """True when the device's placement is restricted.

    A device is guarded when it is rotational, or when the manifest marks it
    `placement_enforced`. The second flag exists so a fast device like the Optane can be
    managed without lying that 3D XPoint is rotational: its placement is restricted because
    bulk cold data does not belong on a premium low-latency device, not because it is slow.
    """
    entry = _devices(doc, host).get(device_key)
    if not isinstance(entry, dict):
        return False
    return bool(entry.get("rotational") or entry.get("placement_enforced"))


def allowed(device_key: str, artifact_class: str, policy_doc: dict | None = None) -> bool:
    """True when the policy permits `artifact_class` on `device_key`."""
    allow = (policy_doc if policy_doc is not None else policy()).get("allow") or {}
    row = allow.get(device_key)
    return isinstance(row, list) and artifact_class in row


def _all_devices(doc: dict | None = None) -> dict:
    """Every device across every host, for validating a policy that may span hosts."""
    full = doc if doc is not None else manifest()
    return {
        key: value for key, value in (full.get("devices") or {}).items() if isinstance(value, dict)
    }


def declaration_errors(decl: object, doc: dict | None = None, host: str | None = None) -> list[str]:
    """Validate one `strata_artifact_placement` declaration. Empty list means clean.

    Every error string begins with its rule code so the checker can split the code out.
    The device must exist on the selected host.
    """
    if not isinstance(decl, dict):
        return ["P4 declaration is not an object"]
    errors: list[str] = []
    for key in REQUIRED_DECLARATION_KEYS:
        if decl.get(key) in (None, ""):
            errors.append(f"P4 declaration is missing {key}")
    devices = _devices(doc, host)
    key = decl.get("device_key")
    if key not in (None, "") and key not in devices:
        errors.append(f"P4 device_key {key!r} is not in the manifest")
    entry = devices.get(key)
    if isinstance(entry, dict):
        if (entry.get("identity") or {}).get("status") != "established":
            errors.append(f"P4 device {key} identity is not established")
        media = decl.get("media_class")
        if media is not None and media != entry.get("media_class"):
            errors.append(
                f"P4 media_class {media} disagrees with the manifest entry "
                f"{entry.get('media_class')} for {key}"
            )
        rotational = decl.get("rotational")
        if rotational is not None and bool(rotational) != bool(entry.get("rotational")):
            errors.append(
                f"P4 rotational {rotational} disagrees with the manifest entry "
                f"{entry.get('rotational')} for {key}"
            )
    cls = decl.get("artifact_class")
    if cls not in (None, "") and cls not in ARTIFACT_CLASSES:
        errors.append(f"P4 artifact_class {cls!r} is not a known class")
    if key not in (None, "") and cls not in (None, "") and not allowed(str(key), str(cls)):
        errors.append(f"P4 policy does not allow {cls} on {key}")
    return errors


def policy_errors(doc: dict | None = None) -> list[str]:
    """Validate the placement policy itself. Empty list means clean."""
    pol = doc if doc is not None else policy()
    if not isinstance(pol, dict) or not pol:
        return ["P5 policy is missing or not a JSON object"]
    errors: list[str] = []
    if pol.get("schema") != POLICY_SCHEMA:
        errors.append(f"P5 policy schema is {pol.get('schema')!r}, not {POLICY_SCHEMA!r}")
    allow = pol.get("allow")
    if not isinstance(allow, dict):
        errors.append("P5 policy allow is not an object")
        return errors
    devices = _all_devices()
    for key, classes in allow.items():
        entry = devices.get(key)
        if not isinstance(entry, dict):
            errors.append(f"P2 allow row names device {key!r} which is not in the manifest")
            continue
        if (entry.get("identity") or {}).get("status") != "established":
            errors.append(f"P3 allow row names device {key!r} whose identity is not established")
        if not isinstance(classes, list):
            errors.append(f"P5 allow row for {key!r} is not a list")
            continue
        for cls in classes:
            if cls not in ARTIFACT_CLASSES:
                errors.append(f"P5 allow row for {key!r} names unknown class {cls!r}")
    return errors


if __name__ == "__main__":
    raise SystemExit(f"{Path(__file__).name} is a library; run scripts/check_artifact_placement.py")
