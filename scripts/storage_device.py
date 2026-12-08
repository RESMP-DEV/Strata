#!/usr/bin/env python3
"""The one authority for which physical device a storage measurement ran on.

CONTRACT: any throughput, bandwidth, latency, IOPS or tok/s claim for this machine cites a
`device_key` from `scripts/storage_device_manifest.json` in a `strata_storage_measurement`
declaration. The key resolves to a model, serial, and empirically grounded `media_identity`, so a
later reader can distinguish 3D XPoint Optane, NAND flash, and rotational HDD without trusting
third-party reseller listings or stale prose.

Replaces the hand-rolled pattern of writing a tok/s number into an evidence file with no record of
which drive produced it, and blocks unprobed specific media-class assertions in the manifest that
lack primary silicon identity and a physical latency discriminator.

Worked example:
    from storage_device import is_storage_claim, manifest_errors, declaration_errors
    assert is_storage_claim("decode 117.1 tok/s from the n-gram table on the NVMe")
    assert not is_storage_claim("PCIe Gen3 x4 at 2.92 GB/s host to device")

Anti-pattern this module exists to stop:
    tok_s = 4059.5        # recorded with no device, so nobody can tell Optane, NAND, and HDD apart
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "scripts" / "storage_device_manifest.json"
MANIFEST_SCHEMA = "strata-storage-device-manifest-v1"
DECLARATION_KEY = "strata_storage_measurement"
MEDIA_CLASSES = (
    "hdd-rotational",
    "flash-tlc",
    "flash-mlc",
    "flash-qlc",
    "flash-3d-nand",
    "3d-xpoint",
    "unknown",
)
SPECIFIC_MEDIA_CLASSES = ("3d-xpoint", "flash-tlc", "flash-mlc", "flash-qlc")
OPTANE_PCI_IDS = ("8086:2700", "8086:2701", "8086:2702")
IDENTITY_STATUSES = ("established", "unestablished")
MEDIA_IDENTITY_STATUSES = ("measured", "unverified")

#: A storage-quantity metric, in prose or as a JSON key.
_METRIC_VALUE = re.compile(
    r"\b\d[\d,.]*\s*(?:GB/s|GiB/s|MB/s|MiB/s|KB/s|KiB/s|Gb/s|GBps|MiBps"
    r"|tok/s|tokens? per second|ns|us|µs|ms)\b",
    re.IGNORECASE,
)
_METRIC_KEY = re.compile(
    r"(?:bandwidth|throughput|iops|latency|_mib_s|_gb_s|tok_s|read_rate|copy_rate|_bytes_per_s)",
    re.IGNORECASE,
)
#: A named storage medium.
_MEDIUM = re.compile(
    r"\b(?:SSD|NVMe|nvme\d*n?\d*|HDD|rotational|drive|disk|/dev/nvme\d|/dev/sd[a-z]|--ple-io)\b",
    re.IGNORECASE,
)
#: A non-storage substrate: its presence in the same unit means the metric is not about a drive.
_SUBSTRATE_VETO = re.compile(
    r"\b(?:PCIe|host->device|host-to-device|H2D|pcie_frac|Gen3 x4|Gen4 x16|Gen5 x4"
    r"|LAN|rsync|ZeroTier|https?://|download|upload|HBM|GPU|CUDA)\b",
    re.IGNORECASE,
)
#: The unit explicitly says the disk was not involved.
_NEGATION_VETO = re.compile(
    r"\b(?:disk was not involved|independent of NVMe|no disk"
    r"|without the disk|did not touch the disk)\b",
    re.IGNORECASE,
)


def manifest() -> dict:
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def device(key: str) -> dict | None:
    return (manifest().get("devices") or {}).get(key)


def is_storage_claim(text: str) -> bool:
    """True when `text` states a storage-quantity metric and names a storage medium."""
    if _NEGATION_VETO.search(text):
        return False
    if _SUBSTRATE_VETO.search(text):
        return False
    return bool(_METRIC_VALUE.search(text) or _METRIC_KEY.search(text)) and bool(
        _MEDIUM.search(text)
    )


def declaration_errors(decl: dict) -> list[str]:
    """Validate one `strata_storage_measurement` declaration. Empty list means clean.

    Rules:
      D1  the declaration names no device_key
      D2  the device_key is not in the manifest
      D3  the device_key resolves to an entry whose identity is not established
      D4  media_class or rotational disagrees with the manifest entry
    """
    errors: list[str] = []
    key = decl.get("device_key")
    if not key or not isinstance(key, str):
        return [f"D1 {DECLARATION_KEY} names no device_key"]
    entry = device(key)
    if entry is None:
        return [f"D2 device_key {key} is not in {MANIFEST_PATH.name}; record the device first"]
    if (entry.get("identity") or {}).get("status") != "established":
        errors.append(
            f"D3 device_key {key} resolves to a device whose identity is not established; "
            "capture its model and serial before citing it"
        )
    media = decl.get("media_class")
    if media is not None and media != entry.get("media_class"):
        errors.append(
            f"D4 media_class {media} disagrees with the manifest entry "
            f"{entry.get('media_class')} for {key}"
        )
    rotational = decl.get("rotational")
    if rotational is not None and bool(rotational) != bool(entry.get("rotational")):
        errors.append(
            f"D4 rotational {rotational} disagrees with the manifest entry "
            f"{entry.get('rotational')} for {key}"
        )
    return errors


def _measured_latency_us(discriminator: dict) -> float | None:
    for field in ("qd1_4k_randread_p50_us", "qd1_4k_randread_mean_us"):
        raw = discriminator.get(field)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            return float(raw)
    return None


def manifest_errors(doc: dict) -> list[str]:
    """D6: the manifest itself is well formed and empirically grounded."""
    errors: list[str] = []
    if doc.get("schema") != MANIFEST_SCHEMA:
        errors.append(f"D6 manifest schema is {doc.get('schema')!r}, not {MANIFEST_SCHEMA!r}")
    seen_serials: dict[str, str] = {}
    for key, entry in (doc.get("devices") or {}).items():
        unestablished = (entry.get("identity") or {}).get("status") == "unestablished"
        for field in ("model", "serial", "media_class", "rotational"):
            if entry.get(field) in (None, "") and not unestablished:
                errors.append(f"D6 device {key} is missing {field}")
        media_class = entry.get("media_class")
        if media_class not in MEDIA_CLASSES:
            errors.append(f"D6 device {key} has unknown media_class {media_class!r}")
        if (entry.get("identity") or {}).get("status") not in IDENTITY_STATUSES:
            errors.append(f"D6 device {key} has unknown identity status")

        media_id = entry.get("media_identity")
        if not isinstance(media_id, dict):
            errors.append(f"D6 device {key} is missing media_identity")
        else:
            media_status = media_id.get("status")
            if media_status not in MEDIA_IDENTITY_STATUSES:
                errors.append(f"D6 device {key} has unknown media_identity status {media_status!r}")
            elif media_status == "unverified":
                if media_class in SPECIFIC_MEDIA_CLASSES:
                    errors.append(
                        f"D6 device {key} claims specific media_class {media_class!r} with "
                        "media_identity.status='unverified'; probe primary silicon ID and latency "
                        "discriminator first or set media_class to 'unknown'/'flash-3d-nand'"
                    )
            else:
                primary_id = str(media_id.get("primary_id") or "").strip()
                evidence = media_id.get("evidence") or []
                discriminator = media_id.get("discriminator")
                if not primary_id:
                    errors.append(
                        f"D6 device {key} media_identity.status='measured' lacks primary_id"
                    )
                if not isinstance(evidence, list) or not evidence:
                    errors.append(
                        f"D6 device {key} media_identity.status='measured' lacks evidence"
                    )
                if (
                    not isinstance(discriminator, dict)
                    or _measured_latency_us(discriminator) is None
                ):
                    errors.append(
                        f"D6 device {key} media_identity.status='measured' lacks a numeric "
                        "qd1_4k_randread_p50_us or qd1_4k_randread_mean_us discriminator"
                    )
                else:
                    lat_us = _measured_latency_us(discriminator)
                    pci_id = str(entry.get("pci_vendor_device") or "").lower().strip()
                    if pci_id in OPTANE_PCI_IDS and media_class != "3d-xpoint":
                        errors.append(
                            f"D6 device {key} has Optane PCI ID {pci_id} but "
                            f"media_class={media_class!r}; Intel 8086:2700/2701/2702 controllers "
                            "are 3d-xpoint"
                        )
                    if media_class == "3d-xpoint" and lat_us > 35.0:
                        errors.append(
                            f"D6 device {key} claims 3d-xpoint with QD1 4K randread "
                            f"{lat_us:.2f} us (>35 us)"
                        )

        serial = entry.get("serial")
        if serial:
            if serial in seen_serials:
                errors.append(
                    f"D6 serial {serial} appears on both {seen_serials[serial]} and {key}"
                )
            seen_serials[serial] = key
    return errors


def find_declarations(text: str, path: Path) -> list[tuple[int, dict]]:
    """Every `strata_storage_measurement` object in the artifact, as (1-based line, object)."""
    out: list[tuple[int, dict]] = []
    if path.suffix == ".json":
        try:
            tree = json.loads(text)
        except json.JSONDecodeError:
            return out
        for node in _walk(tree):
            if isinstance(node, dict) and DECLARATION_KEY in node:
                value = node[DECLARATION_KEY]
                if isinstance(value, dict):
                    out.append((1, value))
        return out
    fence = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)
    for match in fence.finditer(text):
        block = match.group(1)
        if DECLARATION_KEY not in block:
            continue
        try:
            tree = json.loads(block)
        except json.JSONDecodeError:
            continue
        line = text.count("\n", 0, match.start(1)) + 1
        for node in _walk(tree):
            if isinstance(node, dict) and DECLARATION_KEY in node:
                value = node[DECLARATION_KEY]
                if isinstance(value, dict):
                    out.append((line, value))
    return out


def _walk(node: object) -> list[object]:
    out: list[object] = []
    if isinstance(node, dict):
        out.append(node)
        for value in node.values():
            out.extend(_walk(value))
    elif isinstance(node, list):
        for value in node:
            out.extend(_walk(value))
    return out


if __name__ == "__main__":
    raise SystemExit(f"{Path(__file__).name} is a library; run scripts/check_storage_device.py")
