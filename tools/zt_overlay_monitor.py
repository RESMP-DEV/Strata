#!/usr/bin/env python3
"""Sample and analyse the ZeroTier overlay path from this Mac to one peer.

Need it answers: the overlay to a LAN peer drops for minutes while the LAN and other
members stay up, and `zerotier-cli` alone does not show whether the selected path is
carrying the network's frames. Replaces hand-run ping loops and by-eye reading of
`zerotier-cli peers`. `monitor` writes one JSON line per sample (overlay ping, LAN
ping, default interface, the kernel's route flags and ARP state for the peer's overlay
address, and the peer's path, link type and contact ages); `analyze` reports overlay
episodes, which selected path each result fell on, and the contact ages beside each
result. It records what it sees and concludes nothing about why a path fails. The
route and ARP fields need macOS. Read-only throughout.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ZTADDR = re.compile(r"^[0-9a-f]{10}$")
DARWIN = platform.system() == "Darwin"


def _run(cmd: list[str], timeout: float = 6.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def ping(addr: str) -> dict[str, Any]:
    """One ICMP echo; ok only when a reply carried a round-trip time."""
    try:
        p = _run(["ping", "-c", "1", "-W", "1000", addr])
    except (OSError, subprocess.TimeoutExpired):
        return {"ok": False, "rtt_ms": None}
    rtt = None
    for ln in p.stdout.splitlines():
        if "time=" in ln:
            with contextlib.suppress(ValueError):
                rtt = float(ln.split("time=")[1].split(" ms")[0])
    return {"ok": p.returncode == 0 and rtt is not None, "rtt_ms": rtt}


def default_interface() -> str | None:
    try:
        p = _run(["route", "-n", "get", "default"])
    except (OSError, subprocess.TimeoutExpired):
        return None
    for ln in p.stdout.splitlines():
        if ln.strip().startswith("interface:"):
            return ln.split(":", 1)[1].strip()
    return None


def parse_route_flags(text: str) -> str | None:
    for ln in text.splitlines():
        if ln.strip().startswith("flags:"):
            return ln.split(":", 1)[1].strip()
    return None


def parse_arp(text: str, addr: str) -> str:
    """The kernel's ARP entry for addr, or 'absent'."""
    for ln in text.splitlines():
        if f"({addr})" in ln:
            return " ".join(ln.split()[3:])[:90]
    return "absent"


def route_flags(addr: str) -> str | None:
    if not DARWIN:
        return None
    try:
        return parse_route_flags(_run(["route", "-n", "get", addr]).stdout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def arp_state(addr: str) -> str | None:
    if not DARWIN:
        return None
    try:
        return parse_arp(_run(["arp", "-an"]).stdout, addr)
    except (OSError, subprocess.TimeoutExpired):
        return None


def peers_row(text: str, node_id: str) -> dict[str, Any]:
    """One row of `zerotier-cli peers` for a node.

    ZeroTier 1.16 prints `<ztaddr> <ver> <role> <lat> <link> <lastTX> <lastRX> <path>`;
    older releases prefix each row with `200 listpeers` and print
    `<ztaddr> <path> <lat> <ver> <role>`, without link or contact ages. The address
    token is found by position so both read the same.
    """
    for ln in text.splitlines():
        t = ln.split()
        if len(t) < 5 or not ZTADDR.match(t[0]) and not (len(t) > 2 and ZTADDR.match(t[2])):
            continue
        if t[0] == node_id and len(t) >= 8:
            with contextlib.suppress(ValueError):
                return {
                    "role": t[2],
                    "latency_ms": int(t[3]),
                    "link": t[4],
                    "last_tx_ms_ago": int(t[5]),
                    "last_rx_ms_ago": int(t[6]),
                    "path": t[7],
                }
        if t[2] == node_id and len(t) >= 7:
            with contextlib.suppress(ValueError):
                return {
                    "role": t[6],
                    "latency_ms": int(t[4]),
                    "link": None,
                    "last_tx_ms_ago": None,
                    "last_rx_ms_ago": None,
                    "path": t[3],
                }
    return {"present": False}


def contacts(text: str, overlay: dict[str, str]) -> dict[str, Any]:
    """Contact with the network's controller, its planet and the peer."""
    return {name: peers_row(text, node) for name, node in overlay.items()}


def split_path(path: str | None) -> tuple[str | None, str | None]:
    if not path or "/" not in path:
        return path, None
    addr, _, port = path.rpartition("/")
    return addr, port


def monitor(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = {"controller": args.controller, "planet": args.planet, "peer": args.peer}
    end = time.time() + args.seconds
    n = 0
    with out.open("a") as f:
        while time.time() < end:
            n += 1
            rec: dict[str, Any] = {
                "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "n": n,
                "overlay": ping(args.overlay),
                "lan": ping(args.lan),
                "default_if": default_interface(),
                "route_flags": route_flags(args.overlay),
                "arp": arp_state(args.overlay),
            }
            try:
                rec["zt"] = contacts(_run(["zerotier-cli", "peers"]).stdout, ids)
            except (OSError, subprocess.TimeoutExpired) as error:
                rec["zt"] = {"error": str(error)[:120]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            time.sleep(max(0.0, end - time.time()) and args.interval)
    print(f"done {n}")
    return 0


def load(paths: list[str]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        for ln in Path(path).read_text().splitlines():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    rows.sort(key=lambda r: r.get("t", ""))
    return rows


def episodes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    start = rows[0]
    prev = rows[0]["overlay"]["ok"]
    for r in rows[1:] + [None]:
        ok = None if r is None else r["overlay"]["ok"]
        if ok != prev:
            out.append(
                {"overlay_ok": prev, "from": start["t"], "to": r["t"] if r else rows[-1]["t"]}
            )
            start, prev = r, ok
    return out


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Overlay episodes, the selected peer path under each result, and the contact ages."""

    def contact(r: dict[str, Any], who: str) -> dict[str, Any]:
        zt = r.get("zt") or {}
        # the peer's entry is the one that is neither the controller nor the planet
        if who == "peer":
            return (
                next(
                    (
                        v
                        for k, v in zt.items()
                        if k not in ("controller", "planet") and isinstance(v, dict)
                    ),
                    {},
                )
                or {}
            )
        return zt.get(who) or {}

    def path_of(r: dict[str, Any]) -> tuple[str | None, str | None]:
        return split_path(contact(r, "peer").get("path"))

    def age(r: dict[str, Any], who: str) -> float | None:
        v = contact(r, who).get("last_rx_ms_ago")
        return v / 1000.0 if isinstance(v, (int, float)) else None

    summary: dict[str, Any] = {
        "samples": len(rows),
        "from": rows[0]["t"] if rows else None,
        "to": rows[-1]["t"] if rows else None,
        "overlay_ok": sum(1 for r in rows if r["overlay"]["ok"]),
        "lan_ok": sum(1 for r in rows if r["lan"]["ok"]),
        "lan_failures": [r["t"] for r in rows if not r["lan"]["ok"]],
        "default_interfaces": sorted({r.get("default_if") for r in rows if r.get("default_if")}),
        "episodes": episodes(rows) if rows else [],
        "by_result": {},
    }
    for label, ok in (("overlay_ok", True), ("overlay_down", False)):
        sel = [r for r in rows if r["overlay"]["ok"] is ok]
        if not sel:
            continue
        entry: dict[str, Any] = {"n": len(sel)}
        entry["selected_peer_path_samples"] = [
            {"path": f"{a}/{p}" if a else None, "n": n}
            for (a, p), n in Counter(path_of(r) for r in sel).most_common()
        ]
        entry["route_reject_samples"] = sum(
            1 for r in sel if "REJECT" in (r.get("route_flags") or "")
        )
        entry["arp_incomplete_samples"] = sum(
            1 for r in sel if "incomplete" in (r.get("arp") or "")
        )
        for who in ("controller", "planet", "peer"):
            ages = [a for a in (age(r, who) for r in sel) if a is not None]
            if ages:
                entry[f"{who}_rx_s"] = {
                    "median": round(statistics.median(ages), 1),
                    "max": round(max(ages), 1),
                }
        summary["by_result"][label] = entry
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="verb", required=True)
    mon = sub.add_parser("monitor", help="sample the paths once a second and append JSON lines")
    mon.add_argument("--seconds", type=int, required=True)
    mon.add_argument("--out", required=True)
    mon.add_argument("--overlay", required=True, help="the peer's overlay address")
    mon.add_argument("--lan", required=True, help="the peer's LAN address")
    mon.add_argument("--peer", required=True, help="the peer's ZeroTier node address")
    mon.add_argument("--controller", default="45b6e887e2")
    mon.add_argument("--planet", default="778cde7190")
    mon.add_argument("--interval", type=float, default=1.0)
    ana = sub.add_parser("analyze", help="summarise one or more monitor logs")
    ana.add_argument("logs", nargs="+")
    ana.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.verb == "monitor":
        return monitor(args)
    summary = analyze(load(args.logs))
    if args.json:
        print(json.dumps(summary, indent=1))
        return 0
    print(f"samples {summary['samples']}  {summary['from']} to {summary['to']}")
    print(
        f"overlay ok {summary['overlay_ok']} of {summary['samples']} | lan ok {summary['lan_ok']}"
        f" | lan failures {len(summary['lan_failures'])}"
    )
    for e in summary["episodes"]:
        print(f"  episode overlay {'OK ' if e['overlay_ok'] else 'DOWN'} {e['from']} to {e['to']}")
    for label, e in summary["by_result"].items():
        print(
            f"  {label}: n={e['n']} route REJECT {e['route_reject_samples']}"
            f" arp incomplete {e['arp_incomplete_samples']}"
        )
        for p in e["selected_peer_path_samples"]:
            print(f"    selected peer path {p['path']}: {p['n']} samples")
        for who in ("controller", "planet", "peer"):
            if f"{who}_rx_s" in e:
                a = e[f"{who}_rx_s"]
                print(f"    {who} last receive s ago: median {a['median']} max {a['max']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
