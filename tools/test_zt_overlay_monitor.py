#!/usr/bin/env python3
"""Unit tests for tools/zt_overlay_monitor.py: both peer-row formats, the route and
ARP parsers, and the analysis on a synthetic log where the overlay result follows
the selected path."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("zt_overlay_monitor", TOOLS / "zt_overlay_monitor.py")
assert SPEC is not None and SPEC.loader is not None
ZT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ZT)

NEW_FORMAT = """200 peers
<ztaddr>   <ver>  <role> <lat> <link>   <lastTX> <lastRX> <path>
11695746d7 1.16.2 LEAF       0 DIRECT   582      575      192.168.1.171/61682
45b6e887e2 1.16.2 LEAF      -1 DIRECT   13553    13453    35.208.205.102/21051
778cde7190 -      PLANET    99 DIRECT   54878    145306   103.195.103.66/9993
"""
OLD_FORMAT = """200 listpeers <ztaddr> <path> <latency> <version> <role>
200 listpeers 11695746d7 192.168.1.250/9993 0 1.16.2 LEAF
200 listpeers 45b6e887e2 35.208.205.102/21051 151 1.16.2 LEAF
"""


def row(t: str, ok: bool, lan: bool, path: str | None) -> dict:
    return {
        "t": t,
        "n": 0,
        "overlay": {"ok": ok, "rtt_ms": 3.0 if ok else None},
        "lan": {"ok": lan, "rtt_ms": 3.0},
        "default_if": "en0",
        "route_flags": "<UP,HOST,REJECT>" if not ok else "<UP,HOST>",
        "arp": "(incomplete)" if not ok else "aa:bb",
        "zt": {
            "controller": {"last_rx_ms_ago": 9000},
            "planet": {"last_rx_ms_ago": 150000},
            "peer": {"path": path, "last_rx_ms_ago": 500},
        },
    }


class ZtOverlayMonitorTest(unittest.TestCase):
    def test_peer_row_both_formats(self) -> None:
        new = ZT.peers_row(NEW_FORMAT, "11695746d7")
        self.assertEqual(new["role"], "LEAF")
        self.assertEqual(new["link"], "DIRECT")
        self.assertEqual(new["last_tx_ms_ago"], 582)
        self.assertEqual(new["last_rx_ms_ago"], 575)
        self.assertEqual(new["path"], "192.168.1.171/61682")
        old = ZT.peers_row(OLD_FORMAT, "11695746d7")
        self.assertEqual(old["role"], "LEAF")
        self.assertIsNone(old["link"])
        self.assertEqual(old["latency_ms"], 0)
        self.assertEqual(old["path"], "192.168.1.250/9993")
        self.assertEqual(ZT.peers_row(NEW_FORMAT, "aaaaaaaaaa"), {"present": False})
        planet = ZT.peers_row(NEW_FORMAT, "778cde7190")
        self.assertEqual(planet["role"], "PLANET")
        self.assertEqual(planet["latency_ms"], 99)

    def test_route_and_arp_parsers(self) -> None:
        route = (
            "   route to: 10.243.130.224\n  flags: <UP,HOST,REJECT,DONE>\n  interface: feth1759\n"
        )
        self.assertEqual(ZT.parse_route_flags(route), "<UP,HOST,REJECT,DONE>")
        self.assertIsNone(ZT.parse_route_flags("nothing here"))
        arp = (
            "? (10.243.223.170) at 3a:75:e4:1f:b6:5a on feth1759 ifscope permanent [ethernet]\n"
            "? (10.243.130.224) at 3a:8f:b4:b5:c1:3f on feth1759 ifscope [ethernet]\n"
        )
        self.assertEqual(
            ZT.parse_arp(arp, "10.243.130.224"),
            "3a:8f:b4:b5:c1:3f on feth1759 ifscope [ethernet]",
        )
        self.assertEqual(ZT.parse_arp(arp, "10.243.1.1"), "absent")

    def test_split_path(self) -> None:
        self.assertEqual(ZT.split_path("192.168.1.171/61682"), ("192.168.1.171", "61682"))
        self.assertEqual(ZT.split_path(None), (None, None))
        self.assertEqual(ZT.split_path("absent"), ("absent", None))

    def test_analysis_follows_the_selected_path(self) -> None:
        rows = [
            row("2026-12-12T01:00:00Z", False, True, "192.168.1.171/61682"),
            row("2026-12-12T01:00:01Z", False, False, "192.168.1.171/61682"),
            row("2026-12-12T01:00:02Z", True, True, "192.168.1.250/9993"),
            row("2026-12-12T01:00:03Z", False, True, "192.168.1.171/55892"),
            row("2026-12-12T01:00:04Z", False, True, "192.168.1.171/55892"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "m.jsonl"
            log.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")
            loaded = ZT.load([str(log)])
        self.assertEqual(len(loaded), 5)
        summary = ZT.analyze(loaded)
        self.assertEqual(summary["samples"], 5)
        self.assertEqual(summary["overlay_ok"], 1)
        self.assertEqual(summary["lan_failures"], ["2026-12-12T01:00:01Z"])
        self.assertEqual(
            [(e["overlay_ok"], e["from"], e["to"]) for e in summary["episodes"]],
            [
                (False, "2026-12-12T01:00:00Z", "2026-12-12T01:00:02Z"),
                (True, "2026-12-12T01:00:02Z", "2026-12-12T01:00:03Z"),
                (False, "2026-12-12T01:00:03Z", "2026-12-12T01:00:04Z"),
            ],
        )
        down = summary["by_result"]["overlay_down"]
        self.assertEqual(down["n"], 4)
        self.assertEqual(down["route_reject_samples"], 4)
        self.assertEqual(down["arp_incomplete_samples"], 4)
        # tied counts keep first-seen order, so compare the mapping rather than the list
        self.assertEqual(
            {p["path"]: p["n"] for p in down["selected_peer_path_samples"]},
            {"192.168.1.171/55892": 2, "192.168.1.171/61682": 2},
        )
        self.assertEqual(down["controller_rx_s"], {"median": 9.0, "max": 9.0})
        self.assertEqual(
            summary["by_result"]["overlay_ok"]["selected_peer_path_samples"],
            [{"path": "192.168.1.250/9993", "n": 1}],
        )

    def test_peer_entry_is_found_whatever_it_was_named(self) -> None:
        r = row("2026-12-12T01:00:00Z", True, True, "192.168.1.250/9993")
        r["zt"]["b550"] = r["zt"].pop("peer")
        summary = ZT.analyze([r])
        self.assertEqual(
            summary["by_result"]["overlay_ok"]["selected_peer_path_samples"],
            [{"path": "192.168.1.250/9993", "n": 1}],
        )


if __name__ == "__main__":
    unittest.main()
