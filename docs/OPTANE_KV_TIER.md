# Operating the fast NVMe KV tier (B550)

The B550's operationally named partition carries two different kinds of state: Strata session
files (`slot_save_path`) and the cold KV disk tier (`--kv-tier`). Both are
*derived* state that the engine can rebuild from the model and the prompt, which
is the single most important fact behind every rule here.

## What the device actually is

The device mounted at `/mnt/optane` is an **Intel Optane DC P4800X 750 GB**
(HPE OEM SKU `878038-B21`), built on **3D XPoint** media: model `ET000750KWJTF`,
serial `PHKS826300DP750BGN`, firmware `4ICSHPK3`, PCI `0000:05:00.0` vendor/device
`0x8086:0x2701` (`Intel Corporation NVMe Datacenter SSD [Optane]`), subsystem
`0x1590:0x025c` (Hewlett Packard Enterprise), IEEE OUI `0x5cd2e4` (Intel
Corporate), single 18.00 W power state (no APST), and write-through cache.

Live verification on 2026-12-08 (`evidence/b550-p4800x-optane-live-verification-2026-12-08.json`)
confirmed 3D XPoint media empirically against the B550 root NAND NVMe (`CT4000P3PSSD8`,
PCI `c0a9:5421`): on 4 KiB direct `fio`, `ET000750KWJTF` measured **12.99 µs p50**
(13.22 µs mean, 59,363 IOPS) QD1 random read versus 56.58 µs p50 on the NAND control,
and symmetric 93.32/93.30 µs mixed 70/30 read/write latency with 150.53 µs p99.99 versus
2,211.84 µs p99.99 on NAND. Live SMART reports `PASSED`, 1% used after 1.50 PB written
and 52,336 power-on hours, 100% available spare, zero media errors, and zero error log
entries.

An earlier 2026-10-20 note (`evidence/b550-p4800x-device-identity-2026-10-20.json`)
misattributed this drive as TLC flash based on a single third-party reseller listing
without running `lspci -nn` or a latency discriminator; that misattribution is superseded.

```json
{
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --bs=4k --direct=1 --ioengine=libaio --iodepth=1 --rw=randread"
  }
}
```

This is operational procedure. What the tier is and what it does not do lives in
`architecture.md`; the measurements live in `evidence/`.

## Identify the device every time

Do not trust `/dev/nvmeN` across reboots. The B550 has a root NVMe, the designated 750 GB device,
and a 21.8 TB HDD, and enumeration order is not stable.

```bash
lsblk -o NAME,PATH,MODEL,SERIAL,SIZE,FSTYPE,MOUNTPOINTS   # expect ET000750KWJTF / PHKS826300DP750BGN
sudo -n smartctl -H -A /dev/nvme0n1                          # PASSED, 0% used, 0 media/data-integrity errors
```

If the model or serial is not the designated device, stop. Everything below is written
against a device path, not a fixed one, because the enumeration order is not stable: on
2026-10-20 the same part was `/dev/nvme1n1` in the morning and `/dev/nvme0n1` after the
host's reboot, and the root NVMe moved the other way. Find the partition by model and
serial, then use the path that probe returned.

## Mount for the workload, not for convenience

A cold KV tier is a long-lived service, so the mount is long-lived too. The
defaults that make a data disk convenient are wrong for it.

```bash
sudo -n mount -o uid=$(id -u),gid=$(id -g),noatime /dev/nvme0n1p2 /mnt/optane
```

- `uid=`/`gid=` so the engine writes as itself without a second sudo dance.
- `noatime`, because the tier's whole job is re-reading blocks the kernel has no
  reason to keep. atime updates are a write per read on a device priced for
  random reads.

Do **not** keep `errors=remount-ro`. It is the exFAT default this host mounts
with, and it is actively dangerous here: a filesystem error silently downgrades
the tier to read-only, so the engine keeps answering from a tier that is no
longer being written, and the first sign is a checksum failure rather than a
clear "this disk is read-only" error.

Keep a dedicated, mode-0700 subdirectory per consumer (`strata-kv-tier-*`,
`strata-sessions`). The disaggregated tier treats that directory as its root and
creates one fixed-layout file per QSA layer; the older one-file pager must keep
its own separate directory. The partition also holds unrelated directories; a
task that cleans "its" files must name its own subdirectory, never the mount
point.

## Unmount cleanly, every time, and check afterwards

The kernel logged an `exFAT-fs` "Volume was not properly unmounted" message five
times in one session. exFAT has no journal, so an unclean unmount can lose or
corrupt the directory structure, and the corruption shows up later as data loss
in files that were written correctly.

```bash
sudo -n sync && sudo -n umount /mnt/optane
findmnt -T /mnt/optane | tail -1          # must NOT list the P4800X partition
sudo -n dmesg -T | grep -i exfat | tail -3   # must show nothing new
```

`sync` before `umount` is not optional on this host. A driver or service that
kills the process owning the mount produces the same dirty flag, so the only
defence is that every teardown path ends in `sync` then `umount`, and that a
caller which cannot unmount leaves the mount alone rather than remounting over it.

## Check the volume before trusting results

A dirty-flagged exFAT volume still mounts, and reads from it still return data.
That is the failure mode to rule out before a measurement.

```bash
sudo -n fsck.exfat -n /dev/nvme0n1p2     # read-only survey; expect "clean"
```

Run the survey after any unclean unmount and before a cold-tier measurement. On
2026-10-20, after five dirty flags, the survey reported `clean. directories 21,
files 101`, which is what a volume whose data survived looks like. A repair pass
(`fsck.exfat` without `-n`) is an operator action on a user's data and is not part
of an agent run.

## The pager tolerates damage; the filesystem does not

The pager's own contract, and the reason a checksum failure is not a data-loss
incident:

- A group is written as a whole, and its valid bit is set only after the payload
  is on disk.
- A read verifies a CRC over the payload and **refuses** the group on a mismatch,
  counting it, instead of returning the bytes it found.
- A refused group is a performance event, not a wrong answer, because the tier
  is derived state.

That tolerance stops at the filesystem. A corrupt exFAT directory can lose a
file entirely, which no checksum inside the file can detect. The pager protects
block contents; only a clean unmount protects the directory.

## Concurrency

One engine process owns one tier directory. Each per-layer file is opened
read-write, its header adopts the process's random session identity, and a
server request resets the epoch before rewriting its session; two processes on
one directory would interleave those writes. A second engine must use a second
subdirectory.

## Capacity and headroom

The tier is bounded by two independent budgets: the coordinator's L1 group cache
(`--kv-tier-l1`, per QSA layer) and the device (whatever is free on the
partition). The engine's full pinned host allocation remains a separate,
currently unreduced budget.
Track both, because a full device fails writes while a full host cache only
costs throughput.

The aligned I/O group depends on the KV format; it is not universally 32 blocks.
Use the group size from [KV disaggregation](KV_DISAGGREGATION.md).

| KV format | B/cell/layer | B/4-cell block | Blocks/group | Group bytes |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 2,048 | 8,192 | 1 | 8,192 |
| INT8 | 1,056 | 4,224 | 32 | 135,168 |
| Q4_0 | 576 | 2,304 | 16 | 36,864 |
| K8V4 | 1,104 | 4,416 | 64 | 282,624 |

Nominal payload across the 12 QSA layers is:

| Context | FP16 | INT8 | Q4_0 | K8V4 |
| --- | ---: | ---: | ---: | ---: |
| 262,144 cells | 5.81 GiB | 3.09 GiB | 1.55 GiB | 3.15 GiB |
| 600,000 cells | 13.30 GiB | 7.09 GiB | 3.55 GiB | 7.21 GiB |
| 800,000 cells | 17.73 GiB | 9.45 GiB | 4.73 GiB | 9.61 GiB |

These are payload arithmetic, not measured allocations: the engine's own pinned
allocation differs from it, and it did so on this host (3.09 GiB reported for a
context whose payload arithmetic is the same figure but a different measure).

## Health check

```bash
lsblk -o NAME,MODEL,SERIAL,FSTYPE,MOUNTPOINTS /dev/nvme0n1     # mounted as expected
sudo -n smartctl -H -A /dev/nvme0n1 | grep -E "Percentage Used|Media and Data|Temperature"
sudo -n dmesg -T | grep -icE "exFAT.*not properly unmounted"   # should not increase
df -h /mnt/optane
```

`Media and Data Integrity Errors` is the one that matters for this workload; a
nonzero value means the device, not the tier, is the problem.

## 2026-12-08: the format question, and what the current mount gets wrong

The partition is still exFAT, and the live mount still carries the three
settings this document already argues against. Recorded here as the
recommendation, not yet applied: reformatting is destructive and the partition
holds unrelated directories.

Measured geometry on the live device (`/sys/block/nvme0n1/queue`): logical and
physical block size both 512, `minimum_io_size` 512, `optimal_io_size` 0,
`write_cache` write-through, `rotational` 0. The device therefore exposes no 4
KiB physical boundary; 4 KiB is a software convention here, and the store must
self-align rather than rely on the hardware to enforce it.

What the current mount gets wrong, against this document's own rules:

| Setting | Live value | This document | Consequence |
| --- | --- | --- | --- |
| atime | `relatime` | `noatime` | atime updates are a write per read on a random-read device |
| error policy | `errors=remount-ro` | remove it | a filesystem error silently makes the tier read-only while the engine keeps serving stale state, and the first symptom is a checksum failure |
| journal | none (exFAT) | n/a | five "Volume was not properly unmounted" events in one session; a dirty directory can lose a file outright, which no per-group CRC can detect |
| direct I/O | falls back to buffered | O_DIRECT | the store loses the alignment and latency guarantees it is designed around |

The format recommendation, which is standard practice rather than a measurement
on this part:

- Filesystem: XFS with a 4 KiB block size and reflink disabled, so allocation is
  4 KiB and copy-on-write cannot interpose on a direct write. ext4 without a
  journal is the alternative if write amplification matters more than crash
  recovery, because the tier is derived state that the engine can rebuild.
- Alignment: start the partition at 1 MiB. The current partition 2 starts at
  sector 411,648, which is already 1 MiB aligned, so the table can stay.
- Mount: `noatime` (implies `nodiratime`), `uid=`/`gid=` as today, and no
  `errors=remount-ro`.
- Scheduler and queue: `none` for a low-latency NVMe device, and `read_ahead_kb`
  set to 0, because read-ahead is a sequential optimisation and this store is
  random 4 KiB reads.
- Trim: enable discard or run `fstrim` on a schedule, since the tier is
  append-only and rewrites the same working set.
- Direct I/O alignment: the application must align buffers and offsets to the
  filesystem block size, which 4 KiB satisfies for both the 4 KiB filesystem
  block and the 512-byte device block. A misaligned request fails with `EINVAL`
  rather than silently degrading.

Order of operations when this is eventually done: `sync`, `umount`, verify the
device by model and serial, reformat, remount with the options above, then
re-run the cold-tier measurement before trusting any number.

## 2026-12-08: applied

The reformat above was applied on 2026-12-08, with the data preserved first.

Backup: `rsync -aH /mnt/optane/ /mnt/resmp-24tb/optane-backup-20261208/` on the
21.8 TiB ext4 array, 165,714,639,749 bytes across 3,247 entries, verified three
ways: identical byte count, identical entry count, and `rsync -aHn
--itemize-changes` reporting no differences. The backup is still there.

Reformat: `mkfs.xfs -f -b size=4096 -m reflink=0,bigtime=1,inobtcount=1 -L
optane-kv /dev/nvme0n1p2`, guarded by an assertion on model `ET000750KWJTF` and
serial `PHKS826300DP750BGN` before the call. Result: `bsize=4096`,
`reflink=0`, `bigtime=1`, `inobtcount=1`, new UUID
`98b00611-249f-4236-9981-a4390722dfb8`, PARTUUID unchanged
`67ca76a7-a814-4b9e-9828-89d6c106848c`, blocks discarded during mkfs.

fstab line 14 now reads:

```
UUID=98b00611-249f-4236-9981-a4390722dfb8 /mnt/optane xfs defaults,noatime,nofail,x-systemd.device-timeout=10s 0 0
```

`uid=`/`gid=` are gone because XFS does not take them; ownership is set on the
mount point instead. `errors=remount-ro` is gone.

Live mount: `rw,noatime,inode64,logbufs=8,logbsize=32k,noquota`, 699 G total,
13 G used, 686 G free. Direct I/O verified both directions with `dd` at 4 KiB:
95 MB/s write and 262 MB/s read, both with `oflag=direct` / `iflag=direct`.

Scheduler `none` and `read_ahead_kb 0` are set on the live queue and made
persistent by `/etc/udev/rules.d/71-optane-queue.rules`, which matches on
`ATTRS{model}=="ET000750KWJTF"` rather than a device name, because enumeration
is not stable.

Directories: `strata-kv-tier`, `strata-sessions`, `strata-sessions-b` at mode
0700 for the tier, and the three directories that a live unit's environment
references (`sam31`, `void-sam31`, `muggled_sam`) were restored from the backup
and verified with rsync, so `void-sam31.service` keeps its configured paths.

Not yet measured: the tier's actual hit rate, bytes moved, and resumed time to
first token. That is the next step and it needs the L2 tier switched on, which
needs a serving restart and therefore an idle window.

## 2026-12-08: the cold tier on lane A, the VRAM reserve, and the absent-group fix

Measured on B550 lane A (GPU 0, RTX 3090 Ti) with Qwen4-35B-A3B Q4_K_M,
`--max-context 1048576` and `--kv q4_0`. This is the operating procedure for a run that
turns `--kv-tier` on: what the VRAM reserve does, what an absent group means, what to run
before the engine starts, and what the lane measured before and after.

### The reserve is only kept if it is stated

`--vram-reserve-mib` defaults to 700 (`src/program/generate.cpp:650`), and the engine also
records whether it was given at all (`o.vram_reserve_given`, set only when the flag appears
on the command line, `src/program/generate.cpp:2601`). When the reserve was not stated and
`--expert-cache auto` does not fit, the auto-sizing path lowers the reserve until the cache
fits, down to 300 MiB (`kSmallReserveMib`, `src/program/generate.cpp:6090`; the shrink itself
at `src/program/generate.cpp:6093-6107`). The headroom a streamed layer frees is therefore
handed to the expert cache, and the run ends with much less free VRAM than the default
reserve names.

The failing run is exactly that case: the default 700 MiB reserve ended with 401 MiB free on
the card. The tier-off lane A run at the same default reserve ended with 404 MiB free, so
the reserve fix is a card fix and not a tier fix. Stating the reserve explicitly pins it,
which is what the preflight below requires.

Arithmetic over the measured rows: an explicit reserve moves the free-VRAM figure about one
for one. 896 - 700 = 196 MiB of extra reserve bought 599 - 401 = 198 MiB of free VRAM when
the engine loaded; 832 - 700 = 132 MiB bought 533 - 401 = 132 MiB. The gap between the
figure at load and the figure after the worst request is that request's own transient use:
599 - 522 = 77 MiB at the 896 MiB reserve.

### An absent group is a cold miss, not a failure

The short request failed with HTTP 400 and the body `kv file store: the group is absent`.
That string is the file store's own (`src/core/kv_file_store.cpp:308`, and `:415` for the
invalidation path). An absent group is not a refusal: the group was never published, so
there is nothing to read back and nothing to refuse. The coordinator says so in one place,
`kv_error_is_absent_group` (`include/strata/core/kv_coordinator.hpp:178-181`), and returns
`KvReadOutcome::kAbsent` while counting `l2_cold_misses` (`src/core/kv_coordinator.cpp:400-412`;
the counter field at `include/strata/core/kv_coordinator.hpp:199`, reported in the tier's
report line at `src/core/kv_tier_session.cpp:172-184`).

The serving hook did not honor that outcome: it treated a failed read as fatal and failed
the whole window over a group that was never there. The fix makes the absent case a cold
miss (`src/core/kv_tier_hooks.cpp:234-246`): the error is cleared, nothing is scattered, and
the window continues on the engine's own pinned host copy, which is where the attention reads
from. The reason the group was absent is structural: the prompt path writes K/V outside the
tier hooks, so the first decode resolve names a group the store never saw.

The second code fix is the session identity. The session id used to be a random draw per
process, which made every process a different session, so the file store truncated and
rewrote itself and a second process could not read what the first one published. It is now a
hash of the session's stable tuple, the store path, the model's K/V geometry and the K/V
format (`src/program/generate.cpp:5254-5269`; the FNV-1a helper at
`include/strata/core/kv_coordinator.hpp:56-88`).

### The preflight, and the rules it enforces

Run this before the engine starts, on the config the run will use:

```bash
python3 scripts/check_kv_tier_config.py /path/to/config.json     # exit 0 when every rule holds
python3 scripts/check_kv_tier_config.py --args '--kv-tier /mnt/optane/strata-kv-tier ...'
python3 scripts/check_kv_tier_config.py --json                    # the same verdict as JSON
python3 scripts/check_kv_tier_config.py --self-test               # the built-in contract cases
```

A config that breaks a rule exits 1 and prints one
`FAIL kv-tier-config: <path>:<rule> <message>` line per violation. The rules:

| Rule | Requirement | Why |
| --- | --- | --- |
| R1 | `--kv-tier` needs `--kv-resident` of at least 20480 cells | the tier publishes a layer's host copy, and only a streamed layer has one; 20480 is the engine's own floor (`src/program/generate.cpp:863`) |
| R2 | `--kv-tier` needs an explicit `--vram-reserve-mib` of at least 512 MiB | without the flag the auto-sizing path shrinks the reserve to fit `--expert-cache auto` (`src/program/generate.cpp:6093-6107`) |
| R3 | the tier path is absolute, a dedicated subdirectory, not `/` or a mount root, and carries no `..` | one engine owns one tier directory; a shared mount point is where two engines interleave their writes |
| R4 | `--kv-tier-l1` is at least 1 when it is present | the L1 cache holds at least one group per layer |
| R5 | `--kv-tier` with `--batch` above 0 or with a layer split is an error | the tier's stage and slot scoped coordinators are not wired for those paths (`src/program/generate.cpp:3010-3014`) |
| R6 | a duplicated engine flag in the args is an error | the engine keeps the last value of a repeated flag |

Measured for this entry: `python3 scripts/check_kv_tier_config.py --self-test` exits 0 with
13 contract cases passing.

R2's floor is 512 MiB and lane A needed 896 MiB to load and serve without a warning. The rule
catches the missing reserve, which is what the failing run had; it does not choose the right
reserve for a card, and the operating value on lane A is 896.

### What the lane measured

| Run | `--vram-reserve-mib` | `--kv-tier` | Free VRAM (MiB) | Request | Result |
| --- | ---: | --- | ---: | --- | --- |
| before | 700 (default, unstated) | on | 401 | short | HTTP 400, `kv file store: the group is absent` |
| before | 700 (default, unstated) | on | 401 | longer | HTTP 503, the engine exited |
| before | 700 (default, unstated) | off | 404 | not run | the reserve fix applies with the tier off too |
| after | 896 | on | 599 at load, 522 after the worst request | 2052 tokens | HTTP 200 in 2.94 s |
| after | 896 | on | as above | 20052 tokens | HTTP 200 in 9.58 s |
| after | 896 | on | as above | repeat of the 20052-token request | 20047 of 20052 tokens reused in 0.36 s, no warning |
| after | 832 | on | 533 at load, 455 after the request | the same requests | the engine warned |

The record carries HTTP statuses rather than shell exit codes: the remote commands' exit
codes were not captured, so the statuses above are the exit-status evidence this entry has.
The 401 MiB figure is the free memory that run ended with; the record does not distinguish
whether it was read at load or after a request.

### The same lane with the tier off: the residency split is the measurable win

The tier's L2 store stayed empty (below), so the difference between the two configs is not
cold reads. `--kv-resident 32768` moves the 1M-context K/V allocation out of VRAM into 5.63
GiB of pinned host RAM, and `--expert-cache auto` then holds more expert slots. The same
prompt, the same GPU, the same 896 MiB reserve, measured once per config:

| Prompt | Config | Cold prefill | Cold decode | Warm decode | Expert hit (cold / warm) | Free VRAM after |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 3052 tokens | tier on | 2791 ms, 1093.4 tok/s | 94.9 tok/s | 117.8 tok/s | 92.9% / 97.7% | 522 MiB |
| 3052 tokens | tier off | 4234 ms, 720.8 tok/s | 98.5 tok/s | 99.0 tok/s | 93.9% / 92.9% | 484 MiB |
| 20052 tokens | tier on | 9196 ms, 2180.5 tok/s | 89.5 tok/s | 109.4 tok/s | 93.1% / 97.6% | 522 MiB |
| 20052 tokens | tier off | 13225 ms, 1516.2 tok/s | 75.4 tok/s | 90.9 tok/s | 69.9% / 88.4% | 524 MiB |

This is one sample per cell, not a controlled benchmark, but the direction is the same at
both prompt sizes: the tier-on config prefills 44 to 52 percent faster and decodes 19 percent
faster warm, because the larger expert cache raises the hit rate. The cold decode at 3052
tokens is within noise (94.9 against 98.5 tok/s). The win is the VRAM/host residency split
from `--kv-resident`, not the L2 store.

### The store stayed empty, and the repeat is the server's prompt cache

The L2 store ended with 10 files of 156 B each: headers, no payload. The resident window
holds 32K tokens and the longest request was 20052 tokens, so no group was ever evicted out
of the window and none was ever published to the store. A cold tier that never receives a
group has no hit rate.

The 0.36 s repeat is the server's prompt cache, not the tier and not the role handoff: the
response's `prompt_tokens_details.cached_tokens` reports 20047 of 20052, and the engine's
prompt line reports `20047 reused + 5 read in 41 ms`. That cache is the ordinary serving
path.

The **warm prefill handoff** (`--role prefill|decode`) is a separate mechanism that this lane
test did not exercise. It saves the prefilled session to a handoff file in the prefill role
and restores it in the decode role. Its acceptance receipt is
`build/reports/disagg-acceptance/receipt.json` on B550, passed on 2026-12-05: 66321276 bytes
restored, restore 82.1 ms, 19 of 19 prompt tokens reused, and time to first token 56.3 ms
against a 736.4 ms control. The role split is uncommitted on the B550 checkout, so that
receipt is the evidence and not a revision.

Two different mechanisms are in this record and must not be merged: the cold tier is a
device-level store of K/V that the resident window dropped, and in this run it moved
nothing; the role handoff is a process-level prefill-to-decode handoff, and its numbers are
its own receipt's.

### What this entry does not claim

- No tier hit rate and no tier-resumed time to first token: the store never held a group, so
  the tier's behavior under a real cold read is unmeasured on this lane. The 56.3 ms time to
  first token in the handoff receipt belongs to the handoff, not to the tier.
- No lane B change: nothing here was run, changed, or measured on lane B.
- The role split is uncommitted on B550: the `--role` handoff cited above is not in a
  committed revision, so it is cited by its acceptance receipt only.
- The warning at the 832 MiB reserve is not attributed: the engine's own LOW branch needs
  under 256 MiB free (the 256 MiB threshold at `src/program/generate.cpp:10798`, the LOW
  message at `src/program/generate.cpp:10814-10816`), so the 832 MiB run's warning was a
  different message and this entry does not name it.
- The 503 and the engine exit are not attributed to one mechanism: the record shows a longer
  request failing on a run with 401 MiB free and the engine exiting, and it does not
  separate the absent-group refusal from the exhausted headroom.
