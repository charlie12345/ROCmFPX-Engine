#!/usr/bin/env python3
"""
ROCmFPX-Engine — Unified-Memory & PSI Watchdog for Strix / Gorgon Halo Hosts
SPDX-License-Identifier: MIT
Copyright (c) 2025-2026 Carlo Pasquale (Charlie12345)

Prevents hard desktop lockups on AMD unified-memory APUs (Strix Halo / Gorgon
Halo, Linux 7.2-7.4+) when large GPU/GTT allocations exhaust reclaimable RAM
before the kernel OOM killer can intervene.

Key safeguards:
  1. Computes UsableAvailable = max(0, MemAvailable - CmaFree) from
     /proc/meminfo so Linux 7.x KHO / CMA reserves do not mask real memory
     exhaustion.
  2. Tracks /proc/pressure/memory (PSI some/full avg10) to catch reclaim
     thrashing early.
  3. Prioritizes processes holding /dev/kfd or /dev/dri/renderD* descriptors
     (and ROCmFPX binaries) while protecting system/desktop infrastructure.
  4. Uses two-stage termination (SIGTERM -> grace period -> SIGKILL) or
     immediate SIGKILL below the hard headroom floor.

Usage:
  python3 scripts/gorgon_mem_guard.py --once
  python3 scripts/gorgon_mem_guard.py --once --json
  python3 scripts/gorgon_mem_guard.py --dry-run
  python3 scripts/gorgon_mem_guard.py --min-free-gib 10 --hard-free-gib 5
  python3 scripts/gorgon_mem_guard.py --install-service
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GIB = 1024.0 ** 3
KIB_TO_GIB = 1024.0 / GIB

# Processes that must never be terminated by the watchdog.
PROTECTED_COMMS = frozenset({
    "systemd",
    "init",
    "sshd",
    "dbus-daemon",
    "dbus-broker",
    "gnome-shell",
    "kwin_wayland",
    "kwin_x11",
    "plasmashell",
    "sway",
    "hyprland",
    "Xorg",
    "Xwayland",
    "pipewire",
    "wireplumber",
    "pulseaudio",
    "NetworkManager",
    "polkitd",
    "journald",
    "systemd-journald",
})

# High-priority inference/quantizer targets ranked ahead of generic processes.
PREFERRED_TARGET_TOKENS = (
    "rocmfpx-engine",
    "rocmfpx-quantize",
    "test-rocmfpx-engine",
    "llama-server",
    "vllm",
)


@dataclasses.dataclass
class MemSnapshot:
    mem_total_gib: float
    mem_available_gib: float
    cma_free_gib: float
    usable_available_gib: float
    swap_total_gib: float
    swap_free_gib: float
    psi_some_avg10: float
    psi_full_avg10: float


@dataclasses.dataclass
class CandidateProc:
    pid: int
    comm: str
    cmdline: str
    rss_gib: float
    has_kfd: bool
    has_render: bool
    is_preferred_target: bool

    @property
    def priority_key(self) -> Tuple[int, int, int, float]:
        # Higher tuple sorts first as best candidate to reclaim unified memory.
        return (
            1 if self.is_preferred_target else 0,
            1 if self.has_kfd else 0,
            1 if self.has_render else 0,
            self.rss_gib,
        )


def read_meminfo() -> Dict[str, int]:
    info: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    key = parts[0][:-1]
                    try:
                        info[key] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        pass
    return info


def read_memory_psi() -> Tuple[float, float]:
    some_avg10 = 0.0
    full_avg10 = 0.0
    try:
        with open("/proc/pressure/memory", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if not parts:
                    continue
                kind = parts[0]
                for tok in parts[1:]:
                    if tok.startswith("avg10="):
                        val = float(tok.split("=", 1)[1])
                        if kind == "some":
                            some_avg10 = val
                        elif kind == "full":
                            full_avg10 = val
    except (OSError, ValueError):
        pass
    return some_avg10, full_avg10


def take_mem_snapshot() -> MemSnapshot:
    mi = read_meminfo()
    total_kib = mi.get("MemTotal", 0)
    avail_kib = mi.get("MemAvailable", mi.get("MemFree", 0))
    cma_free_kib = mi.get("CmaFree", 0)
    usable_kib = max(0, avail_kib - cma_free_kib)
    swap_total_kib = mi.get("SwapTotal", 0)
    swap_free_kib = mi.get("SwapFree", 0)
    psi_some, psi_full = read_memory_psi()
    return MemSnapshot(
        mem_total_gib=total_kib * KIB_TO_GIB,
        mem_available_gib=avail_kib * KIB_TO_GIB,
        cma_free_gib=cma_free_kib * KIB_TO_GIB,
        usable_available_gib=usable_kib * KIB_TO_GIB,
        swap_total_gib=swap_total_kib * KIB_TO_GIB,
        swap_free_gib=swap_free_kib * KIB_TO_GIB,
        psi_some_avg10=psi_some,
        psi_full_avg10=psi_full,
    )


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _scan_gpu_fds(pid: int) -> Tuple[bool, bool]:
    has_kfd = False
    has_render = False
    fd_dir = Path(f"/proc/{pid}/fd")
    try:
        for entry in os.scandir(fd_dir):
            try:
                target = os.readlink(entry.path)
            except OSError:
                continue
            if target == "/dev/kfd":
                has_kfd = True
            elif target.startswith("/dev/dri/renderD"):
                has_render = True
            if has_kfd and has_render:
                break
    except OSError:
        pass
    return has_kfd, has_render


def _read_rss_gib(pid: int) -> float:
    status = _read_text(Path(f"/proc/{pid}/status"))
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) * KIB_TO_GIB
                except ValueError:
                    return 0.0
    return 0.0


def scan_candidates(min_rss_gib: float = 0.25) -> List[CandidateProc]:
    my_pid = os.getpid()
    my_ppid = os.getppid()
    my_uid = os.getuid()
    candidates: List[CandidateProc] = []

    try:
        entries = list(os.scandir("/proc"))
    except OSError:
        return candidates

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid <= 2 or pid == my_pid or pid == my_ppid:
            continue

        proc_path = Path(entry.path)
        try:
            st = proc_path.stat()
        except OSError:
            continue

        # Without root privileges we can only inspect/signal our own processes.
        if my_uid != 0 and st.st_uid != my_uid:
            continue

        comm = _read_text(proc_path / "comm").strip()
        if not comm or comm in PROTECTED_COMMS:
            continue

        rss_gib = _read_rss_gib(pid)
        has_kfd, has_render = _scan_gpu_fds(pid)
        raw_cmd = _read_text(proc_path / "cmdline")
        cmdline = " ".join(tok for tok in raw_cmd.split("\0") if tok).strip()
        lower_cmd = f"{comm} {cmdline}".lower()
        is_preferred = any(tok in lower_cmd for tok in PREFERRED_TARGET_TOKENS)

        if not (has_kfd or has_render or is_preferred):
            continue
        if rss_gib < min_rss_gib and not (has_kfd or is_preferred):
            continue

        candidates.append(
            CandidateProc(
                pid=pid,
                comm=comm,
                cmdline=cmdline[:240],
                rss_gib=rss_gib,
                has_kfd=has_kfd,
                has_render=has_render,
                is_preferred_target=is_preferred,
            )
        )

    candidates.sort(key=lambda c: c.priority_key, reverse=True)
    return candidates


def log_msg(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [gorgon-mem-guard] {msg}", flush=True)


def terminate_candidate(
    cand: CandidateProc,
    hard: bool,
    grace_sec: float,
    dry_run: bool,
    reason: str,
) -> None:
    sig = signal.SIGKILL if hard else signal.SIGTERM
    sig_name = "SIGKILL" if hard else "SIGTERM"
    log_msg(
        f"{'DRY-RUN ' if dry_run else ''}sending {sig_name} to pid={cand.pid} "
        f"comm={cand.comm} rss={cand.rss_gib:.2f}GiB kfd={cand.has_kfd} "
        f"render={cand.has_render} ({reason})"
    )
    if dry_run:
        return

    try:
        os.kill(cand.pid, sig)
    except ProcessLookupError:
        return
    except PermissionError as exc:
        log_msg(f"permission denied signaling pid={cand.pid}: {exc}")
        return

    if hard or grace_sec <= 0:
        return

    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        try:
            os.kill(cand.pid, 0)
        except ProcessLookupError:
            log_msg(f"pid={cand.pid} exited cleanly after SIGTERM")
            return
        time.sleep(0.25)

    try:
        os.kill(cand.pid, signal.SIGKILL)
        log_msg(f"pid={cand.pid} did not exit within {grace_sec:.1f}s; sent SIGKILL")
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        log_msg(f"permission denied sending SIGKILL to pid={cand.pid}: {exc}")


def print_snapshot(snap: MemSnapshot, cands: List[CandidateProc], as_json: bool) -> None:
    if as_json:
        payload = {
            "memory": dataclasses.asdict(snap),
            "gpu_candidates": [dataclasses.asdict(c) for c in cands[:10]],
        }
        print(json.dumps(payload, indent=2))
        return

    print(
        f"Memory: total={snap.mem_total_gib:.2f} GiB | "
        f"available={snap.mem_available_gib:.2f} GiB | "
        f"cma_free={snap.cma_free_gib:.2f} GiB | "
        f"usable_available={snap.usable_available_gib:.2f} GiB"
    )
    print(
        f"Swap:   total={snap.swap_total_gib:.2f} GiB | free={snap.swap_free_gib:.2f} GiB | "
        f"PSI memory: some_avg10={snap.psi_some_avg10:.2f}% full_avg10={snap.psi_full_avg10:.2f}%"
    )
    if not cands:
        print("GPU/KFD candidates: none active")
    else:
        print("GPU/KFD candidates (highest reclaim priority first):")
        for c in cands[:10]:
            tags = []
            if c.is_preferred_target:
                tags.append("target")
            if c.has_kfd:
                tags.append("kfd")
            if c.has_render:
                tags.append("render")
            tag_str = ",".join(tags) if tags else "-"
            print(f"  pid={c.pid:<7d} rss={c.rss_gib:6.2f} GiB  [{tag_str:<18s}]  {c.comm}")


def install_user_service(args: argparse.Namespace) -> int:
    script_path = Path(__file__).resolve()
    unit_dir = Path.home() / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_path = unit_dir / "rocmfpx-gorgon-mem-guard.service"

    exec_cmd = (
        f"{sys.executable} {script_path} "
        f"--min-free-gib {args.min_free_gib} "
        f"--hard-free-gib {args.hard_free_gib} "
        f"--psi-full {args.psi_full} "
        f"--interval {args.interval} "
        f"--grace-sec {args.grace_sec}"
    )
    unit_text = (
        "[Unit]\n"
        "Description=ROCmFPX Gorgon/Strix Halo Unified-Memory & PSI Watchdog\n"
        "After=default.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={exec_cmd}\n"
        "Restart=always\n"
        "RestartSec=2\n"
        "Nice=-10\n"
        "OOMScoreAdjust=-900\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    unit_path.write_text(unit_text, encoding="utf-8")
    print(f"Wrote user service: {unit_path}")

    try:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(
            ["systemctl", "--user", "enable", "--now", "rocmfpx-gorgon-mem-guard.service"],
            check=True,
        )
        print("Enabled and started rocmfpx-gorgon-mem-guard.service")
        return 0
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Unit file written, but systemctl --user could not enable it automatically: {exc}")
        print("Run manually: systemctl --user daemon-reload && systemctl --user enable --now rocmfpx-gorgon-mem-guard.service")
        return 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Unified-memory & PSI watchdog for ROCmFPX-Engine on Strix/Gorgon Halo Linux 7.x hosts."
    )
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=10.0,
        help="Soft floor for UsableAvailable (MemAvailable - CmaFree) in GiB before SIGTERM (default: 10.0).",
    )
    p.add_argument(
        "--hard-free-gib",
        type=float,
        default=5.0,
        help="Hard floor for UsableAvailable in GiB for immediate SIGKILL (default: 5.0).",
    )
    p.add_argument(
        "--psi-full",
        type=float,
        default=25.0,
        help="Trigger SIGTERM if /proc/pressure/memory full avg10 >= this percent while below 2x soft floor (default: 25.0).",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Polling interval in seconds (default: 1.0).",
    )
    p.add_argument(
        "--grace-sec",
        type=float,
        default=3.0,
        help="Seconds to wait after SIGTERM before escalating to SIGKILL (default: 3.0).",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Print current memory/PSI telemetry and GPU candidates, then exit without signaling.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON output when combined with --once.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Monitor continuously and log actions without terminating any process.",
    )
    p.add_argument(
        "--install-service",
        action="store_true",
        help="Install and start ~/.config/systemd/user/rocmfpx-gorgon-mem-guard.service.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.install_service:
        return install_user_service(args)

    if args.once:
        snap = take_mem_snapshot()
        cands = scan_candidates()
        print_snapshot(snap, cands, as_json=args.json)
        return 0

    log_msg(
        f"started (min_free={args.min_free_gib:.1f}GiB, hard_free={args.hard_free_gib:.1f}GiB, "
        f"psi_full={args.psi_full:.1f}%, interval={args.interval:.2f}s, dry_run={args.dry_run})"
    )

    try:
        while True:
            snap = take_mem_snapshot()
            hard_breach = snap.usable_available_gib <= args.hard_free_gib
            soft_breach = snap.usable_available_gib <= args.min_free_gib
            psi_breach = (
                snap.psi_full_avg10 >= args.psi_full
                and snap.usable_available_gib <= (args.min_free_gib * 2.0)
            )

            if hard_breach or soft_breach or psi_breach:
                cands = scan_candidates()
                if not cands:
                    log_msg(
                        f"memory pressure detected (usable={snap.usable_available_gib:.2f}GiB, "
                        f"psi_full={snap.psi_full_avg10:.1f}%), but no eligible GPU/KFD process found"
                    )
                else:
                    if hard_breach:
                        reason = f"usable={snap.usable_available_gib:.2f}GiB <= hard={args.hard_free_gib:.1f}GiB"
                    elif soft_breach:
                        reason = f"usable={snap.usable_available_gib:.2f}GiB <= min={args.min_free_gib:.1f}GiB"
                    else:
                        reason = (
                            f"psi_full={snap.psi_full_avg10:.1f}% >= {args.psi_full:.1f}% "
                            f"(usable={snap.usable_available_gib:.2f}GiB)"
                        )
                    terminate_candidate(
                        cands[0],
                        hard=hard_breach,
                        grace_sec=args.grace_sec,
                        dry_run=args.dry_run,
                        reason=reason,
                    )
            time.sleep(max(0.2, args.interval))
    except KeyboardInterrupt:
        log_msg("stopped by KeyboardInterrupt")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
