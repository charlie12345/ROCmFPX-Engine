#!/usr/bin/env python3
"""
ROCmFPX-Engine Streaming TP=2 Pre-Swizzled Quantizer for inclusionAI/Ling-3.3-flash + DSpark.

Produces clean '-Tuned' rank-sharded directories ready for ultra-fast direct NVMe load:
  Rank 0 (local):     /home/caf/models/Ling-3.3-flash-MXFP4-Tuned-r0
  Rank 1 (amd-halo):  /home/caf/models/Ling-3.3-flash-MXFP4-Tuned-r1

Quantization Policy (2x 192 GB AMD Strix Halo gfx1151, TP=2, ~154 GiB VRAM / ~148 GiB disk on R0):
  - Routed MoE Experts (68 layers x 512E, TP=2 d_ff_loc=640):
      MSE-optimal GGML MXFP4 (4.25 bpw, AMD_TILE16_SWIZ, ~21.5+ dB SQNR)
  - Trunk Linears (63 KDA q/k/v/f/g/o, 9 CSA q_a/q_b/kv_a/dense + idx wq_b/wk/wk_gate,
    4 dense MLPs, 68 shared experts, lm_head on R0):
      Q8_0 (8.50 bpw, AMD_TILE16_SWIZ, ~46+ dB SQNR — higher precision than HF FP8-B128!)
  - Always-Protected Core Weights (per Universal-Quant-Tuner):
      word_embeddings (BF16), CSA w_kc/w_vc (BF16), norms/routers/conv1d/A_log/dt_bias/
      b_proj/g_proj/idx weights_proj/wk_gate_ape/k_norm (F32)
  - DSpark MLA Drafter (Rank 0 only, ~3.49 GiB, 0 USB4 AR during drafting):
      3 layers x 128E -> MXFP4 (AMD_TILE16_SWIZ), MLA linears + target_proj -> Q8_0 (AMD_TILE16_SWIZ),
      kv_b_proj split into absorbed w_kc/w_vc (BF16), markov_w1/w2 (BF16), g_proj/conf_head/gates/norms (F32).

Streaming Safety:
  - Peak scratch disk = 1 HF shard (~10.7 GB), deleted immediately after extraction!
  - Direct HTTPS range-parallel download with HF token (ZERO ~/.cache/huggingface/xet bloat!).
  - Calls posix_fadvise(POSIX_FADV_DONTNEED) after reading every shard and writing every .rfx file
    so Linux page cache never bloats RAM (safe even while another 154 GiB model is live!).
  - Resumable per layer (.rfx files written atomically via .part + rename).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import gc
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = "inclusionAI/Ling-3.3-flash"
NUM_LAYERS = 72
FIRST_MOE = 4
NUM_EXPERTS = 512
H = 4096
MOE_INTER = 1280
MOE_INTER_LOC = 640
DENSE_INTER = 10240
DENSE_INTER_LOC = 5120
CSA_LAYERS = frozenset({7, 15, 23, 31, 39, 47, 55, 63, 71})

RFX_MAGIC = b"RFX1\x00\x00\x00\x00"  # 8B magic + 8B header_len + JSON header (padded to 64B) + 64B-aligned blobs

RE_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
RE_EXPERT = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)

METADATA_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "README.md",
]


def load_helper(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_f64p = ctypes.POINTER(ctypes.c_double)

    lib.dequant_fp8_b128_to_f32.argtypes = [
        c_u8p, c_f32p, c_f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.dequant_fp8_b128_to_f32.restype = None

    lib.quant_f32_to_mxfp4_tile16.argtypes = [
        c_f32p, c_u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.quant_f32_to_mxfp4_tile16.restype = ctypes.c_double

    lib.quant_f32_to_q8_tile16.argtypes = [
        c_f32p, c_u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.quant_f32_to_q8_tile16.restype = ctypes.c_double

    lib.quant_fp8_b128_tp2_mxfp4_tile16.argtypes = [
        c_u8p, c_f32p, c_u8p, c_u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f64p, c_f64p
    ]
    lib.quant_fp8_b128_tp2_mxfp4_tile16.restype = None

    lib.quant_bf16_to_mxfp4_tile16.argtypes = [c_u16p, c_u8p, ctypes.c_int, ctypes.c_int]
    lib.quant_bf16_to_mxfp4_tile16.restype = ctypes.c_double

    lib.quant_bf16_to_q8_tile16.argtypes = [c_u16p, c_u8p, ctypes.c_int, ctypes.c_int]
    lib.quant_bf16_to_q8_tile16.restype = ctypes.c_double

    lib.dequant_mxfp4_tile16_to_f32.argtypes = [c_u8p, c_f32p, ctypes.c_int, ctypes.c_int]
    lib.dequant_mxfp4_tile16_to_f32.restype = None

    lib.init_uniq_plugin.argtypes = [ctypes.c_char_p]
    lib.init_uniq_plugin.restype = ctypes.c_int

    lib.quant_f32_to_uniq4_tile16.argtypes = [
        c_f32p, c_u8p, ctypes.c_int, ctypes.c_int, c_f32p, ctypes.c_int
    ]
    lib.quant_f32_to_uniq4_tile16.restype = ctypes.c_double

    lib.dequant_uniq4_tile16_to_f32.argtypes = [
        c_u8p, ctypes.c_float, c_f32p, ctypes.c_int, ctypes.c_int
    ]
    lib.dequant_uniq4_tile16_to_f32.restype = None

    lib.quant_expert_fp8_tp2_uniq4_tile16.argtypes = [
        c_u8p, c_f32p, c_u8p, c_f32p, c_u8p, c_f32p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8p, c_u8p, c_u8p, c_u8p, c_u8p, c_u8p,
        c_f32p, c_f64p,
    ]
    lib.quant_expert_fp8_tp2_uniq4_tile16.restype = None

    lib.quant_expert_bf16_uniq4_tile16.argtypes = [
        c_u16p, c_u16p, c_u16p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8p, c_u8p, c_u8p,
        c_f32p, c_f64p,
    ]
    lib.quant_expert_bf16_uniq4_tile16.restype = None
    return lib


def get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text().strip()
    return None


def fadvise_dontneed(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            st = os.fstat(fd)
            if hasattr(os, "posix_fadvise") and st.st_size > 0:
                os.posix_fadvise(fd, 0, st.st_size, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def download_hf_file(filename: str, dst_path: str, token: str | None, n_conns: int = 8) -> int:
    """Fast resumable parallel-range HTTPS download directly to dst_path (zero HF cache bloat)."""
    url = f"https://huggingface.co/{REPO}/resolve/main/{filename}"
    headers = {"User-Agent": "rocmfpx-ling33-quant/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # Follow redirects to get final CDN URL + Content-Length
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        size = int(resp.headers.get("Content-Length", "0"))
        accept_ranges = resp.headers.get("Accept-Ranges", "")

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_path = dst_path + ".dl"

    # Small files or non-range servers: simple single stream
    if size < 32 * 1024 * 1024 or "bytes" not in accept_ranges.lower():
        req_get = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req_get, timeout=120) as r, open(tmp_path, "wb") as f:
            shutil.copyfileobj(r, f, length=4 * 1024 * 1024)
        os.replace(tmp_path, dst_path)
        return os.path.getsize(dst_path)

    # Pre-allocate file and download in parallel 64 MiB chunks via HTTP Range
    with open(tmp_path, "wb") as f:
        f.truncate(size)

    chunk_sz = 64 * 1024 * 1024
    ranges = [(s, min(s + chunk_sz - 1, size - 1)) for s in range(0, size, chunk_sz)]
    dl_headers = {"User-Agent": "rocmfpx-ling33-quant/1.0"}
    if final_url.startswith("https://huggingface.co") and token:
        dl_headers["Authorization"] = f"Bearer {token}"

    def fetch_chunk(r0: int, r1: int) -> None:
        for attempt in range(6):
            try:
                h = dict(dl_headers)
                h["Range"] = f"bytes={r0}-{r1}"
                rq = urllib.request.Request(final_url, headers=h)
                with urllib.request.urlopen(rq, timeout=90) as resp:
                    fd = os.open(tmp_path, os.O_WRONLY)
                    try:
                        pos = r0
                        while True:
                            buf = resp.read(2 * 1024 * 1024)
                            if not buf:
                                break
                            os.pwrite(fd, buf, pos)
                            pos += len(buf)
                        if pos != r1 + 1:
                            raise IOError(f"Short read {pos - r0} != {r1 - r0 + 1}")
                    finally:
                        os.close(fd)
                return
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f"Chunk {r0}-{r1} of {filename} failed: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))

    with cf.ThreadPoolExecutor(max_workers=n_conns) as ex:
        futs = [ex.submit(fetch_chunk, a, b) for a, b in ranges]
        for fut in futs:
            fut.result()

    os.replace(tmp_path, dst_path)
    fadvise_dontneed(dst_path)
    return size


# ---- Lightweight zero-copy safetensors reader (no torch needed!) ----

class SafeTensorReader:
    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        self.mm = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
        self.hlen = struct.unpack("<Q", self.mm[:8])[0]
        self.hdr = json.loads(self.mm[8 : 8 + self.hlen].decode("utf-8"))
        self.base = 8 + self.hlen

    def keys(self):
        return [k for k in self.hdr.keys() if k != "__metadata__"]

    def info(self, name: str) -> dict[str, Any]:
        return self.hdr[name]

    def raw_view(self, name: str) -> np.ndarray:
        meta = self.hdr[name]
        s, e = meta["data_offsets"]
        return np.frombuffer(self.mm, dtype=np.uint8, count=e - s, offset=self.base + s)

    def as_f32(self, name: str) -> np.ndarray:
        meta = self.hdr[name]
        dt = meta["dtype"]
        shape = tuple(meta["shape"])
        raw = self.raw_view(name)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u16.view(np.float32).reshape(shape)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported dtype {dt} for as_f32({name})")

    def as_bf16_u16(self, name: str) -> np.ndarray:
        meta = self.hdr[name]
        dt = meta["dtype"]
        shape = tuple(meta["shape"])
        raw = self.raw_view(name)
        if dt == "BF16":
            return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        if dt == "F32":
            u32 = np.frombuffer(raw, dtype=np.uint32)
            return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dt} for as_bf16_u16({name})")

    def close(self) -> None:
        try:
            gc.collect()
            self.mm.close()
        finally:
            try:
                if hasattr(os, "posix_fadvise") and self.size > 0:
                    os.posix_fadvise(self.fd, 0, self.size, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
            os.close(self.fd)


# ---- RFX1 64-byte-aligned binary shard writer (local + atomic SSH stream) ----

def build_rfx_header(entries: list[tuple[str, str, str, list[int], bytes | np.ndarray]],
                     meta: dict[str, Any]) -> tuple[bytes, list[memoryview]]:
    hdr_tensors: dict[str, Any] = {}
    views: list[memoryview] = []
    off = 0
    for name, dtype, layout, shape, buf in entries:
        mv = memoryview(buf).cast("B")
        nbytes = len(mv)
        pad = (-off) & 63
        off += pad
        hdr_tensors[name] = {
            "dtype": dtype,
            "layout": layout,
            "shape": list(shape),
            "offset": off,
            "nbytes": nbytes,
        }
        views.append(mv)
        off += nbytes
    hdr_obj = {"__meta__": meta, "tensors": hdr_tensors}
    jb = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    # Pad header so total prefix (16 + len(jb)) is a multiple of 64 bytes!
    pad_hdr = (-(16 + len(jb))) & 63
    jb_padded = jb + b" " * pad_hdr
    prefix = RFX_MAGIC + struct.pack("<Q", len(jb_padded)) + jb_padded
    return prefix, views


def write_rfx_local(path: str, entries: list[tuple[str, str, str, list[int], Any]],
                    meta: dict[str, Any]) -> int:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prefix, views = build_rfx_header(entries, meta)
    tmp = path + ".part"
    total = len(prefix)
    zeros64 = b"\x00" * 64
    with open(tmp, "wb", buffering=16 * 1024 * 1024) as f:
        f.write(prefix)
        off = 0
        for mv in views:
            pad = (-off) & 63
            if pad:
                f.write(zeros64[:pad])
                off += pad
                total += pad
            f.write(mv)
            off += len(mv)
            total += len(mv)
        f.flush()
    os.replace(tmp, path)
    fadvise_dontneed(path)
    return total


def stream_rfx_ssh(host: str, remote_path: str,
                   entries: list[tuple[str, str, str, list[int], Any]],
                   meta: dict[str, Any]) -> int:
    prefix, views = build_rfx_header(entries, meta)
    rdir = os.path.dirname(remote_path)
    tmp = remote_path + ".part"
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "Compression=no", host,
        f"mkdir -p '{rdir}' && cat > '{tmp}' && mv -f '{tmp}' '{remote_path}'"
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    total = len(prefix)
    zeros64 = b"\x00" * 64
    try:
        proc.stdin.write(prefix)
        off = 0
        for mv in views:
            pad = (-off) & 63
            if pad:
                proc.stdin.write(zeros64[:pad])
                off += pad
                total += pad
            proc.stdin.write(mv)
            off += len(mv)
            total += len(mv)
        proc.stdin.close()
    except Exception:
        proc.kill()
        proc.wait()
        raise
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"SSH stream failed (rc={rc}) -> {host}:{remote_path}")
    return total


def remote_file_exists(host: str, path: str) -> bool:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"test -f '{path}'"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0


def local_rfx_has_dtype(path: str, dtype_str: str) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(8192)
        return head.startswith(RFX_MAGIC) and (f'"{dtype_str}"'.encode("utf-8") in head)
    except OSError:
        return False


def remote_rfx_has_dtype(host: str, path: str, dtype_str: str) -> bool:
    cmd = f"test -f '{path}' && head -c 8192 '{path}' | grep -q '\"{dtype_str}\"'"
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, cmd],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0


# ---- Quantization primitives wrapping libling33_quant.so ----

def tile16_bytes(tt: str, rows: int, cols: int) -> int:
    nt = (rows + 15) // 16
    nb = cols // 32
    if tt == "MXFP4":
        return nt * nb * 16 * 17
    if tt == "Q4_16_UNIQ":
        return nt * nb * 16 * 18
    if tt == "Q8_0":
        return nt * nb * 16 * 34
    raise ValueError(tt)


def quant_f32_q8(lib: ctypes.CDLL, arr: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = a.shape
    out = np.empty(tile16_bytes("Q8_0", rows, cols), dtype=np.uint8)
    sqnr = lib.quant_f32_to_q8_tile16(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rows, cols, cols, 1,
    )
    return out, float(sqnr)


def quant_bf16_q8(lib: ctypes.CDLL, arr_u16: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.ascontiguousarray(arr_u16, dtype=np.uint16)
    rows, cols = a.shape
    out = np.empty(tile16_bytes("Q8_0", rows, cols), dtype=np.uint8)
    sqnr = lib.quant_bf16_to_q8_tile16(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rows, cols,
    )
    return out, float(sqnr)


def quant_bf16_mxfp4(lib: ctypes.CDLL, arr_u16: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.ascontiguousarray(arr_u16, dtype=np.uint16)
    rows, cols = a.shape
    out = np.empty(tile16_bytes("MXFP4", rows, cols), dtype=np.uint8)
    sqnr = lib.quant_bf16_to_mxfp4_tile16(
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rows, cols,
    )
    return out, float(sqnr)


def dequant_fp8_tensor(lib: ctypes.CDLL, st: SafeTensorReader, name_w: str) -> np.ndarray:
    meta = st.info(name_w)
    if meta["dtype"] != "F8_E4M3":
        return st.as_f32(name_w)
    name_s = name_w + "_scale_inv"
    rows, cols = meta["shape"]
    fp8 = np.ascontiguousarray(st.raw_view(name_w))
    sc = np.ascontiguousarray(st.as_f32(name_s))
    out = np.empty((rows, cols), dtype=np.float32)
    lib.dequant_fp8_b128_to_f32(
        fp8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rows, cols, 128, 128,
    )
    return out


# ---- DSpark Quantizer (local BF16 12 GB -> Rank-0 dspark.rfx ~3.49 GiB) ----

def quantize_dspark(lib: ctypes.CDLL, dspark_dir: str, out_r0_dir: str,
                    quant_mode: str = "mxfp4", force: bool = False) -> None:
    out_path = os.path.join(out_r0_dir, "dspark.rfx")
    want_dt = "Q4_16_UNIQ" if quant_mode == "uniq4" else "MXFP4"
    if not force and local_rfx_has_dtype(out_path, want_dt):
        print(f"[dspark] Already exists ({want_dt}): {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB), skipping.", flush=True)
        return

    st_path = os.path.join(dspark_dir, "draft_model.safetensors")
    if not os.path.exists(st_path):
        raise FileNotFoundError(f"Missing DSpark checkpoint: {st_path}")

    t0 = time.time()
    print(f"[dspark] Quantizing ({want_dt}) {st_path} -> {out_path} ...", flush=True)
    st = SafeTensorReader(st_path)
    entries: list[tuple[str, str, str, list[int], Any]] = []
    q8_sqnrs = []
    exp_sqnrs = []

    def add_f32(dst_name: str, src_name: str) -> None:
        arr = np.ascontiguousarray(st.as_f32(src_name), dtype=np.float32)
        entries.append((dst_name, "F32", "ROW_MAJOR", list(arr.shape), arr))

    def add_bf16(dst_name: str, src_name: str) -> None:
        arr = np.ascontiguousarray(st.as_bf16_u16(src_name), dtype=np.uint16)
        entries.append((dst_name, "BF16", "ROW_MAJOR", list(arr.shape), arr))

    def add_q8(dst_name: str, src_name: str) -> None:
        arr = st.as_bf16_u16(src_name)
        q, snr = quant_bf16_q8(lib, arr)
        q8_sqnrs.append(snr)
        entries.append((dst_name, "Q8_0", "TILE16_SWIZ", list(arr.shape), q))

    # Global DSpark tensors
    add_q8("dspark.target_proj", "dspark.target_proj.weight")
    add_f32("dspark.target_norm", "dspark.target_norm.weight")
    add_f32("dspark.final_layernorm", "dspark.final_layernorm.weight")
    add_bf16("dspark.markov_w1", "dspark.markov_head.markov_w1.weight")
    add_bf16("dspark.markov_w2", "dspark.markov_head.markov_w2.weight")
    add_f32("dspark.conf_weight", "dspark.confidence_head.proj.weight")
    add_f32("dspark.conf_bias", "dspark.confidence_head.proj.bias")

    n_draft_exp = 128
    gu_exp_b = tile16_bytes(want_dt, MOE_INTER, H)
    dn_exp_b = tile16_bytes(want_dt, H, MOE_INTER)

    for d in range(3):
        p = f"dspark.layers.{d}"
        dp = f"dspark.l{d}"
        add_f32(f"{dp}.input_layernorm", f"{p}.input_layernorm.weight")
        add_f32(f"{dp}.post_attention_layernorm", f"{p}.post_attention_layernorm.weight")
        add_f32(f"{dp}.q_a_layernorm", f"{p}.attention.q_a_layernorm.weight")
        add_f32(f"{dp}.kv_a_layernorm", f"{p}.attention.kv_a_layernorm.weight")
        add_q8(f"{dp}.q_a_proj", f"{p}.attention.q_a_proj.weight")
        add_q8(f"{dp}.q_b_proj", f"{p}.attention.q_b_proj.weight")
        add_q8(f"{dp}.kv_a_proj", f"{p}.attention.kv_a_proj_with_mqa.weight")
        add_q8(f"{dp}.dense", f"{p}.attention.dense.weight")
        add_f32(f"{dp}.g_proj", f"{p}.attention.g_proj.weight")

        # Pre-split kv_b_proj [16384, 512] -> absorbed w_kc [64, 128, 512] & w_vc [64, 512, 128] in BF16!
        kvb = st.as_bf16_u16(f"{p}.attention.kv_b_proj.weight").reshape(64, 256, 512)
        w_kc = np.ascontiguousarray(kvb[:, :128, :], dtype=np.uint16)
        w_vc = np.ascontiguousarray(kvb[:, 128:, :].transpose(0, 2, 1), dtype=np.uint16)
        entries.append((f"{dp}.w_kc", "BF16", "ROW_MAJOR", [64, 128, 512], w_kc))
        entries.append((f"{dp}.w_vc", "BF16", "ROW_MAJOR", [64, 512, 128], w_vc))

        # Router
        add_f32(f"{dp}.gate_weight", f"{p}.mlp.gate.weight")
        add_f32(f"{dp}.gate_bias", f"{p}.mlp.gate.expert_bias")

        # 128 routed experts -> MXFP4 or Q4_16_UNIQ AMD_TILE16_SWIZ
        eg = np.empty((n_draft_exp, gu_exp_b), dtype=np.uint8)
        eu = np.empty((n_draft_exp, gu_exp_b), dtype=np.uint8)
        ed = np.empty((n_draft_exp, dn_exp_b), dtype=np.uint8)
        if quant_mode == "uniq4":
            sg_arr = np.empty(n_draft_exp, dtype=np.float32)
            su_arr = np.empty(n_draft_exp, dtype=np.float32)
            sd_arr = np.empty(n_draft_exp, dtype=np.float32)
            sc3 = (ctypes.c_float * 3)()
            sq3 = (ctypes.c_double * 3)()
            for e in range(n_draft_exp):
                bg = np.ascontiguousarray(st.as_bf16_u16(f"{p}.mlp.experts.{e}.gate_proj.weight"), dtype=np.uint16)
                bu = np.ascontiguousarray(st.as_bf16_u16(f"{p}.mlp.experts.{e}.up_proj.weight"), dtype=np.uint16)
                bd = np.ascontiguousarray(st.as_bf16_u16(f"{p}.mlp.experts.{e}.down_proj.weight"), dtype=np.uint16)
                lib.quant_expert_bf16_uniq4_tile16(
                    bg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    bu.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    bd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    MOE_INTER, H, 1,
                    eg[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    eu[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ed[e].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    sc3, sq3,
                )
                sg_arr[e], su_arr[e], sd_arr[e] = sc3[0], sc3[1], sc3[2]
                exp_sqnrs.extend([sq3[0], sq3[1], sq3[2]])
            entries.append((f"{dp}.exps_gate", "Q4_16_UNIQ", "TILE16_SWIZ", [n_draft_exp, MOE_INTER, H], eg))
            entries.append((f"{dp}.exps_gate.scale", "F32", "ROW_MAJOR", [n_draft_exp], sg_arr))
            entries.append((f"{dp}.exps_up",   "Q4_16_UNIQ", "TILE16_SWIZ", [n_draft_exp, MOE_INTER, H], eu))
            entries.append((f"{dp}.exps_up.scale", "F32", "ROW_MAJOR", [n_draft_exp], su_arr))
            entries.append((f"{dp}.exps_down", "Q4_16_UNIQ", "TILE16_SWIZ", [n_draft_exp, H, MOE_INTER], ed))
            entries.append((f"{dp}.exps_down.scale", "F32", "ROW_MAJOR", [n_draft_exp], sd_arr))
        else:
            for e in range(n_draft_exp):
                qg, sg = quant_bf16_mxfp4(lib, st.as_bf16_u16(f"{p}.mlp.experts.{e}.gate_proj.weight"))
                qu, su = quant_bf16_mxfp4(lib, st.as_bf16_u16(f"{p}.mlp.experts.{e}.up_proj.weight"))
                qd, sd = quant_bf16_mxfp4(lib, st.as_bf16_u16(f"{p}.mlp.experts.{e}.down_proj.weight"))
                eg[e] = qg
                eu[e] = qu
                ed[e] = qd
                exp_sqnrs.extend([sg, su, sd])
            entries.append((f"{dp}.exps_gate", "MXFP4", "TILE16_SWIZ", [n_draft_exp, MOE_INTER, H], eg))
            entries.append((f"{dp}.exps_up",   "MXFP4", "TILE16_SWIZ", [n_draft_exp, MOE_INTER, H], eu))
            entries.append((f"{dp}.exps_down", "MXFP4", "TILE16_SWIZ", [n_draft_exp, H, MOE_INTER], ed))

    st.close()
    shutil.copy2(os.path.join(dspark_dir, "config.json"), os.path.join(out_r0_dir, "dspark_config.json"))
    meta = {
        "kind": "ling33_dspark_mla",
        "quant": f"{want_dt}_Q8_BF16_TUNED",
        "q8_sqnr_db": round(float(np.mean(q8_sqnrs)), 2),
        "expert_sqnr_db": round(float(np.mean(exp_sqnrs)), 2),
        "mxfp4_sqnr_db": round(float(np.mean(exp_sqnrs)), 2),
    }
    nbytes = write_rfx_local(out_path, entries, meta)
    print(
        f"[dspark] DONE in {time.time()-t0:.1f}s -> {nbytes/1e9:.2f} GB "
        f"(Q8 SQNR={meta['q8_sqnr_db']:.2f} dB, {want_dt} SQNR={meta['expert_sqnr_db']:.2f} dB)",
        flush=True,
    )


# ---- Native Qwen3-MoE-ViT Vision Encoder Extractor (Rank 0 only, ~0.88 GiB BF16/F32) ----

def extract_vision_rfx(wm: dict[str, str], out_r0_dir: str, scratch_dir: str,
                       token: str | None, n_conns: int = 8, force: bool = False) -> None:
    out_path = os.path.join(out_r0_dir, "vision.rfx")
    if not force and os.path.exists(out_path) and os.path.getsize(out_path) > 100 * 1024 * 1024:
        print(f"[vision] Already exists: {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB), skipping.", flush=True)
        return

    vis_keys = sorted(k for k in wm if k.startswith("model.visual.") or k.startswith("linear_proj."))
    vis_shards = sorted({wm[k] for k in vis_keys})
    if not vis_keys:
        print("[vision] No model.visual.* / linear_proj.* keys found in index.json; skipping.", flush=True)
        return

    t0 = time.time()
    print(f"[vision] Extracting {len(vis_keys)} vision tensors from {vis_shards} -> {out_path} ...", flush=True)
    entries: list[tuple[str, str, str, list[int], Any]] = []

    def map_vis_name(k: str) -> tuple[str, str]:
        # Returns (dst_name, "BF16" | "F32")
        if k == "model.visual.patch_embed.proj.weight": return "vis.patch_embed.w", "BF16"
        if k == "model.visual.patch_embed.proj.bias":   return "vis.patch_embed.b", "F32"
        if k == "model.visual.pos_embed.weight":        return "vis.pos_embed", "F32"
        if k == "model.visual.merger.norm.weight":      return "vis.merger.norm.w", "F32"
        if k == "model.visual.merger.norm.bias":        return "vis.merger.norm.b", "F32"
        if k == "linear_proj.0.weight":                 return "vis.proj0.w", "BF16"
        if k == "linear_proj.0.bias":                   return "vis.proj0.b", "F32"
        if k == "linear_proj.2.weight":                 return "vis.proj2.w", "BF16"
        if k == "linear_proj.2.bias":                   return "vis.proj2.b", "F32"
        m = re.match(r"^model\.visual\.blocks\.(\d+)\.(.+)$", k)
        if m:
            b, sub = int(m.group(1)), m.group(2)
            tbl = {
                "norm1.weight": (f"vis.b{b}.norm1.w", "F32"),
                "norm1.bias":   (f"vis.b{b}.norm1.b", "F32"),
                "norm2.weight": (f"vis.b{b}.norm2.w", "F32"),
                "norm2.bias":   (f"vis.b{b}.norm2.b", "F32"),
                "attn.qkv.weight":  (f"vis.b{b}.qkv.w", "BF16"),
                "attn.qkv.bias":    (f"vis.b{b}.qkv.b", "F32"),
                "attn.proj.weight": (f"vis.b{b}.proj.w", "BF16"),
                "attn.proj.bias":   (f"vis.b{b}.proj.b", "F32"),
                "mlp.linear_fc1.weight": (f"vis.b{b}.fc1.w", "BF16"),
                "mlp.linear_fc1.bias":   (f"vis.b{b}.fc1.b", "F32"),
                "mlp.linear_fc2.weight": (f"vis.b{b}.fc2.w", "BF16"),
                "mlp.linear_fc2.bias":   (f"vis.b{b}.fc2.b", "F32"),
            }
            if sub in tbl:
                return tbl[sub]
        raise ValueError(f"Unhandled Ling-3.3 vision tensor: {k}")

    for sh_name in vis_shards:
        sh_local = os.path.join(scratch_dir, sh_name)
        downloaded = False
        if not (os.path.exists(sh_local) and os.path.getsize(sh_local) > 100 * 1024 * 1024):
            td0 = time.time()
            sz = download_hf_file(sh_name, sh_local, token, n_conns=n_conns)
            downloaded = True
            print(f"[vision] Downloaded {sh_name} ({sz/1e9:.2f} GB in {time.time()-td0:.1f}s)", flush=True)
        st = SafeTensorReader(sh_local)
        try:
            for k in vis_keys:
                if wm[k] != sh_name:
                    continue
                dst_name, dt = map_vis_name(k)
                if dt == "BF16":
                    arr = np.ascontiguousarray(st.as_bf16_u16(k), dtype=np.uint16)
                    if dst_name == "vis.patch_embed.w":
                        arr = arr.reshape(arr.shape[0], -1)
                    entries.append((dst_name, "BF16", "ROW_MAJOR", list(arr.shape), arr))
                else:
                    arr = np.ascontiguousarray(st.as_f32(k), dtype=np.float32)
                    entries.append((dst_name, "F32", "ROW_MAJOR", list(arr.shape), arr))
        finally:
            st.close()
            if downloaded and os.path.exists(sh_local):
                os.remove(sh_local)

    meta = {
        "kind": "ling33_vision_vit",
        "arch": "qwen3_moe_vit",
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_heads": 16,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "num_position_embeddings": 2304,
        "out_hidden_size": 4096,
        "mrope_section": [8, 12, 12],
        "num_tensors": len(entries),
    }
    nbytes = write_rfx_local(out_path, entries, meta)
    print(f"[vision] DONE in {time.time()-t0:.1f}s -> {nbytes/1e9:.2f} GB ({len(entries)} tensors)", flush=True)


# ---- Main Target Model Streaming TP=2 Quantizer ----

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-r0", default="/home/caf/models/Ling-3.3-flash-MXFP4-Tuned-r0")
    ap.add_argument("--out-r1", default="/home/caf/models/Ling-3.3-flash-MXFP4-Tuned-r1")
    ap.add_argument("--r1-host", default="amd-halo")
    ap.add_argument("--dspark-dir", default="/home/caf/models/Ling-3.3-flash-dspark")
    ap.add_argument("--scratch-dir", default="/home/caf/models/_ling33_dl")
    ap.add_argument("--helper-so", default="/home/caf/ROCmFPX-Engine/build/libling33_quant.so")
    ap.add_argument("--quant", choices=["mxfp4", "uniq4"], default="mxfp4",
                    help="Routed MoE expert format: mxfp4 (4.25 bpw) or uniq4 (Q4_16_UNIQ 4.50 bpw via Apache-2.0 libuniq_quant.so)")
    ap.add_argument("--uniq-plugin", default="", help="Path to libuniq_quant.so (defaults to ROCMFPX_UNIQ_PLUGIN / ~/uniq-super-quant)")
    ap.add_argument("--reuse-trunk-from", default="", help="Hard-link identical Q8_0 trunk/globals/metadata from existing R0 dir (0 B disk)")
    ap.add_argument("--reuse-trunk-r1", default="", help="Hard-link identical Q8_0 trunk/globals/metadata from existing R1 dir on r1-host")
    ap.add_argument("--in-place-replace", action="store_true",
                    help="Atomically upgrade existing exps_XX.rfx shards in out-r0/out-r1 to --quant dtype (resumable per layer)")
    ap.add_argument("--dry-run-layer", type=int, default=-1,
                    help="Download ONLY this MoE layer's HF shard(s), compare MXFP4 vs Q4_16_UNIQ SQNR + SwiGLU output fidelity, delete shard, and exit (0 B disk)")
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--dspark-only", action="store_true")
    ap.add_argument("--vision-only", action="store_true", help="Extract ONLY vision.rfx (~0.88 GB BF16/F32) on Rank 0 and exit")
    ap.add_argument("--smoke-layer", type=int, default=-1, help="Test only this layer + globals and exit")
    args = ap.parse_args()

    exp_dtype = "Q4_16_UNIQ" if args.quant == "uniq4" else "MXFP4"
    lib = load_helper(args.helper_so)
    os.makedirs(args.scratch_dir, exist_ok=True)
    if args.dry_run_layer < 0:
        os.makedirs(args.out_r0, exist_ok=True)

    if args.quant == "uniq4" or args.dry_run_layer >= 0:
        ok_plug = lib.init_uniq_plugin(args.uniq_plugin.encode("utf-8") if args.uniq_plugin else b"")
        if not ok_plug:
            raise RuntimeError(
                "Failed to load Apache-2.0 UniQ plugin (libuniq_quant.so). "
                "Build uniq-super-quant/native or pass --uniq-plugin / ROCMFPX_UNIQ_PLUGIN."
            )

    # Bit-exact self-test of MXFP4 (+ Q4_16_UNIQ if enabled) Tile16 quant/dequant before touching any shard!
    rng = np.random.default_rng(42)
    test_w = (rng.standard_normal((64, 128)).astype(np.float32) * 0.05)
    q_buf = np.empty(tile16_bytes("MXFP4", 64, 128), dtype=np.uint8)
    snr_self = lib.quant_f32_to_mxfp4_tile16(
        test_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        64, 128, 128, 0,
    )
    rec = np.empty_like(test_w)
    lib.dequant_mxfp4_tile16_to_f32(
        q_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        64, 128,
    )
    snr_check = 10.0 * np.log10(np.sum(test_w.astype(np.float64)**2) / np.sum((test_w - rec).astype(np.float64)**2))
    assert abs(snr_self - snr_check) < 1e-4, f"MXFP4 self-test mismatch: {snr_self} vs {snr_check}"
    msg_self = f"MXFP4={snr_self:.2f} dB"

    if args.quant == "uniq4" or args.dry_run_layer >= 0:
        uq_buf = np.empty(tile16_bytes("Q4_16_UNIQ", 64, 128), dtype=np.uint8)
        psc = ctypes.c_float(1.0)
        snr_uq = lib.quant_f32_to_uniq4_tile16(
            test_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            uq_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            64, 128, ctypes.byref(psc), 0,
        )
        rec_u = np.empty_like(test_w)
        lib.dequant_uniq4_tile16_to_f32(
            uq_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            psc.value,
            rec_u.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            64, 128,
        )
        snr_ucheck = 10.0 * np.log10(np.sum(test_w.astype(np.float64)**2) / np.sum((test_w - rec_u).astype(np.float64)**2))
        assert abs(snr_uq - snr_ucheck) < 1e-3, f"Q4_16_UNIQ self-test mismatch: {snr_uq} vs {snr_ucheck}"
        msg_self += f", Q4_16_UNIQ={snr_uq:.2f} dB (gain={snr_uq - snr_self:+.2f} dB, scale={psc.value:.4e})"

    print(f"[init] libling33_quant.so self-test PASS (Gaussian SQNR: {msg_self})", flush=True)

    if args.dspark_only:
        quantize_dspark(lib, args.dspark_dir, args.out_r0, quant_mode=args.quant, force=args.in_place_replace)
        return

    token = get_hf_token()

    idx_path = os.path.join(args.scratch_dir, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        download_hf_file("model.safetensors.index.json", idx_path, token, n_conns=4)
    idx = json.loads(Path(idx_path).read_text())
    wm: dict[str, str] = idx["weight_map"]

    if args.vision_only:
        extract_vision_rfx(wm, args.out_r0, args.scratch_dir, token, n_conns=args.conns, force=args.in_place_replace)
        shutil.rmtree(args.scratch_dir, ignore_errors=True)
        return

    # ---- Dry-Run Mode: Measure real Ling-3.3 Layer SQNR & SwiGLU output fidelity (MXFP4 vs Q4_16_UNIQ) with 0 B persistent disk! ----
    if args.dry_run_layer >= FIRST_MOE:
        lid = args.dry_run_layer
        allow_sinq = 1 if lid < 64 else 0
        sh_needed = sorted({sh for k, sh in wm.items() if (m := RE_EXPERT.match(k)) and int(m.group(1)) == lid})
        print(f"[dry-run L{lid:02d}] Shards needed: {sh_needed} (allow_sinq={allow_sinq}, swiglu_limit={'0.0' if allow_sinq else '10.0'})", flush=True)
        pending: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
        mx_gu, mx_dn, uq_gu, uq_dn = [], [], [], []
        swiglu_mx_sqnr, swiglu_uq_sqnr = [], []
        x_probe = rng.standard_normal((16, H)).astype(np.float32) * 0.5
        s0_c, s1_c = ctypes.c_double(), ctypes.c_double()
        sc6 = (ctypes.c_float * 6)()
        sq6 = (ctypes.c_double * 6)()
        mx_gu_b = tile16_bytes("MXFP4", MOE_INTER_LOC, H)
        mx_dn_b = tile16_bytes("MXFP4", H, MOE_INTER_LOC)
        uq_gu_b = tile16_bytes("Q4_16_UNIQ", MOE_INTER_LOC, H)
        uq_dn_b = tile16_bytes("Q4_16_UNIQ", H, MOE_INTER_LOC)
        b_m0g = np.empty(mx_gu_b, dtype=np.uint8); b_m1g = np.empty(mx_gu_b, dtype=np.uint8)
        b_m0u = np.empty(mx_gu_b, dtype=np.uint8); b_m1u = np.empty(mx_gu_b, dtype=np.uint8)
        b_m0d = np.empty(mx_dn_b, dtype=np.uint8); b_m1d = np.empty(mx_dn_b, dtype=np.uint8)
        b_u0g = np.empty(uq_gu_b, dtype=np.uint8); b_u1g = np.empty(uq_gu_b, dtype=np.uint8)
        b_u0u = np.empty(uq_gu_b, dtype=np.uint8); b_u1u = np.empty(uq_gu_b, dtype=np.uint8)
        b_u0d = np.empty(uq_dn_b, dtype=np.uint8); b_u1d = np.empty(uq_dn_b, dtype=np.uint8)
        t_q_mx = 0.0; t_q_uq = 0.0
        n_exp_done = 0

        def swiglu_out(G: np.ndarray, U: np.ndarray, D: np.ndarray, X: np.ndarray, lim: float) -> np.ndarray:
            g = X @ G.T
            u = X @ U.T
            if lim > 0.0:
                g = np.minimum(g, lim)
                u = np.clip(u, -lim, lim)
            h = (g / (1.0 + np.exp(-g))) * u
            return h @ D.T

        for sh_name in sh_needed:
            sh_local = os.path.join(args.scratch_dir, sh_name)
            if not (os.path.exists(sh_local) and os.path.getsize(sh_local) > 100 * 1024 * 1024):
                td0 = time.time()
                sz = download_hf_file(sh_name, sh_local, token, n_conns=args.conns)
                print(f"[dry-run] Downloaded {sh_name} ({sz/1e9:.2f} GB in {time.time()-td0:.1f}s)", flush=True)
            st = SafeTensorReader(sh_local)
            try:
                for k, sh in wm.items():
                    if sh != sh_name:
                        continue
                    m = RE_EXPERT.match(k)
                    if not m or int(m.group(1)) != lid or m.group(4) != "weight":
                        continue
                    eid, proj = int(m.group(2)), m.group(3)
                    fp8 = np.array(st.raw_view(k), dtype=np.uint8, copy=True)
                    sc = np.ascontiguousarray(st.as_f32(k + "_scale_inv")).copy()
                    pending[eid][proj] = (fp8, sc)
                    if len(pending[eid]) == 3:
                        (g_f, g_s) = pending[eid]["gate_proj"]
                        (u_f, u_s) = pending[eid]["up_proj"]
                        (d_f, d_s) = pending[eid]["down_proj"]
                        del pending[eid]

                        t0 = time.time()
                        lib.quant_fp8_b128_tp2_mxfp4_tile16(g_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), g_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b_m0g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_m1g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), MOE_INTER, H, 0, ctypes.byref(s0_c), ctypes.byref(s1_c))
                        mx_gu.append(0.5 * (s0_c.value + s1_c.value))
                        lib.quant_fp8_b128_tp2_mxfp4_tile16(u_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), u_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b_m0u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_m1u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), MOE_INTER, H, 0, ctypes.byref(s0_c), ctypes.byref(s1_c))
                        mx_gu.append(0.5 * (s0_c.value + s1_c.value))
                        lib.quant_fp8_b128_tp2_mxfp4_tile16(d_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), d_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), b_m0d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_m1d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), H, MOE_INTER, 1, ctypes.byref(s0_c), ctypes.byref(s1_c))
                        mx_dn.append(0.5 * (s0_c.value + s1_c.value))
                        t_q_mx += time.time() - t0

                        t0 = time.time()
                        lib.quant_expert_fp8_tp2_uniq4_tile16(
                            g_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), g_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            u_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), u_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            d_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), d_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            MOE_INTER, H, allow_sinq,
                            b_u0g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_u0u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_u0d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            b_u1g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_u1u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), b_u1d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            sc6, sq6,
                        )
                        t_q_uq += time.time() - t0
                        uq_gu.append(0.5 * (sq6[0] + sq6[3]))
                        uq_gu.append(0.5 * (sq6[1] + sq6[4]))
                        uq_dn.append(0.5 * (sq6[2] + sq6[5]))

                        # End-to-end SwiGLU output SQNR check on 32 sampled experts (verifies perm + SINQ exact invariance!)
                        if eid % 16 == 0:
                            G0 = np.empty((MOE_INTER, H), dtype=np.float32); U0 = np.empty((MOE_INTER, H), dtype=np.float32); D0 = np.empty((H, MOE_INTER), dtype=np.float32)
                            lib.dequant_fp8_b128_to_f32(g_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), g_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), G0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), MOE_INTER, H, 128, 128)
                            lib.dequant_fp8_b128_to_f32(u_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), u_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), U0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), MOE_INTER, H, 128, 128)
                            lib.dequant_fp8_b128_to_f32(d_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), d_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), D0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), H, MOE_INTER, 128, 128)
                            lim = 0.0 if allow_sinq else 10.0
                            y_ref = swiglu_out(G0[:MOE_INTER_LOC], U0[:MOE_INTER_LOC], D0[:, :MOE_INTER_LOC], x_probe, lim)
                            # Reconstruct Rank-0 MXFP4 & Q4_16_UNIQ
                            Gm = np.empty((MOE_INTER_LOC, H), dtype=np.float32); Um = np.empty_like(Gm); Dm = np.empty((H, MOE_INTER_LOC), dtype=np.float32)
                            lib.dequant_mxfp4_tile16_to_f32(b_m0g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), Gm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), MOE_INTER_LOC, H)
                            lib.dequant_mxfp4_tile16_to_f32(b_m0u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), Um.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), MOE_INTER_LOC, H)
                            lib.dequant_mxfp4_tile16_to_f32(b_m0d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), Dm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), H, MOE_INTER_LOC)
                            y_mx = swiglu_out(Gm, Um, Dm, x_probe, lim)
                            Gu = np.empty((MOE_INTER_LOC, H), dtype=np.float32); Uu = np.empty_like(Gu); Du = np.empty((H, MOE_INTER_LOC), dtype=np.float32)
                            lib.dequant_uniq4_tile16_to_f32(b_u0g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), sc6[0], Gu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), MOE_INTER_LOC, H)
                            lib.dequant_uniq4_tile16_to_f32(b_u0u.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), sc6[1], Uu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), MOE_INTER_LOC, H)
                            lib.dequant_uniq4_tile16_to_f32(b_u0d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), sc6[2], Du.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), H, MOE_INTER_LOC)
                            y_uq = swiglu_out(Gu, Uu, Du, x_probe, lim)
                            s2 = float(np.sum(y_ref.astype(np.float64) ** 2))
                            swiglu_mx_sqnr.append(10.0 * np.log10(s2 / max(1e-30, float(np.sum((y_ref - y_mx).astype(np.float64) ** 2)))))
                            swiglu_uq_sqnr.append(10.0 * np.log10(s2 / max(1e-30, float(np.sum((y_ref - y_uq).astype(np.float64) ** 2)))))
                        n_exp_done += 1
            finally:
                st.close()
                if os.path.exists(sh_local):
                    os.remove(sh_local)

        shutil.rmtree(args.scratch_dir, ignore_errors=True)
        print(f"\n=== Ling-3.3 Layer {lid:02d} ({n_exp_done}/512 Experts) Head-to-Head Dry-Run ===", flush=True)
        print(f"  MXFP4      (4.25 bpw, {t_q_mx:5.1f}s): gu={np.mean(mx_gu):.2f} dB (min {np.min(mx_gu):.2f}) | dn={np.mean(mx_dn):.2f} dB (min {np.min(mx_dn):.2f}) | SwiGLU out={np.mean(swiglu_mx_sqnr):.2f} dB (min {np.min(swiglu_mx_sqnr):.2f})", flush=True)
        print(f"  Q4_16_UNIQ (4.50 bpw, {t_q_uq:5.1f}s): gu={np.mean(uq_gu):.2f} dB (min {np.min(uq_gu):.2f}) | dn={np.mean(uq_dn):.2f} dB (min {np.min(uq_dn):.2f}) | SwiGLU out={np.mean(swiglu_uq_sqnr):.2f} dB (min {np.min(swiglu_uq_sqnr):.2f})", flush=True)
        print(f"  DELTA      (+0.25 bpw, +5.88%):  gu={np.mean(uq_gu)-np.mean(mx_gu):+.2f} dB | dn={np.mean(uq_dn)-np.mean(mx_dn):+.2f} dB | SwiGLU out={np.mean(swiglu_uq_sqnr)-np.mean(swiglu_mx_sqnr):+.2f} dB (worst={np.min(swiglu_uq_sqnr)-np.min(swiglu_mx_sqnr):+.2f} dB)", flush=True)
        return

    # 1. Optional hard-link reuse of identical Q8_0 trunk/globals/metadata (0 B extra disk!)
    subprocess.run(["ssh", "-o", "BatchMode=yes", args.r1_host, f"mkdir -p '{args.out_r1}'"], check=True)
    if args.reuse_trunk_from:
        src_r0 = os.path.abspath(args.reuse_trunk_from)
        dst_r0 = os.path.abspath(args.out_r0)
        if src_r0 != dst_r0:
            for fn in METADATA_FILES + ["globals.rfx"] + [f"trunk_g{g}.rfx" for g in range(9)]:
                sp = os.path.join(src_r0, fn)
                dp = os.path.join(dst_r0, fn)
                if os.path.exists(sp) and not os.path.exists(dp):
                    os.link(sp, dp)
            print(f"[init] Hard-linked Q8_0 trunk/globals/metadata from {src_r0} -> {dst_r0}", flush=True)
    if args.reuse_trunk_r1:
        r_src = args.reuse_trunk_r1
        r_dst = args.out_r1
        if r_src != r_dst:
            files_q = " ".join(METADATA_FILES + ["globals.rfx"] + [f"trunk_g{g}.rfx" for g in range(9)])
            subprocess.run([
                "ssh", "-o", "BatchMode=yes", args.r1_host,
                f"for f in {files_q}; do [ -f '{r_src}/'\"$f\" ] && [ ! -f '{r_dst}/'\"$f\" ] && ln '{r_src}/'\"$f\" '{r_dst}/'\"$f\"; done; true"
            ], check=True)
            print(f"[init] Hard-linked R1 Q8_0 trunk/globals/metadata from {r_src} -> {r_dst}", flush=True)

    # 2. Download any missing metadata files
    print("[init] Checking HF metadata & index.json ...", flush=True)
    for mf in METADATA_FILES:
        dst = os.path.join(args.out_r0, mf)
        if not os.path.exists(dst):
            download_hf_file(mf, dst, token, n_conns=2)
    subprocess.run(
        ["scp", "-q", *[os.path.join(args.out_r0, mf) for mf in METADATA_FILES], f"{args.r1_host}:{args.out_r1}/"],
        check=True,
    )

    # Map each shard -> tensors inside it, and track which shards each layer needs
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    layer_shards: dict[int, set[str]] = defaultdict(set)
    global_shards: set[str] = set()
    for k, sh in wm.items():
        if k.startswith("model.visual.") or k.startswith("linear_proj."):
            continue
        shard_to_keys[sh].append(k)
        m = RE_LAYER.match(k)
        if m:
            layer_shards[int(m.group(1))].add(sh)
        elif k in ("model.word_embeddings.weight", "model.norm.weight", "lm_head.weight"):
            global_shards.add(sh)

    all_shards = sorted(shard_to_keys.keys())
    print(f"[init] Total HF shards to stream: {len(all_shards)} (layers=0..71, globals in {sorted(global_shards)})", flush=True)

    # Map non-expert trunk groups (9 groups of 8 layers: g0=L0..7 .. g8=L64..71) + globals
    # Peak RAM per group is only ~2.0 GiB total across R0+R1 (safe even while a 154 GiB model is live!).
    NUM_TRUNK_GROUPS = 9  # 9 * 8 = 72 layers
    grp_shards: dict[int, set[str]] = {g: set() for g in range(NUM_TRUNK_GROUPS)}
    for k, sh in wm.items():
        if k.startswith("model.visual.") or k.startswith("linear_proj."):
            continue
        m = RE_LAYER.match(k)
        if m and ".mlp.experts." not in k:
            lid = int(m.group(1))
            grp_shards[lid // 8].add(sh)

    done_globals = (
        os.path.exists(os.path.join(args.out_r0, "globals.rfx"))
        and remote_file_exists(args.r1_host, os.path.join(args.out_r1, "globals.rfx"))
    )
    done_tgroups: set[int] = set()
    for g in range(NUM_TRUNK_GROUPS):
        f0 = os.path.join(args.out_r0, f"trunk_g{g}.rfx")
        f1 = os.path.join(args.out_r1, f"trunk_g{g}.rfx")
        if os.path.exists(f0) and remote_file_exists(args.r1_host, f1):
            done_tgroups.add(g)

    done_exps: set[int] = set()
    for lid in range(FIRST_MOE, NUM_LAYERS):
        f0 = os.path.join(args.out_r0, f"exps_{lid:02d}.rfx")
        f1 = os.path.join(args.out_r1, f"exps_{lid:02d}.rfx")
        if args.in_place_replace:
            if local_rfx_has_dtype(f0, exp_dtype) and remote_rfx_has_dtype(args.r1_host, f1, exp_dtype):
                done_exps.add(lid)
        else:
            if os.path.exists(f0) and remote_file_exists(args.r1_host, f1):
                done_exps.add(lid)
    print(
        f"[init] Resumable check ({exp_dtype}): globals={done_globals}, trunk_groups={len(done_tgroups)}/{NUM_TRUNK_GROUPS}, "
        f"exps={len(done_exps)}/68",
        flush=True,
    )

    # Map expert shards -> which layers' experts are in each shard
    exp_layer_shards: dict[int, set[str]] = defaultdict(set)
    for k, sh in wm.items():
        m = RE_EXPERT.match(k)
        if m:
            exp_layer_shards[int(m.group(1))].add(sh)

    # Determine which shards we actually need to download
    target_exp_layers = {args.smoke_layer} if args.smoke_layer >= FIRST_MOE else set(range(FIRST_MOE, NUM_LAYERS))
    needed_shards: set[str] = set()
    if not done_globals:
        needed_shards |= global_shards
    for g in range(NUM_TRUNK_GROUPS):
        if g not in done_tgroups:
            needed_shards |= grp_shards[g]
    for lid in target_exp_layers:
        if lid not in done_exps:
            needed_shards |= exp_layer_shards[lid]

    shards_to_run = [s for s in all_shards if s in needed_shards]
    print(f"[init] Shards to stream now: {len(shards_to_run)}/{len(all_shards)}", flush=True)

    # Bounded-RAM accumulators (flushed per group/layer -> peak RAM <= 4.2 GiB!)
    glob_seen: set[str] = set()
    glob_r0: list[tuple[str, str, str, list[int], Any]] = []
    glob_r1: list[tuple[str, str, str, list[int], Any]] = []
    glob_sqnrs: list[float] = []

    tgrp_seen: dict[int, set[str]] = defaultdict(set)
    tgrp_r0: dict[int, list[tuple[str, str, str, list[int], Any]]] = defaultdict(list)
    tgrp_r1: dict[int, list[tuple[str, str, str, list[int], Any]]] = defaultdict(list)
    tgrp_sqnrs: dict[int, list[float]] = defaultdict(list)

    gu_exp_b = tile16_bytes(exp_dtype, MOE_INTER_LOC, H)
    dn_exp_b = tile16_bytes(exp_dtype, H, MOE_INTER_LOC)
    exp_state: dict[int, dict[str, Any]] = {}
    pending_uniq: dict[tuple[int, int], dict[str, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    layer_sqnr_summary: dict[int, dict[str, float]] = {}

    def get_exp_buf(lid: int) -> dict[str, Any]:
        if lid not in exp_state:
            st_d: dict[str, Any] = {
                "r0_gate": np.empty((NUM_EXPERTS, gu_exp_b), dtype=np.uint8),
                "r0_up":   np.empty((NUM_EXPERTS, gu_exp_b), dtype=np.uint8),
                "r0_down": np.empty((NUM_EXPERTS, dn_exp_b), dtype=np.uint8),
                "r1_gate": np.empty((NUM_EXPERTS, gu_exp_b), dtype=np.uint8),
                "r1_up":   np.empty((NUM_EXPERTS, gu_exp_b), dtype=np.uint8),
                "r1_down": np.empty((NUM_EXPERTS, dn_exp_b), dtype=np.uint8),
                "seen_shards": set(),
                "n_done": 0,
                "sqnr_gu": [],
                "sqnr_dn": [],
            }
            if exp_dtype == "Q4_16_UNIQ":
                for k_sc in ("r0_gs", "r0_us", "r0_ds", "r1_gs", "r1_us", "r1_ds"):
                    st_d[k_sc] = np.ones(NUM_EXPERTS, dtype=np.float32)
            exp_state[lid] = st_d
        return exp_state[lid]

    def process_global_tensor(st: SafeTensorReader, k: str) -> None:
        if k == "model.word_embeddings.weight":
            arr = np.ascontiguousarray(st.as_bf16_u16(k), dtype=np.uint16)
            glob_r0.append(("word_embeddings", "BF16", "ROW_MAJOR", list(arr.shape), arr))
            glob_r1.append(("word_embeddings", "BF16", "ROW_MAJOR", list(arr.shape), arr))
        elif k == "model.norm.weight":
            arr = np.ascontiguousarray(st.as_f32(k), dtype=np.float32)
            glob_r0.append(("norm", "F32", "ROW_MAJOR", list(arr.shape), arr))
            glob_r1.append(("norm", "F32", "ROW_MAJOR", list(arr.shape), arr))
        elif k == "lm_head.weight":
            arr = st.as_bf16_u16(k)
            q, snr = quant_bf16_q8(lib, arr)
            glob_sqnrs.append(snr)
            glob_r0.append(("lm_head", "Q8_0", "TILE16_SWIZ", list(arr.shape), q))

    def process_layer_trunk_tensor(st: SafeTensorReader, k: str, g_r0: list, g_r1: list, g_sqnrs: list) -> None:
        m = RE_LAYER.match(k)
        if not m:
            return
        lid = int(m.group(1))
        sub = m.group(2)
        if sub.endswith(".weight_scale_inv"):
            return

        lp = f"l{lid}"

        def add_rep_f32(name: str) -> None:
            arr = np.ascontiguousarray(st.as_f32(k), dtype=np.float32)
            g_r0.append((f"{lp}.{name}", "F32", "ROW_MAJOR", list(arr.shape), arr))
            g_r1.append((f"{lp}.{name}", "F32", "ROW_MAJOR", list(arr.shape), arr))

        def add_row_f32(name: str) -> None:
            arr = st.as_f32(k)
            h0 = arr.shape[0] // 2
            a0 = np.ascontiguousarray(arr[:h0], dtype=np.float32)
            a1 = np.ascontiguousarray(arr[h0:], dtype=np.float32)
            g_r0.append((f"{lp}.{name}", "F32", "ROW_MAJOR", list(a0.shape), a0))
            g_r1.append((f"{lp}.{name}", "F32", "ROW_MAJOR", list(a1.shape), a1))

        def add_row_bf16(name: str) -> None:
            arr = st.as_bf16_u16(k)
            h0 = arr.shape[0] // 2
            a0 = np.ascontiguousarray(arr[:h0], dtype=np.uint16)
            a1 = np.ascontiguousarray(arr[h0:], dtype=np.uint16)
            g_r0.append((f"{lp}.{name}", "BF16", "ROW_MAJOR", list(a0.shape), a0))
            g_r1.append((f"{lp}.{name}", "BF16", "ROW_MAJOR", list(a1.shape), a1))

        def add_rep_q8(name: str) -> None:
            w = dequant_fp8_tensor(lib, st, k)
            q, snr = quant_f32_q8(lib, w)
            g_sqnrs.append(snr)
            g_r0.append((f"{lp}.{name}", "Q8_0", "TILE16_SWIZ", list(w.shape), q))
            g_r1.append((f"{lp}.{name}", "Q8_0", "TILE16_SWIZ", list(w.shape), q))

        def add_row_q8(name: str) -> None:
            w = dequant_fp8_tensor(lib, st, k)
            h0 = w.shape[0] // 2
            q0, s0 = quant_f32_q8(lib, w[:h0])
            q1, s1 = quant_f32_q8(lib, w[h0:])
            g_sqnrs.extend([s0, s1])
            g_r0.append((f"{lp}.{name}", "Q8_0", "TILE16_SWIZ", [h0, w.shape[1]], q0))
            g_r1.append((f"{lp}.{name}", "Q8_0", "TILE16_SWIZ", [w.shape[0] - h0, w.shape[1]], q1))

        def add_col_q8(name: str) -> None:
            w = dequant_fp8_tensor(lib, st, k)
            h1 = w.shape[1] // 2
            q0, s0 = quant_f32_q8(lib, w[:, :h1])
            q1, s1 = quant_f32_q8(lib, w[:, h1:])
            g_sqnrs.extend([s0, s1])
            g_r0.append((f"{lp}.{name}", "Q8_0", "TILE16_SWIZ", [w.shape[0], h1], q0))
            g_r1.append((f"{lp}.{name}", "Q8_0", "TILE16_SWIZ", [w.shape[0], w.shape[1] - h1], q1))

        if sub == "input_layernorm.weight":
            add_rep_f32("input_layernorm")
        elif sub == "post_attention_layernorm.weight":
            add_rep_f32("post_attention_layernorm")
        elif lid not in CSA_LAYERS and sub.startswith("attention."):
            if sub == "attention.q_proj.weight": add_row_q8("attn.q_proj")
            elif sub == "attention.k_proj.weight": add_row_q8("attn.k_proj")
            elif sub == "attention.v_proj.weight": add_row_q8("attn.v_proj")
            elif sub == "attention.f_proj.weight": add_row_q8("attn.f_proj")
            elif sub == "attention.g_proj.weight": add_row_q8("attn.g_proj")
            elif sub == "attention.o_proj.weight": add_col_q8("attn.o_proj")
            elif sub == "attention.b_proj.weight": add_row_f32("attn.b_proj")
            elif sub == "attention.q_conv1d.weight":
                arr = st.as_f32(k).reshape(8192, 4)
                g_r0.append((f"{lp}.attn.q_conv1d", "F32", "ROW_MAJOR", [4096, 4], np.ascontiguousarray(arr[:4096], dtype=np.float32)))
                g_r1.append((f"{lp}.attn.q_conv1d", "F32", "ROW_MAJOR", [4096, 4], np.ascontiguousarray(arr[4096:], dtype=np.float32)))
            elif sub == "attention.k_conv1d.weight":
                arr = st.as_f32(k).reshape(8192, 4)
                g_r0.append((f"{lp}.attn.k_conv1d", "F32", "ROW_MAJOR", [4096, 4], np.ascontiguousarray(arr[:4096], dtype=np.float32)))
                g_r1.append((f"{lp}.attn.k_conv1d", "F32", "ROW_MAJOR", [4096, 4], np.ascontiguousarray(arr[4096:], dtype=np.float32)))
            elif sub == "attention.v_conv1d.weight":
                arr = st.as_f32(k).reshape(8192, 4)
                g_r0.append((f"{lp}.attn.v_conv1d", "F32", "ROW_MAJOR", [4096, 4], np.ascontiguousarray(arr[:4096], dtype=np.float32)))
                g_r1.append((f"{lp}.attn.v_conv1d", "F32", "ROW_MAJOR", [4096, 4], np.ascontiguousarray(arr[4096:], dtype=np.float32)))
            elif sub == "attention.A_log":
                arr = st.as_f32(k).reshape(-1)
                g_r0.append((f"{lp}.attn.A_log", "F32", "ROW_MAJOR", [32], np.ascontiguousarray(arr[:32], dtype=np.float32)))
                g_r1.append((f"{lp}.attn.A_log", "F32", "ROW_MAJOR", [32], np.ascontiguousarray(arr[32:], dtype=np.float32)))
            elif sub == "attention.dt_bias":
                arr = st.as_f32(k).reshape(-1)
                g_r0.append((f"{lp}.attn.dt_bias", "F32", "ROW_MAJOR", [4096], np.ascontiguousarray(arr[:4096], dtype=np.float32)))
                g_r1.append((f"{lp}.attn.dt_bias", "F32", "ROW_MAJOR", [4096], np.ascontiguousarray(arr[4096:], dtype=np.float32)))
            elif sub == "attention.o_norm.weight":
                add_rep_f32("attn.o_norm")
            else:
                raise ValueError(f"Unhandled KDA tensor: {k}")
        elif lid in CSA_LAYERS and sub.startswith("attention."):
            if sub == "attention.q_a_proj.weight": add_rep_q8("attn.q_a_proj")
            elif sub == "attention.q_a_layernorm.weight": add_rep_f32("attn.q_a_layernorm")
            elif sub == "attention.q_b_proj.weight": add_row_q8("attn.q_b_proj")
            elif sub == "attention.kv_a_proj_with_mqa.weight": add_rep_q8("attn.kv_a_proj")
            elif sub == "attention.kv_a_layernorm.weight": add_rep_f32("attn.kv_a_layernorm")
            elif sub == "attention.w_kc": add_row_bf16("attn.w_kc")
            elif sub == "attention.w_vc": add_row_bf16("attn.w_vc")
            elif sub == "attention.g_proj.weight": add_row_f32("attn.g_proj")
            elif sub == "attention.dense.weight": add_col_q8("attn.dense")
            elif sub == "attention.indexer.wq_b.weight": add_rep_q8("idx.wq_b")
            elif sub == "attention.indexer.wk.weight": add_rep_q8("idx.wk")
            elif sub == "attention.indexer.wk_gate.weight": add_rep_q8("idx.wk_gate")
            elif sub == "attention.indexer.wk_gate_ape": add_rep_f32("idx.wk_gate_ape")
            elif sub == "attention.indexer.k_norm.weight": add_rep_f32("idx.k_norm_w")
            elif sub == "attention.indexer.k_norm.bias": add_rep_f32("idx.k_norm_b")
            elif sub == "attention.indexer.weights_proj.weight": add_rep_f32("idx.weights_proj")
            else:
                raise ValueError(f"Unhandled CSA tensor: {k}")
        elif lid < FIRST_MOE and sub.startswith("mlp."):
            if sub == "mlp.gate_proj.weight": add_row_q8("mlp.gate_proj")
            elif sub == "mlp.up_proj.weight": add_row_q8("mlp.up_proj")
            elif sub == "mlp.down_proj.weight": add_col_q8("mlp.down_proj")
            else:
                raise ValueError(f"Unhandled dense MLP tensor: {k}")
        elif lid >= FIRST_MOE and sub.startswith("mlp."):
            if sub == "mlp.gate.weight": add_rep_f32("mlp.gate_weight")
            elif sub == "mlp.gate.expert_bias": add_rep_f32("mlp.gate_bias")
            elif sub == "mlp.shared_experts.gate_proj.weight": add_row_q8("mlp.shexp_gate")
            elif sub == "mlp.shared_experts.up_proj.weight": add_row_q8("mlp.shexp_up")
            elif sub == "mlp.shared_experts.down_proj.weight": add_col_q8("mlp.shexp_down")
            else:
                raise ValueError(f"Unhandled MoE non-expert tensor: {k}")

    # Stream shards one by one (strictly bounded RAM <= 4.2 GiB, peak scratch disk = 1 shard)!
    t_start = time.time()
    for si, sh_name in enumerate(shards_to_run, 1):
        sh_local = os.path.join(args.scratch_dir, sh_name)
        td0 = time.time()
        if os.path.exists(sh_local) and os.path.getsize(sh_local) > 100 * 1024 * 1024:
            sz = os.path.getsize(sh_local)
            print(f"[{si:2d}/{len(shards_to_run)}] Reusing local {sh_name} ({sz/1e9:.2f} GB)", flush=True)
        else:
            sz = download_hf_file(sh_name, sh_local, token, n_conns=args.conns)
            td = time.time() - td0
            print(f"[{si:2d}/{len(shards_to_run)}] Downloaded {sh_name} ({sz/1e9:.2f} GB in {td:.1f}s = {sz/max(td,1e-3)/1e6:.0f} MB/s)", flush=True)

        tq0 = time.time()
        st = SafeTensorReader(sh_local)
        keys_in_sh = shard_to_keys[sh_name]

        # 1) Global tensors
        if not done_globals and sh_name in global_shards:
            for k in keys_in_sh:
                if k in ("model.word_embeddings.weight", "model.norm.weight", "lm_head.weight"):
                    process_global_tensor(st, k)
            glob_seen.add(sh_name)
            if glob_seen >= global_shards:
                meta = {"kind": "ling33_globals", "tp_world": 2,
                        "lm_head_q8_sqnr_db": round(float(np.mean(glob_sqnrs)), 2) if glob_sqnrs else 0.0}
                with cf.ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(write_rfx_local, os.path.join(args.out_r0, "globals.rfx"), glob_r0, dict(meta, tp_rank=0))
                    f1 = ex.submit(stream_rfx_ssh, args.r1_host, os.path.join(args.out_r1, "globals.rfx"), glob_r1, dict(meta, tp_rank=1))
                    b0, b1 = f0.result(), f1.result()
                print(f"  [globals] FLUSHED R0={b0/1e9:.2f}GB R1={b1/1e9:.2f}GB (lm_head Q8={meta['lm_head_q8_sqnr_db']:.2f}dB)", flush=True)
                glob_r0.clear(); glob_r1.clear(); done_globals = True; gc.collect()

        # 2) Non-expert trunk groups (processed & flushed 1 group of 8 layers at a time -> ~2.0 GiB RAM!)
        grp_keys: dict[int, list[str]] = defaultdict(list)
        for k in keys_in_sh:
            if ".mlp.experts." not in k:
                m = RE_LAYER.match(k)
                if m:
                    g = int(m.group(1)) // 8
                    if g not in done_tgroups:
                        grp_keys[g].append(k)
        for g in sorted(grp_keys.keys()):
            for k in grp_keys[g]:
                process_layer_trunk_tensor(st, k, tgrp_r0[g], tgrp_r1[g], tgrp_sqnrs[g])
            tgrp_seen[g].add(sh_name)
            if tgrp_seen[g] >= grp_shards[g]:
                sq = round(float(np.mean(tgrp_sqnrs[g])), 2) if tgrp_sqnrs[g] else 0.0
                meta = {"kind": "ling33_trunk_group", "group_id": g, "layer_start": g*8, "layer_end": g*8+7,
                        "tp_world": 2, "q8_sqnr_db": sq}
                with cf.ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(write_rfx_local, os.path.join(args.out_r0, f"trunk_g{g}.rfx"), tgrp_r0[g], dict(meta, tp_rank=0))
                    f1 = ex.submit(stream_rfx_ssh, args.r1_host, os.path.join(args.out_r1, f"trunk_g{g}.rfx"), tgrp_r1[g], dict(meta, tp_rank=1))
                    b0, b1 = f0.result(), f1.result()
                print(f"  [trunk_g{g} L{g*8:02d}..{g*8+7:02d}] FLUSHED R0={b0/1e9:.2f}GB R1={b1/1e9:.2f}GB (Q8 SQNR={sq:.2f}dB)", flush=True)
                del tgrp_r0[g], tgrp_r1[g], tgrp_sqnrs[g]
                done_tgroups.add(g)
                gc.collect()

        # 3) Routed MoE experts grouped by layer_id ascending so Layer L flushes & frees BEFORE Layer L+1 allocates!
        exp_by_layer: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
        for k in keys_in_sh:
            m = RE_EXPERT.match(k)
            if not m or m.group(4) != "weight":
                continue
            lid = int(m.group(1))
            if lid not in target_exp_layers or lid in done_exps:
                continue
            exp_by_layer[lid].append((int(m.group(2)), m.group(3), k))

        s0_c = ctypes.c_double()
        s1_c = ctypes.c_double()
        sc6 = (ctypes.c_float * 6)()
        sq6 = (ctypes.c_double * 6)()
        for lid in sorted(exp_by_layer.keys()):
            es = get_exp_buf(lid)
            if exp_dtype == "Q4_16_UNIQ":
                allow_sinq = 1 if lid < 64 else 0
                for eid, proj, k in exp_by_layer[lid]:
                    fp8 = np.array(st.raw_view(k), dtype=np.uint8, copy=True)
                    sc = np.ascontiguousarray(st.as_f32(k + "_scale_inv")).copy()
                    pkey = (lid, eid)
                    pending_uniq[pkey][proj] = (fp8, sc)
                    if len(pending_uniq[pkey]) == 3:
                        (g_f, g_s) = pending_uniq[pkey]["gate_proj"]
                        (u_f, u_s) = pending_uniq[pkey]["up_proj"]
                        (d_f, d_s) = pending_uniq[pkey]["down_proj"]
                        del pending_uniq[pkey]
                        lib.quant_expert_fp8_tp2_uniq4_tile16(
                            g_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), g_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            u_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), u_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            d_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), d_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            MOE_INTER, H, allow_sinq,
                            es["r0_gate"][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            es["r0_up"][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            es["r0_down"][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            es["r1_gate"][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            es["r1_up"][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            es["r1_down"][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            sc6, sq6,
                        )
                        es["r0_gs"][eid], es["r0_us"][eid], es["r0_ds"][eid] = sc6[0], sc6[1], sc6[2]
                        es["r1_gs"][eid], es["r1_us"][eid], es["r1_ds"][eid] = sc6[3], sc6[4], sc6[5]
                        es["sqnr_gu"].append(0.5 * (sq6[0] + sq6[3]))
                        es["sqnr_gu"].append(0.5 * (sq6[1] + sq6[4]))
                        es["sqnr_dn"].append(0.5 * (sq6[2] + sq6[5]))
                        es["n_done"] += 3
            else:
                for eid, proj, k in exp_by_layer[lid]:
                    meta = st.info(k)
                    rows, cols = meta["shape"]
                    fp8 = np.ascontiguousarray(st.raw_view(k))
                    sc = np.ascontiguousarray(st.as_f32(k + "_scale_inv"))
                    split_dim = 1 if proj == "down_proj" else 0
                    key_r0 = {"gate_proj": "r0_gate", "up_proj": "r0_up", "down_proj": "r0_down"}[proj]
                    key_r1 = {"gate_proj": "r1_gate", "up_proj": "r1_up", "down_proj": "r1_down"}[proj]

                    lib.quant_fp8_b128_tp2_mxfp4_tile16(
                        fp8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        es[key_r0][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        es[key_r1][eid].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        rows, cols, split_dim,
                        ctypes.byref(s0_c), ctypes.byref(s1_c),
                    )
                    del fp8, sc
                    es["n_done"] += 1
                    if proj == "down_proj":
                        es["sqnr_dn"].append(0.5 * (s0_c.value + s1_c.value))
                    else:
                        es["sqnr_gu"].append(0.5 * (s0_c.value + s1_c.value))

            es["seen_shards"].add(sh_name)
            if es["seen_shards"] >= exp_layer_shards[lid]:
                assert es["n_done"] == NUM_EXPERTS * 3, f"Layer {lid}: expected {NUM_EXPERTS*3}, got {es['n_done']}"
                gu_db = float(np.mean(es["sqnr_gu"]))
                dn_db = float(np.mean(es["sqnr_dn"]))
                gu_min = float(np.min(es["sqnr_gu"]))
                dn_min = float(np.min(es["sqnr_dn"]))
                layer_sqnr_summary[lid] = {"gu_db": round(gu_db, 2), "dn_db": round(dn_db, 2),
                                           "gu_min": round(gu_min, 2), "dn_min": round(dn_min, 2)}
                meta_base = {
                    "kind": "ling33_exps",
                    "layer_id": lid,
                    "tp_world": 2,
                    "num_experts": NUM_EXPERTS,
                    "dtype": exp_dtype,
                    "gu_sqnr_db": round(gu_db, 2),
                    "dn_sqnr_db": round(dn_db, 2),
                }
                e0 = [
                    (f"l{lid}.mlp.exps_gate", exp_dtype, "TILE16_SWIZ", [NUM_EXPERTS, MOE_INTER_LOC, H], es["r0_gate"]),
                    (f"l{lid}.mlp.exps_up",   exp_dtype, "TILE16_SWIZ", [NUM_EXPERTS, MOE_INTER_LOC, H], es["r0_up"]),
                    (f"l{lid}.mlp.exps_down", exp_dtype, "TILE16_SWIZ", [NUM_EXPERTS, H, MOE_INTER_LOC], es["r0_down"]),
                ]
                e1 = [
                    (f"l{lid}.mlp.exps_gate", exp_dtype, "TILE16_SWIZ", [NUM_EXPERTS, MOE_INTER_LOC, H], es["r1_gate"]),
                    (f"l{lid}.mlp.exps_up",   exp_dtype, "TILE16_SWIZ", [NUM_EXPERTS, MOE_INTER_LOC, H], es["r1_up"]),
                    (f"l{lid}.mlp.exps_down", exp_dtype, "TILE16_SWIZ", [NUM_EXPERTS, H, MOE_INTER_LOC], es["r1_down"]),
                ]
                if exp_dtype == "Q4_16_UNIQ":
                    e0.extend([
                        (f"l{lid}.mlp.exps_gate.scale", "F32", "ROW_MAJOR", [NUM_EXPERTS], es["r0_gs"]),
                        (f"l{lid}.mlp.exps_up.scale",   "F32", "ROW_MAJOR", [NUM_EXPERTS], es["r0_us"]),
                        (f"l{lid}.mlp.exps_down.scale", "F32", "ROW_MAJOR", [NUM_EXPERTS], es["r0_ds"]),
                    ])
                    e1.extend([
                        (f"l{lid}.mlp.exps_gate.scale", "F32", "ROW_MAJOR", [NUM_EXPERTS], es["r1_gs"]),
                        (f"l{lid}.mlp.exps_up.scale",   "F32", "ROW_MAJOR", [NUM_EXPERTS], es["r1_us"]),
                        (f"l{lid}.mlp.exps_down.scale", "F32", "ROW_MAJOR", [NUM_EXPERTS], es["r1_ds"]),
                    ])
                tw0 = time.time()
                with cf.ThreadPoolExecutor(max_workers=2) as ex:
                    f_loc = ex.submit(write_rfx_local, os.path.join(args.out_r0, f"exps_{lid:02d}.rfx"), e0, dict(meta_base, tp_rank=0))
                    f_rem = ex.submit(stream_rfx_ssh, args.r1_host, os.path.join(args.out_r1, f"exps_{lid:02d}.rfx"), e1, dict(meta_base, tp_rank=1))
                    b0 = f_loc.result()
                    b1 = f_rem.result()
                del exp_state[lid]
                done_exps.add(lid)
                gc.collect()
                elapsed = (time.time() - t_start) / 60.0
                print(
                    f"  [L{lid:02d}] FLUSHED R0={b0/1e9:.2f}GB R1={b1/1e9:.2f}GB in {time.time()-tw0:.1f}s "
                    f"| {exp_dtype} SQNR gu={gu_db:.2f}dB (min {gu_min:.2f}) dn={dn_db:.2f}dB (min {dn_min:.2f}) "
                    f"| done={len(done_exps)}/68 ({elapsed:.1f}m)",
                    flush=True,
                )

        st.close()
        os.remove(sh_local)  # Immediately reclaim 10.7 GB disk!
        print(f"  shard total quant+flush took {time.time()-tq0:.1f}s", flush=True)

    # 3. Quantize DSpark on Rank 0 AFTER all HF shards are deleted (maximizes free disk headroom!)
    if args.smoke_layer < 0:
        quantize_dspark(lib, args.dspark_dir, args.out_r0, quant_mode=args.quant, force=args.in_place_replace)

        # Write manifest on both ranks
        manifest_base = {
            "format": "rocmfpx_ling33_v1",
            "model_type": "bailing_hybrid",
            "source_repo": REPO,
            "tp_world": 2,
            "num_layers": NUM_LAYERS,
            "first_moe_layer": FIRST_MOE,
            "num_experts": NUM_EXPERTS,
            "hidden_size": H,
            "moe_inter_local": MOE_INTER_LOC,
            "dense_inter_local": DENSE_INTER_LOC,
            "csa_layers": sorted(CSA_LAYERS),
            "quant_experts": f"{exp_dtype}_TILE16_SWIZ",
            "quant_trunk": "Q8_0_TILE16_SWIZ",
            "layer_sqnr": layer_sqnr_summary,
        }
        m0 = dict(manifest_base, tp_rank=0, has_dspark=True)
        m1 = dict(manifest_base, tp_rank=1, has_dspark=False)
        m0_path = os.path.join(args.out_r0, "ling33_manifest.json")
        Path(m0_path).write_text(json.dumps(m0, indent=2))
        m1_tmp = os.path.join(args.scratch_dir, "ling33_manifest_r1.json")
        Path(m1_tmp).write_text(json.dumps(m1, indent=2))
        subprocess.run(["scp", "-q", m1_tmp, f"{args.r1_host}:{args.out_r1}/ling33_manifest.json"], check=True)
        shutil.rmtree(args.scratch_dir, ignore_errors=True)
        print(f"\n[COMPLETE] Ling-3.3-flash-{exp_dtype}-Tuned + DSpark ready in {(time.time()-t_start)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
