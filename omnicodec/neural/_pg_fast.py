"""Compact C++17/OpenMP fast kernels for bit-exact IEEE-754 PGV5 (OVY5) & PG01 PhaseGuard rANS."""

from __future__ import annotations

import contextlib, ctypes, hashlib, os, platform, shutil, subprocess, tempfile, threading
from pathlib import Path
from typing import Any

_TF32_LOCK = threading.Lock()
_TF32_DEPTH = 0
_TF32_SAVED: tuple[bool, bool] | None = None


def same_device(a: Any, b: Any) -> bool:
    """Compare torch.device objects treating `cuda` and `cuda:0` as the same device when index is omitted."""
    return a.type == b.type and (b.index is None or a.index is None or a.index == b.index)


@contextlib.contextmanager
def strict_fp32_cuda(enabled: bool = True, *, benchmark: bool = False, fast_cudnn: bool = False):
    """Thread-safe refcounted IEEE-754 FP32 guard (disables TF32 + CUDA autocast across concurrent threads)."""
    import torch

    global _TF32_DEPTH, _TF32_SAVED
    if not (enabled and torch.cuda.is_available()):
        yield; return
    with _TF32_LOCK:
        if _TF32_DEPTH == 0:
            _TF32_SAVED = (bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32))
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        _TF32_DEPTH += 1
    pb = pd = None
    if benchmark or fast_cudnn:
        pb, pd = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
        use_bench = bool(benchmark) and not bool(os.environ.get("SPACE_ID"))
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = use_bench, False
    try:
        with torch.amp.autocast("cuda", enabled=False):
            yield
    finally:
        if (benchmark or fast_cudnn) and pb is not None and pd is not None:
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = pb, pd
        with _TF32_LOCK:
            _TF32_DEPTH = max(0, _TF32_DEPTH - 1)
            if _TF32_DEPTH == 0 and _TF32_SAVED is not None:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = _TF32_SAVED
                _TF32_SAVED = None

_CPP_SRC = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" {
static inline double clamp_d(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

int64_t pgv5_quantize_encode_f32(
    const float* sc, int64_t n, int32_t nb, int32_t gs_in, double margin,
    double smin, double smax, const double* lut,
    uint8_t* out_bins, uint8_t* out_ph, uint32_t* ov_idx, uint8_t* ov_bins, int64_t ov_cap
) {
    if (n <= 0) return 0;
    const double lmin = std::log(smin), inv = double(nb - 1) / (std::log(smax) - lmin), fth = std::max(0.0, 0.5 - margin);
    const int64_t gs = gs_in > 0 ? gs_in : 1, ng = (n + gs - 1) / gs;
    const int32_t mb = nb - 1;
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> gov(static_cast<size_t>(ng));
    #pragma omp parallel for schedule(static) if(ng >= 64)
    for (int64_t g = 0; g < ng; ++g) {
        const int64_t i0 = g * gs, len = std::min<int64_t>(n, i0 + gs) - i0;
        double u_buf[1024]; std::vector<double> u_vec;
        double* u = len <= 1024 ? u_buf : (u_vec.resize(size_t(len)), u_vec.data());
        bool hi = false;
        for (int64_t j = 0; j < len; ++j) { u[j] = (std::log(clamp_d(double(sc[i0 + j]), smin, smax)) - lmin) * inv; if (u[j] > fth) hi = true; }
        uint8_t ck = 0; bool ok = !hi;
        for (int k = 0; !ok && k < 256; ++k) {
            double phi = lut[k]; bool bad = false;
            for (int64_t j = 0; j < len; ++j) { double v = u[j] + phi; if (std::fabs((v - std::floor(v)) - 0.5) < margin) { bad = true; break; } }
            if (!bad) { ck = uint8_t(k); ok = true; }
        }
        out_ph[g] = ck; double phi = lut[ck]; auto& ovs = gov[g];
        for (int64_t j = 0; j < len; ++j) {
            double v = u[j] + phi; uint8_t b = uint8_t(std::clamp(int32_t(std::floor(v + 0.5)), 0, mb));
            out_bins[i0 + j] = b;
            if (!ok && std::fabs((v - std::floor(v)) - 0.5) < margin) ovs.emplace_back(uint32_t(i0 + j), b);
        }
    }
    int64_t cnt = 0;
    for (const auto& ovs : gov) for (const auto& kv : ovs) { if (cnt >= ov_cap) return -1; ov_idx[cnt] = kv.first; ov_bins[cnt] = kv.second; ++cnt; }
    return cnt;
}

void pgv5_bucket_syms_i32(const uint8_t* bins, const int32_t* syms, int64_t n, int32_t nb, int32_t max_y, int32_t* out_s, int64_t* out_c) {
    std::fill_n(out_c, nb, int64_t(0));
    for (int64_t i = 0; i < n; ++i) out_c[bins[i]]++;
    int64_t cur[256], acc = 0;
    for (int32_t b = 0; b < nb; ++b) { cur[b] = acc; acc += out_c[b]; }
    for (int64_t i = 0; i < n; ++i) out_s[cur[bins[i]]++] = std::clamp(syms[i], -max_y, max_y) + max_y;
}

void pgv5_decode_quantize_and_order_f32(
    const float* sc, int64_t n, const uint8_t* ph, int32_t nb, int32_t gs_in, int64_t off,
    double smin, double smax, const double* lut,
    const uint32_t* ov_idx, const uint8_t* ov_bins, int64_t ov_n, int32_t* out_ord, int64_t* out_c
) {
    std::fill_n(out_c, nb, int64_t(0));
    if (n <= 0) return;
    const double lmin = std::log(smin), inv = double(nb - 1) / (std::log(smax) - lmin);
    const int64_t gs = gs_in > 0 ? gs_in : 1; const int32_t mb = nb - 1;
    std::vector<uint8_t> bins(static_cast<size_t>(n));
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        double u = (std::log(clamp_d(double(sc[i]), smin, smax)) - lmin) * inv;
        bins[size_t(i)] = uint8_t(std::clamp(int32_t(std::floor(u + lut[ph[(off + i) / gs]] + 0.5)), 0, mb));
    }
    if (ov_n > 0 && ov_idx && ov_bins) {
        uint32_t lo_k = uint32_t(off), hi_k = uint32_t(off + n);
        auto p0 = std::lower_bound(ov_idx, ov_idx + ov_n, lo_k), p1 = std::lower_bound(p0, ov_idx + ov_n, hi_k);
        for (auto p = p0; p < p1; ++p) bins[size_t(*p - lo_k)] = ov_bins[p - ov_idx];
    }
    for (int64_t i = 0; i < n; ++i) out_c[bins[size_t(i)]]++;
    int64_t cur[256], acc = 0;
    for (int32_t b = 0; b < nb; ++b) { cur[b] = acc; acc += out_c[b]; }
    for (int64_t i = 0; i < n; ++i) out_ord[cur[bins[size_t(i)]]++] = int32_t(i);
}

void pgv5_scatter_decoded_f32(const int32_t* s_out, const int32_t* ord, int64_t n, int32_t max_y, float* out) {
    for (int64_t i = 0; i < n; ++i) out[ord[i]] = float(s_out[i] - max_y);
}

static inline void pg01_row_pmf(const double* ur, int32_t V, int32_t sc, double phi, double* out) {
    int64_t qb[2048], q_sum = 0, n_tail = 0; std::vector<int64_t> qv;
    int64_t* q = V <= 2048 ? qb : (qv.resize(size_t(V)), qv.data());
    for (int32_t v = 0; v < V; ++v) { int64_t c = int64_t(std::floor(ur[v] + phi + 0.5)); if (c < 2) { q[v] = 0; ++n_tail; } else { q[v] = c; q_sum += c; } }
    double rem2 = double(std::max<int64_t>(1, 2 * (int64_t(sc) - q_sum))), m2 = double(2 * std::max<int64_t>(1, n_tail));
    for (int32_t v = 0; v < V; ++v) out[v] = q[v] >= 2 ? double(q[v]) * m2 : rem2;
}

int64_t pg01_encode_pmfs_f32(const float* lg, int64_t nr, int32_t V, int32_t sc, int32_t grp, double rel_m, double abs_m, uint8_t* out_ph, double* out_pmfs) {
    if (nr <= 0) return 0;
    const int64_t ng = (nr + grp - 1) / grp; int64_t fb = 0;
    #pragma omp parallel for schedule(static) reduction(+:fb) if(ng >= 16)
    for (int64_t g = 0; g < ng; ++g) {
        int64_t r0 = g * grp, rl = std::min<int64_t>(nr, r0 + grp) - r0;
        std::vector<double> u_all(static_cast<size_t>(rl * V)), au, am; au.reserve(64); am.reserve(64);
        for (int64_t r = 0; r < rl; ++r) {
            const float* row = lg + (r0 + r) * V; double* ur = u_all.data() + r * V; double mx = double(row[0]), s = 0.0;
            for (int32_t v = 1; v < V; ++v) mx = std::max(mx, double(row[v]));
            for (int32_t v = 0; v < V; ++v) { double e = std::exp(double(row[v]) - mx); ur[v] = e; s += e; }
            double mult = double(sc) / s;
            for (int32_t v = 0; v < V; ++v) {
                double uv = ur[v] * mult; ur[v] = uv;
                double m = std::max(abs_m, rel_m * uv);
                if (uv >= 0.5 - m) { au.push_back(uv); am.push_back(m); }
            }
        }
        uint8_t ck = 0; bool ok = au.empty();
        for (int k = 0; !ok && k < 256; ++k) {
            double phi = double(k) / 256.0; bool bad = false;
            for (size_t a = 0; a < au.size(); ++a) { double v = au[a] + phi, m = am[a]; if (v >= 1.5 - m && std::fabs((v - std::floor(v)) - 0.5) < m) { bad = true; break; } }
            if (!bad) { ck = uint8_t(k); ok = true; }
        }
        if (!ok) {
            ++fb; double bsc = -1.0; int bk = 0;
            for (int k = 0; k < 256; ++k) {
                double phi = double(k) / 256.0, msc = 1e30; bool any = false;
                for (size_t a = 0; a < au.size(); ++a) { double v = au[a] + phi, m = am[a]; if (v >= 1.5 - m) { any = true; msc = std::min(msc, std::fabs((v - std::floor(v)) - 0.5) / m); } }
                if (!any) { bk = k; break; } if (msc > bsc) { bsc = msc; bk = k; }
            }
            ck = uint8_t(bk);
        }
        out_ph[g] = ck;
        for (int64_t r = 0; r < rl; ++r) pg01_row_pmf(u_all.data() + r * V, V, sc, double(ck) / 256.0, out_pmfs + (r0 + r) * V);
    }
    return fb;
}

void pg01_decode_pmfs_f32(const float* lg, int64_t nr, int32_t V, int32_t sc, int32_t grp, const uint8_t* ph, double* out_pmfs) {
    #pragma omp parallel for schedule(static) if(nr >= 64)
    for (int64_t r = 0; r < nr; ++r) {
        const float* row = lg + r * V; double ub[2048]; std::vector<double> uv;
        double* ur = V <= 2048 ? ub : (uv.resize(size_t(V)), uv.data()); double mx = double(row[0]), s = 0.0;
        for (int32_t v = 1; v < V; ++v) mx = std::max(mx, double(row[v]));
        for (int32_t v = 0; v < V; ++v) { double e = std::exp(double(row[v]) - mx); ur[v] = e; s += e; }
        double mult = double(sc) / s; for (int32_t v = 0; v < V; ++v) ur[v] *= mult;
        pg01_row_pmf(ur, V, sc, double(ph[r / grp]) / 256.0, out_pmfs + r * V);
    }
}
}
'''

_LIB: Any = False


def get_pg_fast_lib() -> Any | None:
    """Compile once (cached by SHA-256) and load the native C++17 PhaseGuard accelerator."""
    global _LIB
    if _LIB is not False: return _LIB
    if os.environ.get("OMNI_DISABLE_PG_FAST", "0").strip().lower() in {"1", "true", "yes"}:
        _LIB = None; return None
    h, is_mac = hashlib.sha256(_CPP_SRC.encode("utf-8")).hexdigest()[:12], platform.system() == "Darwin"
    so = Path.home() / ".cache" / "omnicodec" / "native" / f"libomni_pg_fast_{h}{'.dylib' if is_mac else '.so'}"
    if not so.exists():
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not cxx: _LIB = None; return None
        try:
            so.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="omni_pg_") as td:
                cp = Path(td) / "pg_fast.cpp"; cp.write_text(_CPP_SRC, encoding="utf-8")
                tmp = so.parent / f".tmp_{os.getpid()}_{h}{so.suffix}"
                base = [cxx, "-O3", "-std=c++17", "-fPIC", "-dynamiclib" if is_mac else "-shared", str(cp), "-o", str(tmp)]
                ok = (not is_mac) and subprocess.run([*base[:4], "-fopenmp", *base[4:]], capture_output=True, timeout=45).returncode == 0 and tmp.exists()
                if not ok: ok = subprocess.run(base, capture_output=True, timeout=45).returncode == 0 and tmp.exists()
                if not ok: tmp.unlink(missing_ok=True); _LIB = None; return None
                os.replace(tmp, so)
        except Exception: _LIB = None; return None
    try:
        lib = ctypes.CDLL(str(so))
        f32p, f64p, u8p, u32p, i32p, i64p = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_double, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int64))
        lib.pgv5_quantize_encode_f32.argtypes = [f32p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, f64p, u8p, u8p, u32p, u8p, ctypes.c_int64]
        lib.pgv5_quantize_encode_f32.restype = ctypes.c_int64
        lib.pgv5_bucket_syms_i32.argtypes = [u8p, i32p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, i32p, i64p]
        lib.pgv5_decode_quantize_and_order_f32.argtypes = [f32p, ctypes.c_int64, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_double, ctypes.c_double, f64p, u32p, u8p, ctypes.c_int64, i32p, i64p]
        lib.pgv5_scatter_decoded_f32.argtypes = [i32p, i32p, ctypes.c_int64, ctypes.c_int32, f32p]
        lib.pg01_encode_pmfs_f32.argtypes = [f32p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, u8p, f64p]
        lib.pg01_encode_pmfs_f32.restype = ctypes.c_int64
        lib.pg01_decode_pmfs_f32.argtypes = [f32p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, u8p, f64p]
        _LIB = lib
    except Exception: _LIB = None
    return _LIB
