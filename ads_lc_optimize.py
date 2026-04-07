"""
ads_lc_optimize.py
==================
Headless ADS optimization loop for a 2nd-order series-LC bandpass filter.

Topology (build this in ADS):
    Port1(50Ω) ─── L:L1(L_val nH) ─── C:C1(C_val pF) ─── Port2(50Ω)
                                                                │
                                                               GND
  At resonance f0 = 1/(2π√LC) the series impedance → 0 and S21 → 0 dB.

Optimization:
  L_val is fixed. Python sweeps C_val to minimise |f_center - TARGET_F_HZ|.
  Optional soft penalties for excess insertion loss or insufficient loaded Q.

Extracted metrics per simulation:
  f_center     peak S21 frequency  [Hz]
  S21_peak     insertion loss at f_center  [dB]
  BW_3dB       -3 dB bandwidth  [Hz]
  Q_loaded     f_center / BW_3dB
  S11_at_fc    input reflection at f_center  [dB]

Usage:
  python ads_lc_optimize.py                      # full optimization
  python ads_lc_optimize.py --single 5.07        # one-shot at C=5.07 pF
  python ads_lc_optimize.py --dry-run            # patch theory values, no sim
  python ads_lc_optimize.py --debug              # verbose logging

Requirements:
  pip install scipy numpy
"""

import argparse
import ctypes
import dataclasses
import logging
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar

# ===========================================================================
# Configuration
# ===========================================================================

ADS_ROOT_DIR    = Path(r"C:\Users\tyler\RFIC_wrk")
ADS_INSTALL_DIR = Path(r"C:\Program Files\Keysight\ADS2026_Update1")
NETLIST_FILE    = ADS_ROOT_DIR / "netlist.log"

# Must match SPOutput Argument[1] in your ADS netlist (see checklist)
S2P_FILE        = ADS_ROOT_DIR / "lc_filter.s2p"

ADS_SIM_EXE     = ADS_INSTALL_DIR / "bin" / "adssim_win.exe"

# Design parameters
TARGET_F_HZ     = 100e6        # desired center frequency [Hz]
L_VAL_NH        = 500.0        # fixed inductor [nH] — must match ADS schematic
C_BOUNDS_PF     = (0.1, 500.0) # C_val optimizer search range [pF]

# Soft penalties — set to None to disable either
MAX_IL_DB       = None         # e.g. -2.0 — penalise S21_peak below this [dB]
MIN_QL          = None         # e.g. 1.0  — penalise Q_loaded below this

SIM_TIMEOUT_S   = 120
PENALTY_HZ      = 1e18

# ===========================================================================
# Logging
# ===========================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ===========================================================================
# Exceptions
# ===========================================================================

class ADSFatalCrash(RuntimeError):
    pass

class NoResonance(ValueError):
    pass

# ===========================================================================
# Result dataclass
# ===========================================================================

@dataclasses.dataclass
class BandpassMetrics:
    f_center_hz:     float   # Hz  — frequency of peak S21
    s21_peak_db:     float   # dB  — insertion loss at f_center
    f_lower_3db_hz:  float   # Hz  — lower -3 dB edge
    f_upper_3db_hz:  float   # Hz  — upper -3 dB edge
    bw_3db_hz:       float   # Hz  — 3 dB bandwidth
    q_loaded:        float   # —   — f_center / BW_3dB
    s11_at_fc_db:    float   # dB  — input reflection at f_center

    def print_summary(self) -> None:
        log.info("  f_center  = %.4f MHz",  self.f_center_hz    / 1e6)
        log.info("  S21_peak  = %+.2f dB",  self.s21_peak_db)
        log.info("  f_lower   = %.4f MHz",  self.f_lower_3db_hz / 1e6)
        log.info("  f_upper   = %.4f MHz",  self.f_upper_3db_hz / 1e6)
        log.info("  BW_3dB    = %.4f MHz",  self.bw_3db_hz      / 1e6)
        log.info("  Q_loaded  = %.3f",      self.q_loaded)
        log.info("  S11@f_c   = %+.2f dB",  self.s11_at_fc_db)

# ===========================================================================
# Windows crash-dialog suppression
# ===========================================================================

def suppress_windows_crash_dialogs() -> None:
    if os.name != "nt":
        return
    SEM_FAILCRITICALERRORS = 0x0001
    SEM_NOGPFAULTERRORBOX  = 0x0002
    SEM_NOOPENFILEERRORBOX = 0x8000
    ctypes.windll.kernel32.SetErrorMode(
        SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
    )

# ===========================================================================
# Theory helpers
# ===========================================================================

def theory_c_pf(l_nh: float, f_hz: float) -> float:
    """Ideal series-LC resonance: C = 1/(4π² f² L).  Returns pF."""
    return 1e12 / (4.0 * math.pi**2 * f_hz**2 * l_nh * 1e-9)

def theory_ql(l_nh: float, f_hz: float,
              rs: float = 50.0, rl: float = 50.0) -> float:
    """Loaded Q of series LC between Rs and RL: Q = ω₀L / (Rs + RL)."""
    return 2.0 * math.pi * f_hz * l_nh * 1e-9 / (rs + rl)

# ===========================================================================
# Netlist patching  (generic — works for any variable name)
# ===========================================================================

def _var_pattern(name: str) -> re.Pattern:
    r"""Matches '<name> = <any non-whitespace>' on its own line."""
    return re.compile(rf"^{re.escape(name)}\s*=\s*\S+", re.MULTILINE)


def patch_variable(name: str, value: float) -> None:
    """
    Replace <name>=<anything> in netlist.log with <name>=<value>.
    Plain decimal format (.10f) avoids scientific notation which can
    confuse hpeesofsim's variable parser.
    """
    if not NETLIST_FILE.exists():
        raise FileNotFoundError(f"Netlist not found: {NETLIST_FILE}")

    text = NETLIST_FILE.read_text(encoding="utf-8")
    pat  = _var_pattern(name)

    if not pat.search(text):
        raise ValueError(
            f"Variable '{name}' not found in {NETLIST_FILE}.\n"
            f"Add a line like:  {name}=1.0  anywhere before the component "
            f"definitions."
        )

    replacement = f"{name}={value:.10f}"
    patched = pat.sub(replacement, text, count=1)
    NETLIST_FILE.write_text(patched, encoding="utf-8")
    log.debug("Patched netlist: %s = %.10f", name, value)

# ===========================================================================
# ADS simulation
# ===========================================================================

def delete_stale_s2p() -> None:
    if S2P_FILE.exists():
        S2P_FILE.unlink()
        log.debug("Deleted stale %s", S2P_FILE.name)


def wait_for_s2p(timeout_s: float = 10.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if S2P_FILE.exists() and S2P_FILE.stat().st_size > 0:
            return
        time.sleep(0.1)
    raise FileNotFoundError(
        f"S2P not produced within {timeout_s:.0f}s: {S2P_FILE}\n"
        "Check that SPOutput Argument[1] in the netlist matches S2P_FILE stem\n"
        "and that the simulation ran to completion (check ADS stdout above)."
    )


def build_ads_env() -> dict:
    """Set HPEESOF_DIR and prepend the three DLL directories adssim_win needs."""
    env = os.environ.copy()
    env["HPEESOF_DIR"] = str(ADS_INSTALL_DIR)
    dll_dirs = [
        ADS_INSTALL_DIR / "bin",
        ADS_INSTALL_DIR / "lib" / "win32_64",
        ADS_INSTALL_DIR / "tools" / "python",
    ]
    prepend  = [str(p) for p in dll_dirs if p.exists()]
    existing = env.get("PATH", "").split(os.pathsep)
    seen, deduped = set(), []
    for p in prepend + existing:
        if p and p not in seen:
            deduped.append(p)
            seen.add(p)
    env["PATH"] = os.pathsep.join(deduped)
    return env


def is_fatal_crash(rc: int) -> bool:
    # 0xC0000005 = access violation, 0xC0000135 = DLL not found
    return rc in (0xC0000005, 0xC0000135, 3221225477, 3221225781)


def run_ads_simulation() -> None:
    if not ADS_SIM_EXE.exists():
        raise FileNotFoundError(f"Simulator not found: {ADS_SIM_EXE}")
    if not NETLIST_FILE.exists():
        raise FileNotFoundError(f"Netlist not found: {NETLIST_FILE}")

    delete_stale_s2p()
    suppress_windows_crash_dialogs()

    env = build_ads_env()
    cmd = [str(ADS_SIM_EXE), NETLIST_FILE.name]

    log.debug("CMD         : %s", " ".join(cmd))
    log.debug("CWD         : %s", ADS_ROOT_DIR)
    log.debug("HPEESOF_DIR : %s", env["HPEESOF_DIR"])

    result = subprocess.run(
        cmd,
        cwd=str(ADS_ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=SIM_TIMEOUT_S,
    )

    if result.returncode != 0:
        rc = result.returncode
        log.warning("adssim_win exit: %d (0x%08X)", rc, rc & 0xFFFFFFFF)
        if result.stdout.strip():
            log.warning("stdout:\n%s", result.stdout.strip())
        if result.stderr.strip():
            log.warning("stderr:\n%s", result.stderr.strip())
        if is_fatal_crash(rc):
            raise ADSFatalCrash(
                f"adssim_win crashed: exit {rc} (0x{rc & 0xFFFFFFFF:08X})"
            )

    wait_for_s2p(timeout_s=10.0)

# ===========================================================================
# Touchstone MA parser — returns S21 and S11
# ===========================================================================

def _freq_scale(unit: str) -> float:
    scales = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
    key = unit.strip().upper()
    if key not in scales:
        raise ValueError(f"Unknown Touchstone frequency unit: '{unit}'")
    return scales[key]


def parse_s2p_ma(path: Path):
    """
    Parse a 2-port MA Touchstone (.s2p) file.

    Column order (9 per row):
      freq  S11mag S11ang  S21mag S21ang  S12mag S12ang  S22mag S22ang

    Returns
    -------
    freqs_hz : ndarray, shape (N,)  — frequency in Hz
    s21_db   : ndarray, shape (N,)  — |S21| in dB
    s11_db   : ndarray, shape (N,)  — |S11| in dB
    """
    if not path.exists():
        raise FileNotFoundError(f"S2P not found: {path}")

    scale = None
    rows  = []

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("#"):
                parts = line[1:].split()
                if len(parts) < 4:
                    raise ValueError(f"Malformed Touchstone header: {line}")
                scale = _freq_scale(parts[0])
                fmt   = parts[2].upper()
                if fmt != "MA":
                    raise ValueError(
                        f"Expected MA Touchstone format, got '{fmt}'.\n"
                        "Set SPOutput Argument[3] = \"MA\" in the netlist."
                    )
                continue
            vals = line.split()
            if len(vals) >= 9:
                rows.append([float(v) for v in vals[:9]])

    if scale is None:
        raise ValueError("No Touchstone '#' option line found in S2P file.")
    if not rows:
        raise ValueError("No numeric data rows found in S2P file.")

    arr      = np.array(rows, dtype=float)
    freqs_hz = arr[:, 0] * scale
    s11_db   = 20.0 * np.log10(np.maximum(arr[:, 1], 1e-300))
    s21_db   = 20.0 * np.log10(np.maximum(arr[:, 3], 1e-300))

    return freqs_hz, s21_db, s11_db

# ===========================================================================
# Bandpass metrics extraction
# ===========================================================================

def _interp_crossing(freqs: np.ndarray, values: np.ndarray,
                     threshold: float, idx: int) -> float:
    """Linear interpolation of a threshold crossing between idx and idx+1."""
    f0, f1 = freqs[idx], freqs[idx + 1]
    v0, v1 = values[idx], values[idx + 1]
    if v1 == v0:
        return float(f0)
    return float(f0 + (threshold - v0) * (f1 - f0) / (v1 - v0))


def analyze_bandpass(freqs_hz: np.ndarray,
                     s21_db:   np.ndarray,
                     s11_db:   np.ndarray) -> BandpassMetrics:
    """
    Extract bandpass metrics from a simulated S21 response.

    Raises
    ------
    NoResonance
        If there is no clear peak with two bracketing -3 dB crossings.
        Descriptive messages guide the user on how to adjust the sweep
        or component values to fix the problem.
    """
    N          = len(freqs_hz)
    EDGE_GUARD = 5   # peak must be at least this many points from sweep edges

    # ------------------------------------------------------------------ peak
    peak_idx = int(np.argmax(s21_db))
    f_center  = freqs_hz[peak_idx]
    s21_peak  = s21_db[peak_idx]
    s11_at_fc = s11_db[peak_idx]

    if peak_idx < EDGE_GUARD:
        raise NoResonance(
            f"Peak S21 at low-frequency edge (idx={peak_idx}, "
            f"f={f_center/1e6:.2f} MHz). "
            "Lower the sweep start frequency or reduce C_val."
        )
    if peak_idx > N - 1 - EDGE_GUARD:
        raise NoResonance(
            f"Peak S21 at high-frequency edge (idx={peak_idx}, "
            f"f={f_center/1e6:.2f} MHz). "
            "Raise the sweep stop frequency or increase C_val."
        )
    if s21_peak < -30.0:
        raise NoResonance(
            f"Peak S21 = {s21_peak:.1f} dB — response is essentially flat "
            "with no resonance. Check component values and netlist topology."
        )

    threshold = s21_peak - 3.0

    # ------------------------------------------------ lower -3 dB crossing
    # Below the peak the curve is ascending, so we look for a positive
    # sign change (crossing from below threshold to above threshold).
    low_s21   = s21_db[:peak_idx]
    low_freqs = freqs_hz[:peak_idx]
    lower_xings = np.where(np.diff(np.sign(low_s21 - threshold)) > 0)[0]

    if len(lower_xings) == 0:
        raise NoResonance(
            f"No lower -3 dB crossing below peak at {f_center/1e6:.2f} MHz. "
            "Lower the sweep start frequency, or increase L_val to raise Q "
            "and narrow the bandwidth so both 3 dB points fit in the sweep."
        )
    # Take the rightmost (closest to peak) for robustness
    idx_l   = int(lower_xings[-1])
    f_lower = _interp_crossing(low_freqs, low_s21, threshold, idx_l)

    # ------------------------------------------------ upper -3 dB crossing
    # Above the peak the curve is descending — negative sign change.
    hi_s21   = s21_db[peak_idx:]
    hi_freqs = freqs_hz[peak_idx:]
    upper_xings = np.where(np.diff(np.sign(hi_s21 - threshold)) < 0)[0]

    if len(upper_xings) == 0:
        raise NoResonance(
            f"No upper -3 dB crossing above peak at {f_center/1e6:.2f} MHz. "
            "Raise the sweep stop frequency."
        )
    idx_u   = int(upper_xings[0])
    f_upper = _interp_crossing(hi_freqs, hi_s21, threshold, idx_u)

    # -------------------------------------------------- derived quantities
    bw       = f_upper - f_lower
    q_loaded = f_center / bw if bw > 0.0 else float("inf")

    return BandpassMetrics(
        f_center_hz    = f_center,
        s21_peak_db    = s21_peak,
        f_lower_3db_hz = f_lower,
        f_upper_3db_hz = f_upper,
        bw_3db_hz      = bw,
        q_loaded       = q_loaded,
        s11_at_fc_db   = s11_at_fc,
    )

# ===========================================================================
# Objective function
# ===========================================================================

_iteration = 0


def objective(c_val_pf: float) -> float:
    """
    Patch C_val, run one ADS simulation, extract bandpass metrics.

    Returns
    -------
    float
        |f_center - TARGET_F_HZ|  in Hz, plus any enabled soft penalties.
        Returns PENALTY_HZ on non-fatal errors so the optimizer continues.
    Raises
        ADSFatalCrash on unrecoverable simulator crashes.
    """
    global _iteration
    _iteration += 1
    c_val_pf = float(c_val_pf)
    log.info("Iter %02d | C = %.6f pF", _iteration, c_val_pf)

    try:
        patch_variable("C_val", c_val_pf)
        run_ads_simulation()
        freqs_hz, s21_db, s11_db = parse_s2p_ma(S2P_FILE)
        m = analyze_bandpass(freqs_hz, s21_db, s11_db)
    except ADSFatalCrash:
        raise
    except NoResonance as exc:
        log.warning("  NO RESONANCE | %s", exc)
        return PENALTY_HZ
    except Exception as exc:
        log.error("  FAILED | %s", exc)
        return PENALTY_HZ

    error_hz = abs(m.f_center_hz - TARGET_F_HZ)
    penalty  = 0.0

    # Soft penalty: peak insertion loss worse than threshold
    if MAX_IL_DB is not None and m.s21_peak_db < MAX_IL_DB:
        excess = MAX_IL_DB - m.s21_peak_db        # positive → too lossy
        penalty += excess * 1e6                   # 1 MHz equivalent per dB
        log.debug("  IL penalty  : %.2f dB excess → +%.2e Hz", excess, excess * 1e6)

    # Soft penalty: loaded Q lower than minimum
    if MIN_QL is not None and m.q_loaded < MIN_QL:
        deficit = MIN_QL - m.q_loaded
        penalty += deficit * 5e6
        log.debug("  Q  penalty  : %.3f deficit  → +%.2e Hz", deficit, deficit * 5e6)

    log.info(
        "         | f_c=%8.4f MHz  S21=%+5.2f dB  BW=%7.4f MHz  "
        "Q=%5.2f  err=%8.4f MHz",
        m.f_center_hz / 1e6, m.s21_peak_db,
        m.bw_3db_hz   / 1e6, m.q_loaded,
        error_hz      / 1e6,
    )
    return error_hz + penalty

# ===========================================================================
# Optimization driver
# ===========================================================================

def run_optimization(tol_hz: float) -> tuple:
    """
    Fix L_val, then sweep C_val with bounded Brent to minimise
    |f_center - TARGET_F_HZ|.

    Returns (c_opt_pf, BandpassMetrics_at_optimum) or (nan, None) on failure.
    """
    t_c  = theory_c_pf(L_VAL_NH, TARGET_F_HZ)
    t_ql = theory_ql(L_VAL_NH, TARGET_F_HZ)

    log.info("=" * 65)
    log.info("Topology    : Series LC, 50 Ohm source/load")
    log.info("Target f0   : %.3f MHz",  TARGET_F_HZ / 1e6)
    log.info("L_val       : %.3f nH  (fixed)",  L_VAL_NH)
    log.info("Theory C    : %.4f pF",  t_c)
    log.info("Theory Q_L  : %.3f  ->  BW ~ %.2f MHz",
             t_ql, TARGET_F_HZ / t_ql / 1e6)
    log.info("C bounds    : [%.3f pF, %.3f pF]",  *C_BOUNDS_PF)
    log.info("Tolerance   : %.1f Hz",  tol_hz)
    log.info("Netlist     : %s",  NETLIST_FILE)
    log.info("S2P output  : %s",  S2P_FILE)
    log.info("=" * 65)

    # Pin L_val in the netlist once before the loop starts
    patch_variable("L_val", L_VAL_NH)

    try:
        result = minimize_scalar(
            objective,
            bounds=C_BOUNDS_PF,
            method="bounded",
            options={"xatol": 1e-4, "maxiter": 50},
        )
    except ADSFatalCrash as exc:
        log.error("Fatal ADS crash — aborting: %s", exc)
        return float("nan"), None

    c_opt = float(result.x)
    err   = float(result.fun)

    log.info("=" * 65)
    if err >= PENALTY_HZ / 10:
        log.error("Optimization failed — all evaluations returned penalties.")
        log.error("Check ADS stdout/stderr above for clues.")
        return c_opt, None

    if result.success or err < tol_hz:
        log.info("CONVERGED | C_val = %.6f pF | error = %.4f MHz",
                 c_opt, err / 1e6)
    else:
        log.warning("Incomplete | C_val = %.6f pF | error = %.4f MHz",
                    c_opt, err / 1e6)
    log.info("=" * 65)

    # Final clean evaluation to get the full metric set at the optimum
    try:
        patch_variable("C_val", c_opt)
        run_ads_simulation()
        freqs_hz, s21_db, s11_db = parse_s2p_ma(S2P_FILE)
        final = analyze_bandpass(freqs_hz, s21_db, s11_db)
    except Exception as exc:
        log.error("Final evaluation failed: %s", exc)
        return c_opt, None

    log.info("Final metrics at optimal C_val = %.6f pF:", c_opt)
    final.print_summary()
    return c_opt, final

# ===========================================================================
# CLI
# ===========================================================================

def main() -> None:
    global TARGET_F_HZ, L_VAL_NH

    p = argparse.ArgumentParser(
        description="ADS series-LC bandpass optimizer — Phase 0.5 benchmark"
    )
    p.add_argument("--target-mhz", type=float, default=TARGET_F_HZ / 1e6,
                   help="Target center frequency [MHz] (default: 100)")
    p.add_argument("--l-nh",       type=float, default=L_VAL_NH,
                   help="Fixed inductor value [nH] (default: 500)")
    p.add_argument("--tol-hz",     type=float, default=1e4,
                   help="Convergence tolerance [Hz] (default: 10000)")
    p.add_argument("--single",     type=float, default=None, metavar="C_PF",
                   help="One-shot: simulate at this C_val [pF] and print metrics")
    p.add_argument("--dry-run",    action="store_true",
                   help="Patch netlist with ideal theory values, no simulation")
    p.add_argument("--debug",      action="store_true",
                   help="Enable DEBUG-level logging")
    args = p.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    TARGET_F_HZ = args.target_mhz * 1e6
    L_VAL_NH    = args.l_nh

    t_c  = theory_c_pf(L_VAL_NH, TARGET_F_HZ)
    t_ql = theory_ql(L_VAL_NH, TARGET_F_HZ)
    log.info("Theoretical ideal-LC (lossless):")
    log.info("  L_val  = %.3f nH,  C_val = %.4f pF", L_VAL_NH, t_c)
    log.info("  f0     = %.3f MHz",  TARGET_F_HZ / 1e6)
    log.info("  Q_L    = %.3f  ->  BW ~ %.2f MHz",
             t_ql, TARGET_F_HZ / t_ql / 1e6)

    if args.dry_run:
        patch_variable("L_val", L_VAL_NH)
        patch_variable("C_val", t_c)
        log.info("Dry run: netlist patched — L_val=%.10f nH, C_val=%.10f pF",
                 L_VAL_NH, t_c)
        return

    if not ADS_SIM_EXE.exists():
        log.error("Simulator not found: %s", ADS_SIM_EXE)
        sys.exit(1)
    if not NETLIST_FILE.exists():
        log.error("Netlist not found: %s", NETLIST_FILE)
        sys.exit(1)

    if args.single is not None:
        log.info("Single-point test: C_val = %.6f pF", args.single)
        try:
            patch_variable("L_val", L_VAL_NH)
            patch_variable("C_val", args.single)
            run_ads_simulation()
            freqs_hz, s21_db, s11_db = parse_s2p_ma(S2P_FILE)
            m = analyze_bandpass(freqs_hz, s21_db, s11_db)
            m.print_summary()
        except ADSFatalCrash as exc:
            log.error("Fatal ADS crash: %s", exc)
        except NoResonance as exc:
            log.error("No resonance detected: %s", exc)
        except Exception as exc:
            log.error("Evaluation failed: %s", exc)
        return

    c_opt, final = run_optimization(tol_hz=args.tol_hz)
    t_c = theory_c_pf(L_VAL_NH, TARGET_F_HZ)   # recalc in case args changed

    print()
    if math.isnan(c_opt) or final is None:
        print("Optimization failed — check log output above.")
    else:
        print(f"Optimal C_val       = {c_opt:.6f} pF")
        print(f"(Theoretical        = {t_c:.6f} pF)")
        print(f"Center frequency    = {final.f_center_hz / 1e6:.4f} MHz")
        print(f"S21 peak            = {final.s21_peak_db:+.2f} dB")
        print(f"3 dB bandwidth      = {final.bw_3db_hz / 1e6:.4f} MHz")
        print(f"Loaded Q            = {final.q_loaded:.3f}")
        print(f"S11 at f_center     = {final.s11_at_fc_db:+.2f} dB")


if __name__ == "__main__":
    main()
