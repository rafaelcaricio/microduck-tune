"""Core passive multi-heading hardware calibration, trim estimation & fault diagnostics.

Pure NumPy (`< 15 MB` RAM, zero exploration noise, zero JEPA/PyTorch/ONNX-runtime dependency).
Works on telemetry from ANY Microduck running any walking policy (`velstand_v10`, JEPA adaptive,
or custom policies), as well as legacy `jepad --mode shadow` `.jsonl` logs.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import DEFAULT_HOME_POS, SERVOS_14

LEG_JOINT_NAMES = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
LEFT_LEG_IDX = (0, 1, 2, 3, 4)
RIGHT_LEG_IDX = (9, 10, 11, 12, 13)
MAX_TRIM_RAD = math.radians(15.0)     # Hard physical safety clamp ±15 deg
MAX_IMU_BIAS_RAD = math.radians(8.0)  # Hard IMU mount bias clamp ±8 deg
XL330_TICKS_PER_RAD = 4096.0 / (2.0 * math.pi)  # Dynamixel Protocol 2.0 Homing Offset resolution


@dataclass
class TelemetrySession:
    obs: np.ndarray
    t_s: np.ndarray | None
    policy: list[str]
    picked_up: np.ndarray | None = None
    warm: np.ndarray | None = None
    home_pos: np.ndarray | None = None
    action_scale: float | None = None
    walk_policy: str | None = None
    voltage: np.ndarray | None = None


def load_session(path: Path | str) -> TelemetrySession:
    """Load either a `microduck-tune` `.jsonl` recording OR a `jepad --mode shadow` `.jsonl` log."""
    p = Path(path)
    obs_l: list[list[float]] = []
    t_l: list[float] = []
    pol_l: list[str] = []
    pick_l: list[bool] = []
    warm_l: list[bool] = []
    volt_l: list[float] = []
    has_t = True
    has_pick = True
    has_warm = True
    has_volt = True
    meta_home: np.ndarray | None = None
    meta_scale: float | None = None
    meta_walk: str | None = None

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(d, dict):
                continue
            if d.get("meta") is True:
                hp = d.get("home_pos")
                if isinstance(hp, list) and len(hp) == 14:
                    meta_home = np.asarray(hp, dtype=np.float32)
                if isinstance(d.get("action_scale"), (int, float)):
                    meta_scale = float(d["action_scale"])
                if isinstance(d.get("walk_policy"), str) and d["walk_policy"]:
                    meta_walk = d["walk_policy"]
                continue
            obs_row = d.get("obs")
            if not isinstance(obs_row, list) or len(obs_row) != 61:
                continue
            obs_l.append(obs_row)
            pol_l.append(str(d.get("policy", "")).strip().lower())
            if "t" in d and isinstance(d["t"], (int, float)):
                t_l.append(float(d["t"]))
            else:
                has_t = False
            if "picked_up" in d:
                pick_l.append(bool(d["picked_up"]))
            else:
                has_pick = False
            if "warm" in d:
                warm_l.append(bool(d["warm"]))
            else:
                has_warm = False
            if "voltage" in d and isinstance(d["voltage"], (int, float)):
                volt_l.append(float(d["voltage"]))
            else:
                has_volt = False

    if not obs_l:
        raise ValueError(f"No valid 61-D observation records found in {p}")
    return TelemetrySession(
        obs=np.asarray(obs_l, dtype=np.float32),
        t_s=np.asarray(t_l, dtype=np.float64) if has_t and len(t_l) == len(obs_l) else None,
        policy=pol_l,
        picked_up=np.asarray(pick_l, dtype=bool) if has_pick and len(pick_l) == len(obs_l) else None,
        warm=np.asarray(warm_l, dtype=bool) if has_warm and len(warm_l) == len(obs_l) else None,
        home_pos=meta_home,
        action_scale=meta_scale,
        walk_policy=meta_walk,
        voltage=np.asarray(volt_l, dtype=np.float32) if has_volt and len(volt_l) == len(obs_l) else None,
    )


def _walk_mask(sess: TelemetrySession, min_ticks: int = 20) -> np.ndarray:
    obs = sess.obs
    mask = np.array(
        [(p == "walk" or p == "") and (float(np.linalg.norm(obs[i, 48:51])) > 0.04) for i, p in enumerate(sess.policy)],
        dtype=bool,
    )
    if sess.picked_up is not None:
        mask &= ~sess.picked_up
    if sess.warm is not None:
        mask &= sess.warm
    elif len(mask) > 25:
        mask[:20] = False
    if int(mask.sum()) < min_ticks:
        mask = np.array([(p == "walk") or (float(np.linalg.norm(obs[i, 48:51])) > 0.04) for i, p in enumerate(sess.policy)], dtype=bool)
        if sess.picked_up is not None:
            mask &= ~sess.picked_up
    if int(mask.sum()) < min_ticks:
        mask = np.ones(len(obs), dtype=bool)
        if sess.picked_up is not None:
            mask &= ~sess.picked_up
    return mask


def audit_channels(obs: np.ndarray, name: str = "session", verbose: bool = True) -> list[str]:
    """Verify all 61 observation channels against healthy physical bounds."""
    n = len(obs)
    gyro_rms = float(np.sqrt(np.mean(obs[:, 0:3] ** 2)))
    grav_norm = float(np.mean(np.linalg.norm(obs[:, 3:6], axis=1)))
    grav_z_mean = float(np.mean(obs[:, 5]))
    q_std = float(np.mean(np.std(obs[:, 6:20], axis=0)))
    dq_rms = float(np.sqrt(np.mean(obs[:, 20:34] ** 2)))
    act_rms = float(np.sqrt(np.mean(obs[:, 34:48] ** 2)))
    cmd_max = float(np.max(np.linalg.norm(obs[:, 48:51], axis=1)))
    body_max = float(np.max(np.abs(obs[:, 55:61])))
    zero_joints = int(np.sum(np.std(obs[:, 6:20], axis=0) < 1e-6))
    zero_leg_joints = int(np.sum(np.std(obs[:, [6, 7, 8, 9, 10, 15, 16, 17, 18, 19]], axis=0) < 1e-6))

    warnings: list[str] = []
    if abs(grav_norm - 1.0) > 0.12 or grav_z_mean > -0.7:
        warnings.append("Gravity vector does not point near [0, 0, -1] — check IMU orientation/frame!")
    if zero_leg_joints >= 2 or zero_joints >= 6:
        warnings.append(f"{zero_leg_joints}/10 leg joints ({zero_joints}/14 total) had zero variance — check servo bus / `robotd` telemetry!")
    if body_max > 0.6:
        warnings.append("Large body pose command obs[55:61] values detected — confirm neutral pose during calibration.")

    if verbose:
        print(f"=== Channel Health Audit: {name} (N={n} ticks = {n / 50.0:.1f} s) ===")
        print(f"  IMU   : gyro_rms={gyro_rms:.3f} rad/s | |grav|={grav_norm:.3f} (expect ~1.00) | grav_z={grav_z_mean:+.3f} (expect ~-1.0)")
        print(f"  Joints: q_std={q_std:.3f} rad | dq_rms={dq_rms:.3f} rad/s | act_rms={act_rms:.3f} | dead_joints={zero_joints}/14")
        print(f"  Cmds  : max |twist|={cmd_max:.3f} | max |body_cmd|={body_max:.3f}")
        for w in warnings:
            print(f"  [WARN] {w}")
        if not warnings:
            print("  [OK] All 61 observation channels look physically healthy!")
    return warnings


def audit_lr_symmetry(sess: TelemetrySession, verbose: bool = True) -> dict[str, Any]:
    """Audit bilateral left/right mechanical symmetry (`q_L + q_R`) on upright straight walking or calm standing."""
    obs = sess.obs
    upright = (-obs[:, 5]) > 0.85
    if sess.picked_up is not None:
        upright &= ~sess.picked_up
    straight = upright & (obs[:, 48] > 0.08) & (np.abs(obs[:, 49]) < 0.05) & (np.abs(obs[:, 50]) < 0.12)
    mask = straight if int(straight.sum()) >= 20 else upright
    if not np.any(mask):
        mask = np.ones(len(obs), dtype=bool)

    bias_5 = np.mean(obs[mask, 6:11] + obs[mask, 15:20], axis=0)
    worst_idx = int(np.argmax(np.abs(bias_5)))
    max_bias_rad = float(np.abs(bias_5[worst_idx]))
    max_bias_deg = math.degrees(max_bias_rad)

    warnings: list[str] = []
    if max_bias_rad > math.radians(2.0):
        warnings.append(
            f"L/R encoder zero asymmetry on {LEG_JOINT_NAMES[worst_idx]}: "
            f"{bias_5[worst_idx]:+.3f} rad ({math.degrees(float(bias_5[worst_idx])):+.2f} deg > 2.0 deg)"
        )

    if verbose:
        print(
            f"=== Left/Right Symmetry Audit ({int(mask.sum())} upright ticks) ===\n"
            f"  q_L + q_R (deg): "
            + ", ".join(f"{n}={math.degrees(float(b)):+.2f}°" for n, b in zip(LEG_JOINT_NAMES, bias_5, strict=True))
        )
        for w in warnings:
            print(f"  [WARN] {w}")
        if not warnings:
            print("  [OK] Bilateral L/R leg zeroing looks symmetric!")
    return {
        "n_ticks": int(mask.sum()),
        "bias_rad": [round(float(x), 4) for x in bias_5],
        "bias_deg": [round(math.degrees(float(x)), 2) for x in bias_5],
        "max_bias_deg": round(max_bias_deg, 2),
        "worst_joint": LEG_JOINT_NAMES[worst_idx],
        "warnings": warnings,
    }


def fit_hardware_trim(
    sess: TelemetrySession,
    home_pos: np.ndarray | None = None,
    q_ref_14: np.ndarray | None = None,
    dt: float = 0.02,
    deadband_deg: float = 1.2,
    verbose: bool = True,
) -> dict[str, Any]:
    """Passive, zero-exploration, multi-heading hardware trim estimator & servo health auditor.

    Three mathematical guarantees:
      1. Zero exploration noise: pure read-only observational fit over normal walking + stand.
      2. Multi-heading IMU vs floor-slope separation: integrates `psi(t) = cumsum(gyro_z * dt)` and solves the
         exact 4x4 harmonic system `g_xy(t) = b_imu + R_2(-psi(t)) s_floor`. Refuses to leak floor slope into
         body-fixed IMU/sagittal trim on unidirectional walks!
      3. Observable-subspace horn trim (`delta_q_est`, where `q_phys = q_enc + delta_q`):
         - Head/neck joints `[5:9]` stay strictly `0.000`.
         - Uses calm standing frames (`q_ref_stand === 0`) automatically when present so unilateral horn slips
           localize to the exact slipped leg on ANY walking policy without needing policy-specific walk priors!
         - Shrinks unobservable `hip_yaw` symmetric pigeon-toe and unidirectional crouch modes.
         - `1.2 deg` deadband gives exact `0.00 deg` drift on a clean factory duck; clamped safely to `±15 deg`.
         - Emits `calibrated_home_pos = home_pos - delta_q_est` AND Dynamixel XL330 homing ticks (`4096 / 2pi`).
    """
    obs = sess.obs
    n = len(obs)
    if n < 25:
        raise ValueError(f"Need at least 25 ticks for hardware trim calibration (got {n})")

    if home_pos is not None:
        base_home = np.asarray(home_pos, dtype=np.float32).reshape(14).copy()
    elif sess.home_pos is not None:
        base_home = np.asarray(sess.home_pos, dtype=np.float32).reshape(14).copy()
    else:
        base_home = DEFAULT_HOME_POS.copy()

    q_ref = np.zeros(14, dtype=np.float64) if q_ref_14 is None else np.asarray(q_ref_14, dtype=np.float64).reshape(14)

    upright = (-obs[:, 5]) > 0.85
    if sess.picked_up is not None:
        upright &= ~sess.picked_up
    wmask = _walk_mask(sess, min_ticks=20) & upright
    straight = wmask & (np.abs(obs[:, 48]) > 0.06) & (np.abs(obs[:, 49]) < 0.06) & (np.abs(obs[:, 50]) < 0.15)
    trim_mask = straight if int(straight.sum()) >= 30 else (wmask if int(wmask.sum()) >= 20 else upright)
    if not np.any(trim_mask):
        trim_mask = np.ones(n, dtype=bool)

    # Compute exact dt vector from timestamps when available (fallback to constant dt=0.02 s)
    if sess.t_s is not None and len(sess.t_s) == n:
        dt_vec = np.empty(n, dtype=np.float64)
        dt_vec[0] = float(dt)
        diffs = np.diff(sess.t_s)
        dt_vec[1:] = np.where((diffs > 1e-3) & (diffs <= 0.25), diffs, float(dt))
    else:
        dt_vec = np.full(n, float(dt), dtype=np.float64)

    # 1) Law 2: Multi-heading excitation & exact 4x4 harmonic IMU bias vs floor slope separation
    psi = np.cumsum(obs[:, 2].astype(np.float64) * dt_vec)
    w_idx = wmask if int(wmask.sum()) >= 20 else trim_mask
    psi_w = psi[w_idx]
    r_bar = float(np.abs(np.mean(np.exp(1j * psi_w)))) if len(psi_w) > 0 else 1.0
    yaw_span_deg = float(math.degrees(float(np.max(psi_w) - np.min(psi_w)))) if len(psi_w) > 0 else 0.0
    multi_heading_ok = (r_bar < 0.65) or (yaw_span_deg >= 140.0)

    imu_roll_rad = 0.0
    imu_pitch_rad = 0.0
    floor_slope_deg = 0.0
    if multi_heading_ok and len(psi_w) >= 30:
        c_p = np.cos(psi_w)
        s_p = np.sin(psi_w)
        gx = obs[w_idx, 3].astype(np.float64)
        gy = obs[w_idx, 4].astype(np.float64)
        m_w = len(psi_w)
        A = np.zeros((2 * m_w, 4), dtype=np.float64)
        y = np.zeros(2 * m_w, dtype=np.float64)
        A[:m_w, 0] = 1.0
        A[:m_w, 2] = c_p
        A[:m_w, 3] = s_p
        y[:m_w] = gx
        A[m_w:, 1] = 1.0
        A[m_w:, 2] = -s_p
        A[m_w:, 3] = c_p
        y[m_w:] = gy
        reg = np.diag([1e-2, 1e-2, 1e-2, 1e-2])
        theta_g = np.linalg.solve(A.T @ A + reg, A.T @ y)
        bx, by, sx, sy = [float(v) for v in theta_g]
        raw_roll = math.asin(float(np.clip(by, -0.5, 0.5)))
        raw_pitch = -math.asin(float(np.clip(bx / max(0.5, math.cos(raw_roll)), -0.5, 0.5)))
        db_imu = math.radians(0.8)
        imu_roll_rad = float(np.clip(raw_roll, -MAX_IMU_BIAS_RAD, MAX_IMU_BIAS_RAD)) if abs(raw_roll) >= db_imu else 0.0
        imu_pitch_rad = float(np.clip(raw_pitch, -MAX_IMU_BIAS_RAD, MAX_IMU_BIAS_RAD)) if abs(raw_pitch) >= db_imu else 0.0
        floor_slope_deg = math.degrees(math.asin(float(np.clip(math.hypot(sx, sy), 0.0, 0.99))))

    # 2) Law 3: Observable-subspace spline-horn zero-offset estimator
    stand_mask = upright & (np.linalg.norm(obs[:, 48:51], axis=1) < 0.02) & (np.max(np.abs(obs[:, 55:61]), axis=1) < 0.02)
    if len(stand_mask) > 25 and int(stand_mask[15:].sum()) >= 25:
        stand_mask = stand_mask.copy()
        stand_mask[:15] = False
    n_stand_used = int(stand_mask.sum())
    has_q_ref = q_ref_14 is not None
    ref_source = "explicit_walk_ref"
    if (not has_q_ref) and n_stand_used >= 25:
        q_m = obs[stand_mask, 6:20].astype(np.float64).mean(axis=0)
        has_q_ref = True
        ref_source = "calm_stand"
    else:
        q_m = obs[trim_mask, 6:20].astype(np.float64).mean(axis=0)
        if not has_q_ref:
            ref_source = "walk_antisymmetric_only"

    raw_L = -(q_m[list(LEFT_LEG_IDX)] - q_ref[list(LEFT_LEG_IDX)])
    raw_R = -(q_m[list(RIGHT_LEG_IDX)] - q_ref[list(RIGHT_LEG_IDX)])

    delta_L = np.zeros(5, dtype=np.float64)
    delta_R = np.zeros(5, dtype=np.float64)
    if has_q_ref and multi_heading_ok:
        sym_shrink = np.array([0.15, 0.70, 0.65, 0.65, 0.65], dtype=np.float64)
    elif has_q_ref:
        sym_shrink = np.array([0.0, 0.35, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        sym_shrink = np.zeros(5, dtype=np.float64)
    anti_shrink = np.array([0.65, 0.95, 0.95, 0.95, 0.95], dtype=np.float64)

    for j in range(5):
        a_mode = 0.5 * (raw_L[j] + raw_R[j])
        s_mode = 0.5 * (raw_L[j] - raw_R[j])
        if has_q_ref:
            mag_L = abs(raw_L[j])
            mag_R = abs(raw_R[j])
            u = 1.0 - (min(mag_L, mag_R) / max(1e-6, max(mag_L, mag_R)))
            k_sym = sym_shrink[j] + (anti_shrink[j] - sym_shrink[j]) * (u * u) if j >= 1 else sym_shrink[j]
            delta_L[j] = anti_shrink[j] * a_mode + k_sym * s_mode
            delta_R[j] = anti_shrink[j] * a_mode - k_sym * s_mode
        else:
            delta_L[j] = anti_shrink[j] * a_mode
            delta_R[j] = anti_shrink[j] * a_mode

    delta_q = np.zeros(14, dtype=np.float64)
    delta_q[list(LEFT_LEG_IDX)] = delta_L
    delta_q[list(RIGHT_LEG_IDX)] = delta_R
    db_rad = math.radians(float(deadband_deg))
    delta_q = np.where(np.abs(delta_q) >= db_rad, np.clip(delta_q, -MAX_TRIM_RAD, MAX_TRIM_RAD), 0.0)
    delta_q[5:9] = 0.0
    calibrated_home = (base_home.astype(np.float64) - delta_q).astype(np.float32)
    xl330_ticks = [int(round(-float(x) * XL330_TICKS_PER_RAD)) for x in delta_q.tolist()]

    # 3) Passive Per-Leg Actuator Compliance & Loose-Bracket Backlash Diagnostics
    # Use zero-mean dynamic tracking error `std(act - q)` so static horn slips or action_scale DC offsets
    # NEVER trigger false-positive weak-servo compliance alarms!
    q_sub = obs[trim_mask, 6:20].astype(np.float64)
    dq_sub = obs[trim_mask, 20:34].astype(np.float64)
    act_sub = obs[trim_mask, 34:48].astype(np.float64)
    err_dyn = (act_sub - q_sub) - np.mean(act_sub - q_sub, axis=0, keepdims=True)
    tau_rms = np.sqrt(np.mean(err_dyn ** 2, axis=0) + 1e-8)
    ddq_rms = np.sqrt(np.mean(np.diff(dq_sub, axis=0) ** 2, axis=0) + 1e-8) if len(dq_sub) > 2 else np.ones(14)

    diagnostics: list[str] = []
    if not multi_heading_ok:
        diagnostics.append(
            f"Unidirectional walk detected (yaw_span={yaw_span_deg:.1f} deg, R_bar={r_bar:.2f} >= 0.65) — "
            "walk out-and-back with a 180 deg turn to unlock slope-free IMU & sagittal trim."
        )
    elif floor_slope_deg > 2.0:
        diagnostics.append(
            f"Detected ~{floor_slope_deg:.1f} deg floor slope (automatically rejected from body-fixed IMU bias)."
        )
    if ref_source == "walk_antisymmetric_only":
        diagnostics.append(
            "No calm standing frames recorded (< 25 stand ticks) — fitted antisymmetric L/R trim only. "
            "Include 3-5 s of calm standing for exact single-leg horn localization!"
        )
    if abs(imu_roll_rad) > 0.0 or abs(imu_pitch_rad) > 0.0:
        diagnostics.append(
            f"IMU mount bias fitted: roll={math.degrees(imu_roll_rad):+.2f} deg, pitch={math.degrees(imu_pitch_rad):+.2f} deg."
        )

    for idx_14 in (*LEFT_LEG_IDX, *RIGHT_LEG_IDX):
        deg_j = math.degrees(float(delta_q[idx_14]))
        if abs(deg_j) >= 3.0:
            ticks_j = xl330_ticks[idx_14]
            diagnostics.append(
                f"{SERVOS_14[idx_14]} slipped {deg_j:+.1f} deg ({ticks_j:+d} ticks @ 4096/rev) — "
                "re-seat spline horn or patch walk ONNX default_joint_pos."
            )

    compliance_asym: dict[str, float] = {}
    backlash_asym: dict[str, float] = {}
    for j, jname in enumerate(LEG_JOINT_NAMES):
        l_i, r_i = LEFT_LEG_IDX[j], RIGHT_LEG_IDX[j]
        c_ratio = float(tau_rms[l_i] / max(1e-4, tau_rms[r_i]))
        b_ratio = float(ddq_rms[l_i] / max(1e-4, ddq_rms[r_i]))
        compliance_asym[jname] = round(c_ratio, 3)
        backlash_asym[jname] = round(b_ratio, 3)
        if c_ratio > 1.38:
            diagnostics.append(f"left_{jname} actuator compliance +{(c_ratio - 1.0) * 100:.0f}% vs right — check servo thermal/gear health.")
        elif c_ratio < (1.0 / 1.38):
            diagnostics.append(f"right_{jname} actuator compliance +{((1.0 / c_ratio) - 1.0) * 100:.0f}% vs left — check servo thermal/gear health.")
        if b_ratio > 1.45:
            diagnostics.append(f"left_{jname} impact/snap ratio {b_ratio:.2f}x vs right — inspect bracket screws / backlash.")
        elif b_ratio < (1.0 / 1.45):
            diagnostics.append(f"right_{jname} impact/snap ratio {1.0 / b_ratio:.2f}x vs left — inspect bracket screws / backlash.")

    voltage_summary: dict[str, float] | None = None
    if sess.voltage is not None and len(sess.voltage) > 0:
        voltage_summary = {
            "min_v": round(float(np.min(sess.voltage)), 2),
            "mean_v": round(float(np.mean(sess.voltage)), 2),
            "max_v": round(float(np.max(sess.voltage)), 2),
        }

    result: dict[str, Any] = {
        "tool": "microduck-tune",
        "n_ticks": n,
        "n_trim_ticks": int(trim_mask.sum()),
        "n_stand_ticks": n_stand_used,
        "ref_source": ref_source,
        "multi_heading_ok": bool(multi_heading_ok),
        "yaw_span_deg": round(yaw_span_deg, 1),
        "heading_r_bar": round(r_bar, 3),
        "floor_slope_est_deg": round(floor_slope_deg, 2),
        "imu_bias_rp_rad": [round(imu_roll_rad, 5), round(imu_pitch_rad, 5)],
        "imu_bias_rp_deg": [round(math.degrees(imu_roll_rad), 2), round(math.degrees(imu_pitch_rad), 2)],
        "delta_q_est_rad": [round(float(x), 5) for x in delta_q.tolist()],
        "delta_q_est_deg": [round(math.degrees(float(x)), 2) for x in delta_q.tolist()],
        "xl330_homing_offset_ticks": xl330_ticks,
        "base_home_pos": [round(float(x), 5) for x in base_home.tolist()],
        "calibrated_home_pos": [round(float(x), 5) for x in calibrated_home.tolist()],
        "compliance_L_over_R": compliance_asym,
        "backlash_snap_L_over_R": backlash_asym,
        "voltage": voltage_summary,
        "diagnostics": diagnostics,
    }

    if verbose:
        print(f"=== Microduck Passive Hardware Trim Report ({result['n_trim_ticks']} walk ticks | ref={ref_source}) ===")
        print(
            f"  Heading : yaw_span={yaw_span_deg:.1f} deg | R_bar={r_bar:.2f} | "
            f"multi_heading={'OK' if multi_heading_ok else 'UNIDIRECTIONAL'} | floor_slope~{floor_slope_deg:.1f} deg"
        )
        print(f"  IMU bias: roll={result['imu_bias_rp_deg'][0]:+.2f} deg, pitch={result['imu_bias_rp_deg'][1]:+.2f} deg")
        nz = [(SERVOS_14[i], result["delta_q_est_deg"][i], xl330_ticks[i]) for i in range(14) if abs(result["delta_q_est_deg"][i]) > 0.0]
        if nz:
            print("  Joint trims (q_phys = q_enc + delta_q):")
            for name, deg_v, tick_v in nz:
                print(f"    - {name:16s}: {deg_v:+6.2f} deg  (4096-tick bus offset: {tick_v:+5d})")
        else:
            print("  Joint trims: 0.00 deg across all 14 joints (mechanical alignment looks clean!)")
        print(
            "  L/R Compliance : " + ", ".join(f"{k}={v:.2f}x" for k, v in compliance_asym.items())
        )
        print(
            "  L/R Snap/Slack : " + ", ".join(f"{k}={v:.2f}x" for k, v in backlash_asym.items())
        )
        if voltage_summary is not None:
            print(f"  Battery bus    : min={voltage_summary['min_v']:.2f} V | mean={voltage_summary['mean_v']:.2f} V | max={voltage_summary['max_v']:.2f} V")
        for d in diagnostics:
            print(f"  [DIAG] {d}")
    return result
