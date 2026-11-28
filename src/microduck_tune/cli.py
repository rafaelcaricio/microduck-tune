#!/usr/bin/env python3
"""CLI entrypoint for `microduck-tune` — standalone hardware tuning for any Microduck."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .onnx_meta import patch_onnx_home_pos, read_onnx_home_pos, read_onnx_metadata
from .protocol import DEFAULT_SOCK, SERVOS_14, check_robotd_config, record_from_robotd
from .tuner import audit_channels, audit_lr_symmetry, fit_hardware_trim, load_session


def _parse_home_pos_arg(raw: str | None) -> np.ndarray | None:
    if not raw:
        return None
    vals = [float(x) for x in raw.split(",") if x.strip()]
    if len(vals) != 14:
        raise ValueError(f"--home-pos requires 14 comma-separated radians (got {len(vals)})")
    return np.asarray(vals, dtype=np.float32)


def _cmd_inspect(args: argparse.Namespace) -> int:
    meta = read_onnx_metadata(args.onnx)
    print(f"=== ONNX Metadata: {args.onnx} ===")
    for k in (
        "task_id", "robot_profile", "battery_cells", "action_scale",
        "joint_names", "default_joint_pos",
        "microduck_tune_delta_q_rad", "microduck_tune_imu_rp_rad", "microduck_tune_multi_heading",
    ):
        if k in meta:
            print(f"  {k:28s}: {meta[k]}")
    hp = read_onnx_home_pos(args.onnx)
    if hp is not None:
        print("  Parsed default_joint_pos (deg):")
        for name, rad in zip(SERVOS_14, hp.tolist(), strict=True):
            print(f"    {name:16s}: {rad:+.5f} rad ({rad * 180.0 / np.pi:+6.2f} deg)")
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    hp = _parse_home_pos_arg(args.home_pos)
    summary = record_from_robotd(
        out_log=args.out,
        sock_path=args.sock,
        duration_s=args.duration,
        action_scale=args.action_scale,
        home_pos=hp,
        policy_onnx=args.policy,
        battery_cells=args.battery,
    )
    print(
        f"[microduck-tune] Saved {summary.n_ticks} ticks ({summary.n_stand_ticks} stand, {summary.n_walk_ticks} walk, "
        f"yaw_span={summary.yaw_span_deg:.1f} deg, multi_heading={'OK' if summary.multi_heading_ok else 'NO'}) -> {summary.log_path}"
    )
    return 0


def _run_analysis(
    log_path: Path,
    *,
    home_pos: np.ndarray | None,
    policy_onnx: Path | None,
    deadband_deg: float,
    out_trim: Path | None,
    patch_onnx: Path | None,
    out_onnx: Path | None,
    battery: str,
) -> int:
    sess = load_session(log_path)
    hp = home_pos
    if hp is None and policy_onnx is not None and policy_onnx.is_file():
        hp = read_onnx_home_pos(policy_onnx)
    elif hp is None and patch_onnx is not None and patch_onnx.is_file():
        hp = read_onnx_home_pos(patch_onnx)

    audit_channels(sess.obs, log_path.name, verbose=True)
    print()
    audit_lr_symmetry(sess, verbose=True)
    print()
    trim = fit_hardware_trim(sess, home_pos=hp, deadband_deg=deadband_deg, verbose=True)

    cfg = check_robotd_config(battery_cells=battery)
    if cfg.get("found"):
        print(f"\n=== Local robotd.toml Check ({', '.join(cfg['paths'])}) ===")
        print(f"  action_scale={cfg['action_scale']} | voltage_adapt={cfg['voltage_adapt']} (profile={battery})")
        for w in cfg["warnings"]:
            print(f"  [WARN] {w}")
        if not cfg["warnings"]:
            print("  [OK] robotd.toml policy settings look healthy!")

    if out_trim is not None:
        out_trim.parent.mkdir(parents=True, exist_ok=True)
        out_trim.write_text(json.dumps(trim, indent=2), encoding="utf-8")
        print(f"\n[OK] Saved hardware trim JSON -> {out_trim}")

    src_patch = patch_onnx
    if src_patch is not None:
        dst = out_onnx or src_patch.with_name(src_patch.stem + "_tuned.onnx")
        patch_onnx_home_pos(src_patch, dst, trim)
        print(f"[OK] Wrote tuned ONNX -> {dst}")
        print("\nNext step (load strictly while parked upright at calm stand):")
        print(f"  robotctl policy load walk {dst.resolve()}")
        print("Revert at any time:")
        print(f"  robotctl policy load walk {src_patch.resolve()}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    return _run_analysis(
        args.log,
        home_pos=_parse_home_pos_arg(args.home_pos),
        policy_onnx=args.policy,
        deadband_deg=args.deadband_deg,
        out_trim=args.out_trim,
        patch_onnx=args.patch_onnx,
        out_onnx=args.out_onnx,
        battery=args.battery,
    )


def _cmd_patch(args: argparse.Namespace) -> int:
    trim = json.loads(args.trim.read_text(encoding="utf-8"))
    dst = args.out_onnx or args.onnx.with_name(args.onnx.stem + "_tuned.onnx")
    patch_onnx_home_pos(args.onnx, dst, trim)
    print(f"[OK] Patched {args.onnx.name} -> {dst}")
    print(f"  Load at stand_calm: robotctl policy load walk {dst.resolve()}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    hp = _parse_home_pos_arg(args.home_pos)
    summary = record_from_robotd(
        out_log=args.log_out,
        sock_path=args.sock,
        duration_s=args.duration,
        action_scale=args.action_scale,
        home_pos=hp,
        policy_onnx=args.policy,
        battery_cells=args.battery,
    )
    if summary.n_ticks < 25:
        print(f"[ERROR] Only recorded {summary.n_ticks} ticks (< 25). Make sure robotd is running and streaming.", file=sys.stderr)
        return 1
    patch_src = args.patch_onnx
    if patch_src is None and args.auto_patch and summary.walk_policy_path and Path(summary.walk_policy_path).is_file():
        patch_src = Path(summary.walk_policy_path)
    print()
    return _run_analysis(
        summary.log_path,
        home_pos=summary.home_pos_used,
        policy_onnx=args.policy,
        deadband_deg=args.deadband_deg,
        out_trim=args.out_trim,
        patch_onnx=patch_src,
        out_onnx=args.out_onnx,
        battery=args.battery,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="microduck-tune",
        description="Standalone passive hardware tuning, spline-horn trim, and servo health diagnostics for ANY Microduck (no JEPA required).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. One-shot wizard: record + analyze + optional ONNX patch
    pr = sub.add_parser("run", help="Record an out-and-back walk from /run/robotd.sock, analyze, and optionally patch your walk ONNX")
    pr.add_argument("--sock", default=DEFAULT_SOCK, help="robotd Unix socket path (default /run/robotd.sock)")
    pr.add_argument("--duration", type=float, default=45.0, help="Max recording duration in seconds (default 45; Ctrl-C ends early)")
    pr.add_argument("--log-out", type=Path, default=Path("/tmp/microduck_tune_walk.jsonl"), help="Where to save recorded telemetry")
    pr.add_argument("--out-trim", type=Path, default=Path("/tmp/microduck_trim.json"), help="Where to save fitted trim JSON")
    pr.add_argument("--policy", type=Path, default=None, help="Optional walk ONNX to read base default_joint_pos from")
    pr.add_argument("--patch-onnx", type=Path, default=None, help="Optional walk ONNX to patch with calibrated default_joint_pos")
    pr.add_argument("--auto-patch", action="store_true", help="Automatically patch the active walk ONNX reported by robotd (writes *_tuned.onnx)")
    pr.add_argument("--out-onnx", type=Path, default=None, help="Output path for patched ONNX (default: <src>_tuned.onnx)")
    pr.add_argument("--action-scale", type=float, default=None, help="Override robotd action_scale (auto-read from robotd.toml if omitted)")
    pr.add_argument("--home-pos", default=None, help="Optional 14 comma-separated base home_pos radians")
    pr.add_argument("--deadband-deg", type=float, default=1.2, help="Trim deadband in degrees (default 1.2)")
    pr.add_argument("--battery", default="2s", choices=["2s", "3s"], help="Battery profile for robotd.toml check (default 2s)")
    pr.set_defaults(func=_cmd_run)

    # 2. Record only
    prec = sub.add_parser("record", help="Record read-only telemetry from /run/robotd.sock to a .jsonl file")
    prec.add_argument("--sock", default=DEFAULT_SOCK)
    prec.add_argument("--duration", type=float, default=45.0)
    prec.add_argument("--out", type=Path, required=True, help="Output .jsonl path")
    prec.add_argument("--policy", type=Path, default=None)
    prec.add_argument("--action-scale", type=float, default=None)
    prec.add_argument("--home-pos", default=None)
    prec.add_argument("--battery", default="2s", choices=["2s", "3s"])
    prec.set_defaults(func=_cmd_record)

    # 3. Analyze offline log
    pa = sub.add_parser("analyze", help="Analyze a recorded .jsonl walk (works with microduck-tune or jepad shadow logs)")
    pa.add_argument("log", type=Path, help="Path to recorded .jsonl telemetry log")
    pa.add_argument("--policy", type=Path, default=None, help="Optional walk ONNX to read base default_joint_pos")
    pa.add_argument("--home-pos", default=None, help="Optional 14 comma-separated base home_pos radians")
    pa.add_argument("--deadband-deg", type=float, default=1.2)
    pa.add_argument("--out-trim", type=Path, default=None, help="Save trim report JSON")
    pa.add_argument("--patch-onnx", type=Path, default=None, help="Emit calibrated ONNX with updated default_joint_pos")
    pa.add_argument("--out-onnx", type=Path, default=None, help="Output path for patched ONNX")
    pa.add_argument("--battery", default="2s", choices=["2s", "3s"])
    pa.set_defaults(func=_cmd_analyze)

    # 4. Patch ONNX from an existing trim.json
    pp = sub.add_parser("patch", help="Apply an existing trim.json to ANY Microduck walk ONNX (zero onnx/torch dependency)")
    pp.add_argument("--trim", type=Path, required=True, help="Path to trim.json produced by `microduck-tune analyze`")
    pp.add_argument("--onnx", type=Path, required=True, help="Source walk ONNX (e.g. velstand_v10.onnx or adaptive walk)")
    pp.add_argument("--out-onnx", type=Path, default=None, help="Destination patched ONNX (default: <src>_tuned.onnx)")
    pp.set_defaults(func=_cmd_patch)

    # 5. Inspect ONNX metadata
    pi = sub.add_parser("inspect", help="Inspect joint names, default_joint_pos, and trim metadata inside any Microduck ONNX")
    pi.add_argument("onnx", type=Path, help="Path to .onnx policy file")
    pi.set_defaults(func=_cmd_inspect)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    rc = args.func(args)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
