"""Read-only `robotd` API v68 Unix-socket client, 61-D obs reconstructor, and `robotd.toml` auditor.

Connects strictly read-only (`hello` + `robot.subscribe` + `robot.policies` + `robot.health`) to
`/run/robotd.sock` on ANY Microduck running upstream `robotd` — NEVER sends motion commands and
requires ZERO JEPA / ONNX Runtime / PyTorch dependencies.
"""
from __future__ import annotations

import contextlib
import json
import math
import select
import signal
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .onnx_meta import read_onnx_home_pos

API_VERSION = 68
MIN_COMPAT_API_VERSION = 60
DEFAULT_SOCK = "/run/robotd.sock"
OBS_DIM = 61
MOUTH_INDEX = 9  # `duck-ipc-proto` 15-servo wire order inserts "mouth" at index 9

SERVOS_14 = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)

# Standard Microduck standing pose (identical to upstream `velstand_v10.onnx` `default_joint_pos`)
DEFAULT_HOME_POS = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float32)

# Upstream `robotd/src/control.rs` target IIR alphas (legs = 0.70, head = 0.50)
IIR_ALPHA = np.array([
    0.7, 0.7, 0.7, 0.7, 0.7,
    0.5, 0.5, 0.5, 0.5,
    0.7, 0.7, 0.7, 0.7, 0.7,
], dtype=np.float32)


def _strip_15_to_14(arr: list[Any]) -> np.ndarray:
    if len(arr) >= 15:
        return np.asarray([float(arr[i]) for i in range(15) if i != MOUTH_INDEX], dtype=np.float32)
    return np.asarray([float(x) for x in arr[:14]], dtype=np.float32)


def _extract_state_time_s(params: dict[str, Any]) -> float | None:
    t_ns = params.get("t_ns")
    if isinstance(t_ns, (int, float)) and t_ns > 0:
        return float(t_ns) * 1e-9
    t_s = params.get("t")
    if isinstance(t_s, (int, float)):
        return float(t_s)
    return None


@dataclass
class ObsParserState:
    """Stateful parser for dt-aware velocity fallback and 1-tick IIR target inversion."""

    prev_q_rel: np.ndarray | None = None
    prev_t_s: float | None = None
    prev_targets_14: np.ndarray | None = None
    prev_act_14: np.ndarray | None = None
    action_scale: float = 0.9
    iir_invert: bool = True
    home_pos: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.home_pos is None:
            self.home_pos = DEFAULT_HOME_POS.copy()
        else:
            self.home_pos = np.asarray(self.home_pos, dtype=np.float32).reshape(14).copy()

    def reset_derivatives(self) -> None:
        self.prev_q_rel = None
        self.prev_t_s = None
        self.prev_targets_14 = None
        self.prev_act_14 = None


@dataclass
class ParsedTick:
    obs_61: np.ndarray
    t_s: float
    policy: str
    picked_up: bool
    voltage: float | None = None


def build_obs_61_from_robot_state(
    params: dict[str, Any],
    pstate: ObsParserState,
    fallback_t_s: float = 0.0,
) -> ParsedTick:
    """Reconstruct canonical 61-D observation vector from an upstream `robotd` API v68 `robot.state` packet."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    home_pos = pstate.home_pos

    policy = str(params.get("policy") or params.get("active_policy") or "").strip().lower()
    safety = params.get("safety") or {}
    picked = bool(safety.get("picked_up", False))
    st_t = _extract_state_time_s(params)
    t_out = st_t if st_t is not None else float(fallback_t_s)

    voltage: float | None = None
    power = params.get("power") or params.get("battery")
    if isinstance(power, dict):
        v = power.get("voltage") or power.get("v_bus") or power.get("volts")
        if isinstance(v, (int, float)):
            voltage = float(v)
    elif isinstance(params.get("voltage"), (int, float)):
        voltage = float(params["voltage"])

    # 1. Twist command
    mv = params.get("move") or {}
    applied = mv.get("applied") if isinstance(mv, dict) else None
    requested = mv.get("requested") if isinstance(mv, dict) else None
    if isinstance(applied, list) and len(applied) >= 3:
        obs[48:51] = [float(applied[0]), float(applied[1]), float(applied[2])]
    elif isinstance(requested, list) and len(requested) >= 3:
        obs[48:51] = [float(requested[0]), float(requested[1]), float(requested[2])]
    elif isinstance(params.get("cmd"), list) and len(params["cmd"]) >= 3:
        obs[48:51] = [float(params["cmd"][0]), float(params["cmd"][1]), float(params["cmd"][2])]

    # Direct pre-packed 61-D obs shortcut (synthetic / replay packets)
    raw_obs = params.get("obs")
    if isinstance(raw_obs, list) and len(raw_obs) == OBS_DIM:
        obs = np.asarray(raw_obs, dtype=np.float32)
        return ParsedTick(obs_61=obs, t_s=t_out, policy=policy, picked_up=picked, voltage=voltage)

    # 2. IMU gyro & projected gravity
    imu = params.get("imu") or {}
    gyro = imu.get("gyro") or [0.0, 0.0, 0.0]
    obs[0:3] = [float(gyro[0]), float(gyro[1]), float(gyro[2])]

    grav = safety.get("gravity") or imu.get("gravity")
    if isinstance(grav, list) and len(grav) >= 3:
        obs[3:6] = [float(grav[0]), float(grav[1]), float(grav[2])]
    else:
        rpy = imu.get("rpy") or [0.0, 0.0, 0.0]
        r, p = float(rpy[0]), float(rpy[1])
        obs[3] = math.sin(p)
        obs[4] = -math.sin(r) * math.cos(p)
        obs[5] = -math.cos(r) * math.cos(p)

    # 3. Joint positions (relative to home_pos)
    servos_dict = params.get("servos") if isinstance(params.get("servos"), dict) else None
    pos_raw = params.get("joints") if isinstance(params.get("joints"), list) else (
        servos_dict.get("positions") if servos_dict is not None else params.get("joint_pos")
    )
    if isinstance(pos_raw, dict):
        q14 = np.array([float(pos_raw.get(n, home_pos[i])) for i, n in enumerate(SERVOS_14)], dtype=np.float32)
        obs[6:20] = q14 - home_pos
    elif isinstance(pos_raw, list) and len(pos_raw) >= 14:
        obs[6:20] = _strip_15_to_14(pos_raw) - home_pos

    # 4. Joint velocities (or dt-aware finite difference fallback)
    vel_raw = params.get("velocities") if isinstance(params.get("velocities"), list) else (
        servos_dict.get("velocities") if servos_dict is not None else params.get("joint_vel")
    )
    if isinstance(vel_raw, dict) and len(vel_raw) >= 14:
        obs[20:34] = [float(vel_raw.get(n, 0.0)) for n in SERVOS_14]
    elif isinstance(vel_raw, list) and len(vel_raw) >= 14:
        obs[20:34] = _strip_15_to_14(vel_raw)
    elif pstate.prev_q_rel is not None:
        dt = 0.02
        if st_t is not None and pstate.prev_t_s is not None:
            dt_obs = st_t - pstate.prev_t_s
            if 1e-3 < dt_obs <= 0.25:
                dt = dt_obs
        obs[20:34] = (obs[6:20] - pstate.prev_q_rel) / float(dt)
    pstate.prev_q_rel = obs[6:20].copy()
    pstate.prev_t_s = st_t

    # 5. Last action (IIR-inverted from targets_t)
    raw_act = params.get("last_actions")
    tgt_raw = params.get("targets") if isinstance(params.get("targets"), list) else (
        servos_dict.get("targets") if servos_dict is not None else None
    )
    if isinstance(raw_act, list) and len(raw_act) >= 14:
        obs[34:48] = _strip_15_to_14(raw_act)
    elif isinstance(tgt_raw, list) and len(tgt_raw) >= 14:
        y14 = _strip_15_to_14(tgt_raw)
        if pstate.iir_invert and pstate.prev_targets_14 is not None and (not policy or policy == "walk"):
            y_unfilt = (y14 - (1.0 - IIR_ALPHA) * pstate.prev_targets_14) / IIR_ALPHA
        else:
            y_unfilt = y14
        act_cur = (y_unfilt - home_pos) / max(1e-4, float(pstate.action_scale))
        obs[34:48] = pstate.prev_act_14 if pstate.prev_act_14 is not None else 0.0
        if not policy or policy == "walk":
            pstate.prev_targets_14 = y14
            pstate.prev_act_14 = act_cur
        else:
            pstate.prev_targets_14 = None
            pstate.prev_act_14 = None
    elif isinstance(tgt_raw, dict):
        y14 = np.array([float(tgt_raw.get(n, home_pos[i])) for i, n in enumerate(SERVOS_14)], dtype=np.float32)
        act_cur = (y14 - home_pos) / max(1e-4, float(pstate.action_scale))
        obs[34:48] = pstate.prev_act_14 if pstate.prev_act_14 is not None else 0.0
        pstate.prev_act_14 = act_cur if (not policy or policy == "walk") else None
    else:
        obs[34:48] = obs[6:20]

    # 6. Head & body commands
    hd = params.get("head")
    if isinstance(hd, list) and len(hd) >= 4:
        obs[51:55] = [float(hd[0]), float(hd[1]), float(hd[2]), float(hd[3])]
    elif isinstance(hd, dict):
        obs[51] = float(hd.get("neck_pitch", 0.0))
        obs[52] = float(hd.get("head_pitch", 0.0))
        obs[53] = float(hd.get("head_yaw", 0.0))
        obs[54] = float(hd.get("head_roll", 0.0))

    bd = params.get("pose") or params.get("body")
    if isinstance(bd, dict):
        obs[57] = float(bd.get("z", 0.0))
        obs[58] = float(bd.get("roll", 0.0))
        obs[59] = float(bd.get("pitch", 0.0))

    return ParsedTick(obs_61=obs, t_s=t_out, policy=policy, picked_up=picked, voltage=voltage)


def check_robotd_config(
    toml_paths: tuple[Path, ...] | None = None,
    battery_cells: str = "2s",
    expected_action_scale: float | None = None,
) -> dict[str, Any]:
    """Read-only audit of `/etc/robot/robotd.toml` + `/var/lib/robot/robotd.toml`."""
    try:
        import tomllib
    except ModuleNotFoundError:
        return {"found": False, "action_scale": None, "voltage_adapt": None, "warnings": []}

    paths = toml_paths or (Path("/etc/robot/robotd.toml"), Path("/var/lib/robot/robotd.toml"))
    policy_cfg: dict[str, Any] = {}
    found_paths: list[str] = []
    for p in paths:
        try:
            with p.open("rb") as f:
                data = tomllib.load(f)
            found_paths.append(str(p))
            if isinstance(data.get("policy"), dict):
                policy_cfg.update(data["policy"])
        except FileNotFoundError:
            continue
        except (PermissionError, OSError, ValueError):
            return {"found": False, "action_scale": None, "voltage_adapt": None, "warnings": []}

    if not found_paths:
        return {"found": False, "action_scale": None, "voltage_adapt": None, "warnings": []}

    cfg_scale = float(policy_cfg.get("action_scale", 0.9))
    cfg_vadapt = bool(policy_cfg.get("voltage_adapt", True))
    warns: list[str] = []
    cells = str(battery_cells).strip().lower()
    if cells == "3s":
        exp = 1.0 if expected_action_scale is None else float(expected_action_scale)
        if abs(cfg_scale - exp) > 1e-3:
            warns.append(
                f"robotd.toml [policy].action_scale={cfg_scale:.3f} != expected {exp:.3f} for 3S build."
            )
        if cfg_vadapt:
            warns.append(
                "robotd.toml [policy].voltage_adapt=true on 3S bus causes a silent -22..-30% action crush (set voltage_adapt = false)."
            )
    else:
        if not (0.60 <= cfg_scale <= 1.20):
            warns.append(f"robotd.toml [policy].action_scale={cfg_scale:.3f} is outside normal 2S range [0.60, 1.20].")
    return {
        "found": True,
        "paths": found_paths,
        "action_scale": cfg_scale,
        "voltage_adapt": cfg_vadapt,
        "warnings": warns,
    }


class _NdjsonLineReader:
    """Non-corrupting `select` + `recv` NDJSON reader immune to socket timeout tainting."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._buf = bytearray()
        self._eof = False

    def readline(self, timeout_s: float) -> str:
        deadline = time.monotonic() + float(timeout_s)
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line.decode("utf-8", errors="replace")
            if self._eof:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line.decode("utf-8", errors="replace")
                return ""
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("socket read timed out")
            ready, _, _ = select.select([self._sock], [], [], rem)
            if not ready:
                raise TimeoutError("socket read timed out")
            chunk = self._sock.recv(4096)
            if not chunk:
                self._eof = True
                continue
            self._buf.extend(chunk)


def _send_ndjson(sock: socket.socket, obj: dict[str, Any]) -> None:
    sock.sendall((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))


def _extract_walk_policy_path(res: dict[str, Any]) -> str | None:
    slots = res.get("slots")
    if isinstance(slots, list):
        for entry in slots:
            if isinstance(entry, dict) and str(entry.get("slot", "")).strip().lower() == "walk":
                p = str(entry.get("path") or "").strip()
                if p and p.lower() != "none":
                    return p
    w = str(res.get("walk") or "").strip()
    if w and w.lower() != "none":
        return w
    return None


@dataclass
class RecordSummary:
    log_path: Path
    n_ticks: int
    n_stand_ticks: int
    n_walk_ticks: int
    yaw_span_deg: float
    heading_r_bar: float
    multi_heading_ok: bool
    walk_policy_path: str | None
    home_pos_used: np.ndarray


def record_from_robotd(
    out_log: Path,
    sock_path: str = DEFAULT_SOCK,
    duration_s: float = 45.0,
    action_scale: float | None = None,
    home_pos: np.ndarray | None = None,
    policy_onnx: Path | None = None,
    battery_cells: str = "2s",
    quiet: bool = False,
) -> RecordSummary:
    """Connect strictly read-only to `/run/robotd.sock` and record a clean calibration walk `.jsonl`.

    Guides the operator live in the terminal to capture:
      1) ~3-5 s of calm standing (`q_ref_stand === 0`, enabling exact unilateral horn localization on ANY policy)
      2) ~20-35 s out-and-back walk with a 180 deg turn (`multi_heading_ok`, separating IMU bias from floor slope)
    """
    stop = False

    def _sig(_signum, _frame):
        nonlocal stop
        stop = True

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    if threading_is_main():
        signal.signal(signal.SIGINT, _sig)
        signal.signal(signal.SIGTERM, _sig)

    # Resolve action_scale & home_pos before connecting
    cfg = check_robotd_config(battery_cells=battery_cells)
    eff_scale = float(action_scale) if action_scale is not None else float(cfg["action_scale"] or (0.9 if battery_cells == "2s" else 1.0))
    eff_home = DEFAULT_HOME_POS.copy() if home_pos is None else np.asarray(home_pos, dtype=np.float32).reshape(14).copy()
    if home_pos is None and policy_onnx is not None and policy_onnx.is_file():
        hp = read_onnx_home_pos(policy_onnx)
        if hp is not None:
            eff_home = hp

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(sock_path)
    s.settimeout(None)
    reader = _NdjsonLineReader(s)
    detected_walk_path: str | None = str(policy_onnx) if policy_onnx is not None else None

    try:
        _send_ndjson(s, {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"api_version": API_VERSION, "client": "microduck-tune"}})
        hello_raw = reader.readline(5.0).strip()
        with contextlib.suppress(ValueError):
            h_obj = json.loads(hello_raw)
            srv_ver = (h_obj.get("result") or {}).get("api_version")
            if isinstance(srv_ver, int) and srv_ver < MIN_COMPAT_API_VERSION and not quiet:
                print(f"[microduck-tune WARN] robotd api_version={srv_ver} < {MIN_COMPAT_API_VERSION}", file=sys.stderr)

        _send_ndjson(s, {"jsonrpc": "2.0", "id": 2, "method": "robot.subscribe", "params": {"hz": 50}})
        sub_raw = reader.readline(5.0).strip()
        with contextlib.suppress(ValueError, TypeError):
            sub_res = (json.loads(sub_raw) or {}).get("result") or {}
            wp = _extract_walk_policy_path(sub_res)
            if wp:
                detected_walk_path = wp
                if home_pos is None and policy_onnx is None and Path(wp).is_file():
                    hp = read_onnx_home_pos(wp)
                    if hp is not None:
                        eff_home = hp

        with contextlib.suppress(OSError):
            _send_ndjson(s, {"jsonrpc": "2.0", "id": 3, "method": "robot.policies", "params": {}})

        if not quiet:
            print(f"[microduck-tune] Connected read-only to {sock_path} (scale={eff_scale:.2f}, max {duration_s:.0f}s)")
            if detected_walk_path:
                print(f"[microduck-tune] Active walk policy: {detected_walk_path}")
            print("[microduck-tune] Protocol: (1) Stand calm 3-5s -> (2) Walk straight 2-3m -> (3) Turn 180 deg & walk back -> Ctrl-C when ready.")

        pstate = ObsParserState(action_scale=eff_scale, iir_invert=True, home_pos=eff_home)
        out_log.parent.mkdir(parents=True, exist_ok=True)
        t_start = time.monotonic()
        n_ticks = 0
        n_stand = 0
        n_walk = 0
        psi_cur = 0.0
        psi_walk: list[float] = []
        last_print = 0.0
        prev_t_pkt: float | None = None

        with out_log.open("w", encoding="utf-8") as f:
            # First line: metadata header (ignored safely by readers expecting obs ticks)
            f.write(json.dumps({
                "meta": True,
                "tool": "microduck-tune",
                "action_scale": eff_scale,
                "home_pos": [round(float(x), 6) for x in eff_home.tolist()],
                "walk_policy": detected_walk_path,
            }) + "\n")

            while not stop:
                if duration_s > 0 and (time.monotonic() - t_start) >= duration_s:
                    break
                try:
                    line = reader.readline(1.0)
                except TimeoutError:
                    continue
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") == 3 and isinstance(msg.get("result"), dict):
                    wp = _extract_walk_policy_path(msg["result"])
                    if wp:
                        detected_walk_path = wp
                        if home_pos is None and policy_onnx is None and Path(wp).is_file():
                            hp = read_onnx_home_pos(wp)
                            if hp is not None:
                                eff_home = hp
                                pstate.home_pos = hp.copy()
                    continue
                if msg.get("method") != "robot.state":
                    continue
                params = msg.get("params")
                if not isinstance(params, dict):
                    continue

                now_rel = time.monotonic() - t_start
                parsed = build_obs_61_from_robot_state(params, pstate, fallback_t_s=now_rel)
                dt_step = 0.02
                if prev_t_pkt is not None and 1e-3 < (parsed.t_s - prev_t_pkt) <= 0.25:
                    dt_step = parsed.t_s - prev_t_pkt
                prev_t_pkt = parsed.t_s

                obs = parsed.obs_61
                psi_cur += float(obs[2]) * dt_step
                upright = (not parsed.picked_up) and (-float(obs[5]) > 0.85)
                cmd_mag = float(np.linalg.norm(obs[48:51]))
                body_mag = float(np.max(np.abs(obs[55:61])))
                if upright and cmd_mag < 0.02 and body_mag < 0.02:
                    n_stand += 1
                elif upright and cmd_mag > 0.05:
                    n_walk += 1
                    psi_walk.append(psi_cur)

                rec: dict[str, Any] = {
                    "t": round(float(parsed.t_s), 4),
                    "policy": parsed.policy or "walk",
                    "picked_up": parsed.picked_up,
                    "obs": [round(float(x), 6) for x in obs.tolist()],
                }
                if parsed.voltage is not None:
                    rec["voltage"] = round(float(parsed.voltage), 3)
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n_ticks += 1

                if not quiet and (time.monotonic() - last_print) >= 0.5:
                    last_print = time.monotonic()
                    if psi_walk:
                        pw = np.asarray(psi_walk, dtype=np.float64)
                        r_bar = float(np.abs(np.mean(np.exp(1j * pw))))
                        yspan = math.degrees(float(np.max(pw) - np.min(pw)))
                    else:
                        r_bar, yspan = 1.0, 0.0
                    mh = (r_bar < 0.65) or (yspan >= 140.0)
                    stand_tag = "OK" if n_stand >= 25 else f"{n_stand}/25"
                    hdg_tag = "READY (Ctrl-C to finish)" if (mh and n_walk >= 150) else "turn 180 deg & walk back"
                    print(
                        f"\r  t={now_rel:4.1f}s | stand={stand_tag:5s} | walk={n_walk/50.0:4.1f}s | "
                        f"yaw_span={yspan:5.1f} deg | R_bar={r_bar:.2f} | {hdg_tag}   ",
                        end="",
                        flush=True,
                    )
        if not quiet:
            print()
    finally:
        with contextlib.suppress(OSError):
            s.close()
        if threading_is_main():
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

    if psi_walk:
        pw = np.asarray(psi_walk, dtype=np.float64)
        r_bar_f = float(np.abs(np.mean(np.exp(1j * pw))))
        yspan_f = math.degrees(float(np.max(pw) - np.min(pw)))
    else:
        r_bar_f, yspan_f = 1.0, 0.0
    return RecordSummary(
        log_path=out_log,
        n_ticks=n_ticks,
        n_stand_ticks=n_stand,
        n_walk_ticks=n_walk,
        yaw_span_deg=round(yspan_f, 1),
        heading_r_bar=round(r_bar_f, 3),
        multi_heading_ok=(r_bar_f < 0.65) or (yspan_f >= 140.0),
        walk_policy_path=detected_walk_path,
        home_pos_used=eff_home,
    )


def threading_is_main() -> bool:
    import threading

    return threading.current_thread() is threading.main_thread()
