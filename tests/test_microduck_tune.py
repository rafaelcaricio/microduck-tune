"""Comprehensive unit & end-to-end tests for standalone `microduck-tune` (zero JEPA / PyTorch / onnx deps)."""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from microduck_tune import (
    DEFAULT_HOME_POS,
    SERVOS_14,
    ObsParserState,
    TelemetrySession,
    audit_channels,
    audit_lr_symmetry,
    check_robotd_config,
    cli,
    fit_hardware_trim,
    load_session,
    patch_onnx_home_pos,
    read_onnx_home_pos,
    read_onnx_metadata,
    record_from_robotd,
)
from microduck_tune.protocol import IIR_ALPHA, build_obs_61_from_robot_state

REPO_ROOT = Path(__file__).resolve().parents[2]
VELSTAND_ONNX = REPO_ROOT / "phoebe_adapt" / "mujoco3d" / "upstream_microduck" / "velstand_v10.onnx"
FAST_SYM_ONNX = REPO_ROOT / "jepad" / "models" / "microduck_velstand_jepa_robotd_walk.onnx"


def _ins_mouth(v14: np.ndarray, mouth_val: float = 0.0) -> list[float]:
    return [float(x) for x in v14[:9]] + [mouth_val] + [float(x) for x in v14[9:]]


class TestMicroduckTune(unittest.TestCase):
    def test_v68_protocol_mouth_strip_iir_and_dt_fallback(self) -> None:
        rng = np.random.default_rng(11)
        scale = 0.9
        ps = ObsParserState(action_scale=scale, iir_invert=True)
        q0 = DEFAULT_HOME_POS + rng.uniform(-0.12, 0.12, 14).astype(np.float32)
        dq0 = rng.uniform(-0.6, 0.6, 14).astype(np.float32)
        a0 = rng.uniform(-0.2, 0.2, 14).astype(np.float32)
        y0 = DEFAULT_HOME_POS + a0 * scale

        pkt0 = {
            "t": 1.00,
            "policy": "walk",
            "imu": {"gyro": [0.1, -0.2, 0.3], "gravity": [0.01, -0.02, -0.999]},
            "safety": {"picked_up": False},
            "joints": _ins_mouth(q0, 1.23),
            "velocities": _ins_mouth(dq0, -9.9),
            "targets": _ins_mouth(y0, 0.77),
            "move": {"requested": [0.22, 0.0, 0.0], "applied": [0.22, 0.0, 0.0]},
            "head": [0.1, 0.2, 0.3, 0.0],
            "pose": {"z": -0.01, "roll": 0.02, "pitch": -0.03},
            "power": {"voltage": 7.65},
        }
        p0 = build_obs_61_from_robot_state(pkt0, ps)
        self.assertTrue(np.allclose(p0.obs_61[6:20], q0 - DEFAULT_HOME_POS, atol=1e-5))
        self.assertTrue(np.allclose(p0.obs_61[20:34], dq0, atol=1e-5))
        self.assertAlmostEqual(p0.voltage or 0.0, 7.65, places=3)

        dt_lag = 0.04
        q1 = q0 + dq0 * dt_lag
        a1 = rng.uniform(-0.2, 0.2, 14).astype(np.float32)
        y1 = IIR_ALPHA * (DEFAULT_HOME_POS + a1 * scale) + (1.0 - IIR_ALPHA) * y0
        pkt1 = dict(pkt0, t=1.00 + dt_lag, joints=_ins_mouth(q1), velocities=[], targets=_ins_mouth(y1))
        p1 = build_obs_61_from_robot_state(pkt1, ps)
        self.assertTrue(np.allclose(p1.obs_61[20:34], dq0, atol=1e-4))
        self.assertTrue(np.allclose(p1.obs_61[34:48], a0, atol=1e-5))

    def test_stand_plus_multiheading_unilateral_horn_and_slope_separation(self) -> None:
        """Verify 3-5 s calm stand + 180 deg out-and-back walk on a 6 deg sloped floor with ZERO policy walk prior:
        1) Separates (+2.2 deg roll, -3.0 deg pitch) IMU bias from 6.5 deg floor slope.
        2) Localizes unilateral +10 deg left_knee slip cleanly to left_knee (head === 0.0, right_knee ~ 0).
        3) Emits accurate XL330 homing ticks (-114 ticks for +10 deg slip).
        4) Flags weak left_knee compliance & loose left_hip_roll backlash snap.
        """
        rng = np.random.default_rng(42)
        dt = 0.02
        n_stand = 60
        n_walk = 340
        T = n_stand + n_walk

        wz = np.zeros(T, dtype=np.float32)
        # 180 deg turn between tick 180 and 260
        wz[180:260] = np.pi / (80 * dt)
        psi = np.cumsum(wz * dt)

        true_roll = np.radians(2.2)
        true_pitch = np.radians(-3.0)
        slope_x = np.sin(np.radians(6.0))
        slope_y = np.sin(np.radians(-2.5))

        obs = np.zeros((T, 61), dtype=np.float32)
        obs[:, 2] = wz
        bx = -np.sin(true_pitch) * np.cos(true_roll)
        by = np.sin(true_roll)
        gx = bx + np.cos(psi) * slope_x + np.sin(psi) * slope_y + rng.normal(0.0, 0.003, T)
        gy = by - np.sin(psi) * slope_x + np.cos(psi) * slope_y + rng.normal(0.0, 0.003, T)
        obs[:, 3] = gx
        obs[:, 4] = gy
        obs[:, 5] = -np.sqrt(np.clip(1.0 - gx ** 2 - gy ** 2, 0.1, 1.0))

        # Calm stand ticks 0..59 (cmd=0) + walk ticks 60..399 (cmd=0.22 except during turn)
        obs[n_stand:, 48] = 0.22
        obs[180:260, 48] = 0.0
        obs[:, 50] = wz

        phase = np.sin(2.0 * np.pi * np.arange(T) * dt * 2.2)
        walk_amp = np.where(np.arange(T) >= n_stand, 0.10, 0.002)
        for j in range(5):
            obs[:, 6 + j] = walk_amp * phase + rng.normal(0.0, 0.003, T)
            obs[:, 15 + j] = -walk_amp * phase + rng.normal(0.0, 0.003, T)
            obs[:, 20 + j] = walk_amp * 2.0 * np.cos(2.0 * np.pi * np.arange(T) * dt * 2.2)
            obs[:, 29 + j] = -walk_amp * 2.0 * np.cos(2.0 * np.pi * np.arange(T) * dt * 2.2)
            obs[:, 34 + j] = obs[:, 6 + j] + 0.05 * walk_amp * phase
            obs[:, 43 + j] = obs[:, 15 + j] - 0.05 * walk_amp * phase

        # Inject +10 deg post-encoder slip on left_knee (idx 3) + high compliance + loose left_hip_roll snap (idx 1)
        obs[:, 6 + 3] -= np.radians(10.0)
        obs[:, 34 + 3] -= np.radians(10.0)
        obs[n_stand:, 34 + 3] += 0.18 * phase[n_stand:]
        obs[n_stand:, 20 + 1] += rng.normal(0.0, 0.5, n_walk)

        sess = TelemetrySession(obs=obs, t_s=np.arange(T) * dt, policy=["walk"] * T, picked_up=np.zeros(T, dtype=bool))
        self.assertEqual(audit_channels(sess.obs, "test", verbose=False), [])
        sym = audit_lr_symmetry(sess, verbose=False)
        self.assertEqual(sym["worst_joint"], "knee")

        trim = fit_hardware_trim(sess, verbose=False)
        self.assertEqual(trim["ref_source"], "calm_stand")
        self.assertTrue(trim["multi_heading_ok"])
        self.assertAlmostEqual(trim["imu_bias_rp_deg"][0], 2.2, delta=0.4)
        self.assertAlmostEqual(trim["imu_bias_rp_deg"][1], -3.0, delta=0.4)
        self.assertAlmostEqual(trim["floor_slope_est_deg"], 6.5, delta=0.6)
        self.assertAlmostEqual(trim["delta_q_est_deg"][3], 10.0, delta=1.2)
        self.assertLess(abs(trim["delta_q_est_deg"][12]), 1.5)
        self.assertTrue(all(x == 0.0 for x in trim["delta_q_est_deg"][5:9]))
        self.assertAlmostEqual(trim["xl330_homing_offset_ticks"][3], -114, delta=15)
        self.assertGreater(trim["compliance_L_over_R"]["knee"], 1.4)
        self.assertGreater(trim["backlash_snap_L_over_R"]["hip_roll"], 1.5)

        # Unidirectional walk must refuse IMU bias fit!
        obs_uni = obs.copy()
        obs_uni[:, 2] = 0.0
        obs_uni[:, 50] = 0.0
        obs_uni[:, 3] = bx + slope_x
        obs_uni[:, 4] = by + slope_y
        trim_uni = fit_hardware_trim(
            TelemetrySession(obs=obs_uni, t_s=np.arange(T) * dt, policy=["walk"] * T),
            verbose=False,
        )
        self.assertFalse(trim_uni["multi_heading_ok"])
        self.assertEqual(trim_uni["imu_bias_rp_deg"], [0.0, 0.0])

        # Brand-new clean duck must yield exact 0.00 deg trim across all 14 joints!
        obs_clean = obs.copy()
        obs_clean[:, 3] = 0.0
        obs_clean[:, 4] = 0.0
        obs_clean[:, 5] = -1.0
        obs_clean[:, 6 + 3] += np.radians(10.0)
        obs_clean[:, 34 + 3] += np.radians(10.0)
        trim_clean = fit_hardware_trim(
            TelemetrySession(obs=obs_clean, t_s=np.arange(T) * dt, policy=["walk"] * T),
            verbose=False,
        )
        self.assertTrue(all(x == 0.0 for x in trim_clean["delta_q_est_deg"]))
        self.assertEqual(trim_clean["imu_bias_rp_deg"], [0.0, 0.0])

    def test_pure_python_onnx_metadata_patch_preserves_graph_bitexact(self) -> None:
        """Patch real `velstand_v10.onnx` and `fast_sym_v26` using ZERO `onnx` package; verify with ORT if present."""
        targets = [p for p in (VELSTAND_ONNX, FAST_SYM_ONNX) if p.is_file()]
        if not targets:
            self.skipTest("No reference Microduck ONNX files found in workspace")

        cal_home = DEFAULT_HOME_POS.copy()
        cal_home[3] -= np.radians(8.5)  # left_knee trim
        trim = {
            "calibrated_home_pos": cal_home.tolist(),
            "delta_q_est_rad": [0.0, 0.0, 0.0, float(np.radians(8.5))] + [0.0] * 10,
            "imu_bias_rp_rad": [0.01, -0.02],
            "multi_heading_ok": True,
        }

        for src in targets:
            orig_meta = read_onnx_metadata(src)
            orig_hp = read_onnx_home_pos(src)
            self.assertIsNotNone(orig_hp)
            self.assertEqual(len(orig_hp), 14)

            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / (src.stem + "_tuned.onnx")
                new_meta = patch_onnx_home_pos(src, dst, trim)
                self.assertEqual(new_meta.get("joint_names"), orig_meta.get("joint_names"))
                new_hp = read_onnx_home_pos(dst)
                self.assertIsNotNone(new_hp)
                self.assertTrue(np.allclose(new_hp, cal_home, atol=1e-5))
                self.assertEqual(new_meta.get("microduck_tune_multi_heading"), "1")

                # If onnxruntime is installed in this environment, verify exact bit-for-bit forward equivalence!
                try:
                    import onnxruntime as ort
                except ImportError:
                    continue
                s0 = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
                s1 = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
                self.assertEqual(
                    s1.get_modelmeta().custom_metadata_map["default_joint_pos"],
                    new_meta["default_joint_pos"],
                )
                feed = {}
                for inp in s0.get_inputs():
                    shp = [1 if not isinstance(d, int) or d <= 0 else d for d in inp.shape]
                    feed[inp.name] = np.zeros(shp, dtype=np.float32)
                o0 = s0.run(None, feed)
                o1 = s1.run(None, feed)
                for a, b in zip(o0, o1, strict=True):
                    self.assertTrue(np.array_equal(a, b), f"Graph weights changed when patching {src.name}!")

    def test_live_mock_robotd_socket_readonly_record_and_cli_run(self) -> None:
        """End-to-end mock `/run/robotd.sock` test: verifies 100% read-only client + CLI `run` + `analyze` + `patch`."""
        received_methods: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            sock_path = os.path.join(td, "robotd.sock")
            log_path = Path(td) / "walk.jsonl"
            trim_path = Path(td) / "trim.json"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            srv.listen(1)

            def server_fn() -> None:
                conn, _ = srv.accept()
                conn.settimeout(2.0)
                rf = conn.makefile("r", encoding="utf-8", buffering=1)
                for _ in range(3):
                    line = rf.readline()
                    if not line:
                        break
                    req = json.loads(line)
                    received_methods.append(req.get("method", ""))
                    if req.get("method") == "hello":
                        res = {"api_version": 68}
                    elif req.get("method") == "robot.subscribe":
                        res = {"ok": True, "walk": str(VELSTAND_ONNX) if VELSTAND_ONNX.is_file() else ""}
                    else:
                        res = {"slots": [{"slot": "walk", "path": str(VELSTAND_ONNX) if VELSTAND_ONNX.is_file() else ""}]}
                    conn.sendall((json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": res}) + "\n").encode())

                # Stream 35 stand ticks + 100 out-and-back walk ticks with +9 deg left_knee horn slip
                slip_rad = float(np.radians(9.0))
                for i in range(135):
                    is_stand = i < 35
                    is_turn = 70 <= i < 100
                    wz = float(np.pi / (30 * 0.02)) if is_turn else 0.0
                    vx = 0.0 if (is_stand or is_turn) else 0.22
                    q14 = DEFAULT_HOME_POS.copy()
                    q14[3] -= slip_rad
                    st = {
                        "jsonrpc": "2.0",
                        "method": "robot.state",
                        "params": {
                            "t": i * 0.02,
                            "policy": "walk",
                            "imu": {"gyro": [0.0, 0.0, wz], "gravity": [0.0, 0.0, -1.0]},
                            "safety": {"picked_up": False},
                            "joints": _ins_mouth(q14),
                            "velocities": _ins_mouth(np.zeros(14, dtype=np.float32)),
                            "targets": _ins_mouth(q14),
                            "move": {"requested": [vx, 0.0, wz], "applied": [vx, 0.0, wz]},
                        },
                    }
                    conn.sendall((json.dumps(st) + "\n").encode())
                    time.sleep(0.002)
                conn.close()
                srv.close()

            th = threading.Thread(target=server_fn, daemon=True)
            th.start()
            summary = record_from_robotd(out_log=log_path, sock_path=sock_path, duration_s=5.0, quiet=True)
            th.join(timeout=3.0)

            self.assertNotIn("robot.move", received_methods, "microduck-tune MUST be 100% read-only!")
            self.assertEqual(summary.n_ticks, 135)
            self.assertGreaterEqual(summary.n_stand_ticks, 30)
            self.assertTrue(summary.multi_heading_ok)

            # Verify CLI analyze + patch + inspect end-to-end
            out_onnx = Path(td) / "tuned.onnx"
            argv = ["analyze", str(log_path), "--out-trim", str(trim_path)]
            if VELSTAND_ONNX.is_file():
                argv += ["--patch-onnx", str(VELSTAND_ONNX), "--out-onnx", str(out_onnx)]
            with self.assertRaises(SystemExit) as cm:
                cli.main(argv)
            self.assertEqual(cm.exception.code, 0)
            saved_trim = json.loads(trim_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved_trim["delta_q_est_deg"][3], 9.0, delta=1.2)
            self.assertEqual(saved_trim["delta_q_est_deg"][5:9], [0.0, 0.0, 0.0, 0.0])
            # Pure static horn slip must NOT false-trigger weak-servo compliance alarm!
            self.assertAlmostEqual(saved_trim["compliance_L_over_R"]["knee"], 1.0, delta=0.05)
            if VELSTAND_ONNX.is_file():
                self.assertTrue(out_onnx.is_file())
                with self.assertRaises(SystemExit) as cm2:
                    cli.main(["inspect", str(out_onnx)])
                self.assertEqual(cm2.exception.code, 0)

    def test_jepad_shadow_jsonl_compatibility_and_toml_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # jepad shadow logs have `z_c` / `s_raw` / `warm` fields and no meta header
            log_p = Path(td) / "jepad_shadow.jsonl"
            with log_p.open("w", encoding="utf-8") as f:
                for t in range(80):
                    obs = np.zeros(61, dtype=np.float32)
                    obs[5] = -1.0
                    obs[48] = 0.22
                    f.write(json.dumps({
                        "t": t * 0.02, "policy": "walk", "warm": t >= 20, "picked_up": False,
                        "obs": obs.tolist(), "z_c": [0.0] * 34, "s_raw": 0.05, "s_ratio": 0.4,
                    }) + "\n")
                f.write("{corrupt_trailing_line\n")
            sess = load_session(log_p)
            self.assertEqual(sess.obs.shape, (80, 61))
            trim = fit_hardware_trim(sess, verbose=False)
            self.assertEqual(len(trim["calibrated_home_pos"]), 14)

            toml_p = Path(td) / "robotd.toml"
            toml_p.write_text("[policy]\naction_scale = 0.9\nvoltage_adapt = true\n", encoding="utf-8")
            c2 = check_robotd_config(toml_paths=(toml_p,), battery_cells="2s")
            self.assertTrue(c2["found"] and not c2["warnings"])
            c3 = check_robotd_config(toml_paths=(toml_p,), battery_cells="3s")
            self.assertEqual(len(c3["warnings"]), 2)


if __name__ == "__main__":
    unittest.main()
