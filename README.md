# `microduck-tune`

**Standalone, zero-exploration hardware tuning, spline-horn trim, IMU bias separation, and servo health diagnostics for ANY Microduck robot.**

Works with **any** walking policy — Pollen Robotics' official upstream `velstand_v10.onnx`, adaptive JEPA walkers, or your own custom policy — with **zero JEPA, zero PyTorch, zero ONNX Runtime, and zero `onnx`/`protobuf` packages required**.

Only one dependency: **`numpy`** (`< 15 MB` RAM, installs in seconds on **Radxa Zero 3W**, **Radxa Cubie A7Z**, **Orange Pi 3W**, or a laptop).

---

## What It Solves on Real Microduck Hardware

Over weeks of walking, bumps, and repairs, real 3D-printed Microducks drift away from the ideal CAD model:
- **Slipped spline horns / warped hip brackets** (`±3°..12°`) make the robot pull strongly to one side or stand crooked.
- **Tilted IMU mounts** look identical to a sloped floor unless you separate them mathematically.
- **Overheating / weakening XL330 servos** show up as asymmetric compliance (`left` vs `right` tracking lag).
- **Loose bracket screws / worn plastic gears** show up as asymmetric velocity-snap spikes at touchdown.

`microduck-tune` connects **100% read-only** to `/run/robotd.sock` (API v68) while you walk your Microduck normally for ~30–45 seconds, and tells you **exactly** what drifted — and optionally writes a drop-in calibrated `.onnx` policy (`default_joint_pos` patched cleanly, every graph weight untouched).

---

## Quick Start (60 Seconds on the Robot)

### 1. Install

```bash
cd microduck-tune
pip install -e .
```

### 2. Run the 1-Command Guided Calibration Walk

Place the duck on any reasonably flat room floor (even slightly sloped — the multi-heading math separates floor slope from IMU mount bias automatically!):

```bash
microduck-tune run \
  --patch-onnx /path/to/your/walk.onnx \
  --out-trim /tmp/my_duck_trim.json
```

Follow the live terminal prompt:
1. **Stand calmly for 3–5 seconds** (`stand=OK` — anchors exact zero pose for single-leg horn localization on any policy).
2. **Walk straight 2–3 meters**, **turn 180°**, and **walk back** (`multi_heading=READY`).
3. Press **`Ctrl-C`** (or let the 45 s timer finish).

### 3. Read the Diagnostics & Load the Tuned Policy (Optional)

You immediately get:
- **Per-joint slipped horn trims** in degrees **and** Dynamixel XL330 `Homing Offset` ticks (`4096 ticks / 360°`) — so you can either re-seat the physical horn / update EEPROM, or apply the software trim.
- **Exact IMU pitch/roll mount bias** separated from room floor slope (`4×4` harmonic heading decomposition).
- **Per-leg actuator compliance (`L/R`)** (flags weak/overheating XL330 servos) and **impact snap ratio (`L/R`)** (flags loose bracket screws / backlash).
- **A ready-to-load `<walk>_tuned.onnx`** (with `default_joint_pos` updated via pure-Python protobuf patching — zero `onnx` package needed):

```bash
# Load strictly while parked upright at calm stand:
robotctl policy load walk /path/to/your/walk_tuned.onnx

# Revert instantly at any time:
robotctl policy load walk /path/to/your/walk.onnx
```

---

## All CLI Commands

| Command | Description |
|---|---|
| `microduck-tune run` | Guided read-only recording from `/run/robotd.sock` + full diagnostics + optional ONNX patch |
| `microduck-tune record --out walk.jsonl` | Record clean read-only 50 Hz telemetry from `/run/robotd.sock` (no JEPA needed) |
| `microduck-tune analyze walk.jsonl` | Analyze any `microduck-tune` or `jepad --mode shadow` `.jsonl` log offline |
| `microduck-tune patch --trim trim.json --onnx walk.onnx` | Apply a saved `trim.json` to any Microduck walk ONNX (`velstand_v10`, custom, or JEPA) |
| `microduck-tune inspect walk.onnx` | Inspect `joint_names`, `default_joint_pos`, `action_scale`, and applied trim metadata |

---

## Safety & Mathematical Guarantees

1. **100% Read-Only on `/run/robotd.sock`:** Never sends `robot.move` or exploratory motor noise — zero risk of exploratory falls or stripped XL330 gears.
2. **Slope-Immune Multi-Heading Separation:** Integrates `gyro_z` to solve `g_xy(t) = b_imu + R_2(-psi(t)) s_floor`. Refuses to leak floor slope into IMU/sagittal trims if the recording is unidirectional (`yaw_span < 140°` and `R_bar >= 0.65`).
3. **Observable-Subspace Projection:** Head/neck joints `[5:9]` stay strictly `0.000`, unobservable `hip_yaw` pigeon-toe is heavily shrunk, trims below `1.2°` deadband snap to `0.00°` (zero false drift on a clean factory duck), and all outputs are hard-clamped to `±15°` (horns) and `±8°` (IMU).
4. **Bit-Exact ONNX Weights:** The built-in pure-Python protobuf patcher touches only `ModelProto.metadata_props` (`field 14`) and verifies the written file immediately.

---

## License

MIT — see [LICENSE](LICENSE).
