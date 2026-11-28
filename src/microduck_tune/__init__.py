"""microduck-tune — Standalone hardware calibration, trim fitting & diagnostics for any Microduck."""
from __future__ import annotations

from .onnx_meta import (
    patch_onnx_home_pos,
    patch_onnx_metadata,
    read_onnx_home_pos,
    read_onnx_metadata,
)
from .protocol import (
    API_VERSION,
    DEFAULT_HOME_POS,
    DEFAULT_SOCK,
    SERVOS_14,
    ObsParserState,
    check_robotd_config,
    record_from_robotd,
)
from .tuner import (
    TelemetrySession,
    audit_channels,
    audit_lr_symmetry,
    fit_hardware_trim,
    load_session,
)

__version__ = "0.1.0"

__all__ = [
    "API_VERSION",
    "DEFAULT_HOME_POS",
    "DEFAULT_SOCK",
    "SERVOS_14",
    "ObsParserState",
    "TelemetrySession",
    "audit_channels",
    "audit_lr_symmetry",
    "check_robotd_config",
    "fit_hardware_trim",
    "load_session",
    "patch_onnx_home_pos",
    "patch_onnx_metadata",
    "read_onnx_home_pos",
    "read_onnx_metadata",
    "record_from_robotd",
    "__version__",
]
