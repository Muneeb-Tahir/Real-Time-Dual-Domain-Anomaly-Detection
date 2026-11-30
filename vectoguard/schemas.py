"""
VectoGuard-PK Runtime Input Validation Schemas using Pydantic v2 (Phase 5.3).

Validates incoming industrial sensor vibration packets and cloud microservice telemetry packets
for dtype, finiteness, minimum length, positive sampling rate, and physical units (`g` vs `m/s^2`).
"""
from __future__ import annotations

from typing import Any, Literal, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SensorPacketSchema(BaseModel):
    """Strict runtime schema for industrial vibration sensor packets."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_id: str = Field(..., min_length=1, max_length=256)
    timestamp: float = Field(..., description="Unix epoch or logical monotonic timestamp in seconds.")
    values: Any = Field(..., description="1-D numeric vibration waveform (length >= 256, strictly finite).")
    sample_rate: float = Field(default=48000.0, gt=0.0, le=1_000_000.0)
    physical_unit: Literal["g", "m/s^2", "m/s2"] = Field(default="g")
    f_shaft: Optional[float] = Field(default=None, gt=0.0, le=5000.0)
    ch2_values: Optional[Any] = Field(default=None)
    min_length: int = Field(default=256, ge=16)

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp_finite(cls, v: float) -> float:
        vf = float(v)
        if not np.isfinite(vf):
            raise ValueError("timestamp must be finite")
        return vf

    @field_validator("values")
    @classmethod
    def _validate_waveform(cls, v: Any) -> np.ndarray:
        if v is None:
            raise ValueError("values waveform cannot be None")
        try:
            arr = np.asarray(v, dtype=np.float64)
        except Exception as exc:
            raise ValueError(f"values must be convertible to numeric float64 array: {exc}") from exc
        if arr.ndim != 1:
            arr = arr.ravel()
        if arr.size < 256:
            raise ValueError(f"waveform length {arr.size} is below minimum 256 samples")
        if not np.all(np.isfinite(arr)):
            raise ValueError("waveform contains NaN or Inf values")
        return arr

    @field_validator("ch2_values")
    @classmethod
    def _validate_ch2_waveform(cls, v: Any) -> Optional[np.ndarray]:
        if v is None:
            return None
        try:
            arr = np.asarray(v, dtype=np.float64)
        except Exception as exc:
            raise ValueError(f"ch2_values must be convertible to numeric float64 array: {exc}") from exc
        if arr.ndim != 1:
            arr = arr.ravel()
        if arr.size < 256:
            raise ValueError(f"ch2_values length {arr.size} is below minimum 256 samples")
        if not np.all(np.isfinite(arr)):
            raise ValueError("ch2_values contains NaN or Inf values")
        return arr

    @model_validator(mode="after")
    def _validate_min_len_and_nyquist(self) -> "SensorPacketSchema":
        if self.values.size < self.min_length:
            raise ValueError(f"waveform length {self.values.size} < min_length {self.min_length}")
        if self.f_shaft is not None and self.f_shaft >= 0.5 * self.sample_rate:
            raise ValueError(
                f"f_shaft ({self.f_shaft} Hz) must be below Nyquist ({0.5 * self.sample_rate} Hz)"
            )
        return self

    def values_in_g(self) -> np.ndarray:
        """Return waveform normalized to gravitational units `g` (converting `m/s^2` via /9.80665)."""
        if self.physical_unit in ("m/s^2", "m/s2"):
            return self.values / 9.80665
        return self.values


class CloudPacketSchema(BaseModel):
    """Strict runtime schema for cloud microservice telemetry packets."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    source_id: str = Field(..., min_length=1, max_length=256)
    timestamp: float = Field(..., description="Unix epoch or logical timestamp in seconds.")
    values: Any = Field(..., description="Telemetry DataFrame, Series, or 1D/2D numeric array.")
    inject_time: Optional[int] = Field(default=None, ge=0)
    min_finite_fraction: float = Field(default=0.50, gt=0.0, le=1.0)

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp_finite(cls, v: float) -> float:
        vf = float(v)
        if not np.isfinite(vf):
            raise ValueError("timestamp must be finite")
        return vf

    @model_validator(mode="after")
    def _validate_telemetry_payload(self) -> "CloudPacketSchema":
        v = self.values
        if v is None:
            raise ValueError("cloud telemetry payload cannot be None")
        if isinstance(v, pd.DataFrame):
            if v.empty:
                raise ValueError("cloud telemetry DataFrame is empty")
            num = v.select_dtypes(include=[np.number]).values.astype(np.float64, copy=False)
        elif isinstance(v, pd.Series):
            if v.empty:
                raise ValueError("cloud telemetry Series is empty")
            num = pd.to_numeric(v, errors="coerce").values.astype(np.float64, copy=False)
        else:
            try:
                num = np.asarray(v, dtype=np.float64)
            except Exception as exc:
                raise ValueError(f"cloud telemetry payload is not numeric: {exc}") from exc

        if num.size == 0:
            raise ValueError("cloud telemetry contains zero numeric features")
        finite_mask = np.isfinite(num)
        finite_frac = float(np.mean(finite_mask))
        if finite_frac < self.min_finite_fraction:
            raise ValueError(
                f"cloud telemetry finite fraction {finite_frac:.2f} < minimum {self.min_finite_fraction:.2f}"
            )
        if np.all(np.abs(num[finite_mask]) < 1e-12):
            raise ValueError("cloud telemetry is 100% constant zero (dead collector)")
        return self


def validate_sensor_packet(packet: Any) -> SensorPacketSchema:
    """Validate a VectoGuard `DataPacket` against `SensorPacketSchema`."""
    meta = getattr(packet, "metadata", {}) or {}
    return SensorPacketSchema(
        source_id=str(getattr(packet, "source_id", "")),
        timestamp=float(getattr(packet, "timestamp", 0.0)),
        values=getattr(packet, "values", None),
        sample_rate=float(meta.get("sample_rate", 48000.0)),
        physical_unit=str(meta.get("physical_unit", meta.get("accel_unit", "g"))),
        f_shaft=float(meta["f_shaft"]) if meta.get("f_shaft") is not None else None,
        ch2_values=meta.get("ch2_values", None),
    )


def validate_cloud_packet(packet: Any) -> CloudPacketSchema:
    """Validate a VectoGuard `DataPacket` against `CloudPacketSchema`."""
    meta = getattr(packet, "metadata", {}) or {}
    return CloudPacketSchema(
        source_id=str(getattr(packet, "source_id", "")),
        timestamp=float(getattr(packet, "timestamp", 0.0)),
        values=getattr(packet, "values", None),
        inject_time=int(meta["inject_time"]) if meta.get("inject_time") is not None else None,
    )
