"""A small common interface for validated measurements.

The point is to compare measurements across domains without silently
combining them into a composite score.  A :class:`Measurement` records its
domain, value, units, method, sample size, uncertainty, and validation status.
A :class:`MeasurementSet` can display a table and a descriptive correlation
matrix, but it does not weight or aggregate measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Measurement:
    name: str
    domain: str
    value: float
    units: str = ""
    method: str = ""
    n_samples: int | None = None
    uncertainty: float | None = None
    validated: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("measurement name must be non-empty")
        if not self.domain:
            raise ValueError("measurement domain must be non-empty")
        if not np.isfinite(self.value):
            raise ValueError("measurement value must be finite")


@dataclass
class MeasurementSet:
    measurements: list[Measurement] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.measurements)

    def __iter__(self):
        return iter(self.measurements)

    def add(self, measurement: Measurement) -> "MeasurementSet":
        if any(m.name == measurement.name for m in self.measurements):
            raise ValueError(f"duplicate measurement name: {measurement.name}")
        self.measurements.append(measurement)
        return self

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "name": m.name,
                    "domain": m.domain,
                    "value": m.value,
                    "units": m.units,
                    "method": m.method,
                    "n_samples": m.n_samples,
                    "uncertainty": m.uncertainty,
                    "validated": m.validated,
                    "notes": m.notes,
                }
                for m in self.measurements
            ]
        )

    def values(self) -> np.ndarray:
        return np.array([m.value for m in self.measurements], dtype=float)

    def correlation_matrix(self) -> pd.DataFrame:
        """Descriptive correlation across measurements; not a composite score."""

        if len(self.measurements) < 2:
            return pd.DataFrame()
        values = self.values()
        if np.unique(values).size < 2:
            return pd.DataFrame(np.eye(len(values)), index=self.names(), columns=self.names())
        corr = np.corrcoef(values)
        return pd.DataFrame(corr, index=self.names(), columns=self.names())

    def names(self) -> list[str]:
        return [m.name for m in self.measurements]