from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any


@dataclass(frozen=True)
class RegalInputs:
    # Core trial setup
    N: int
    accrual_start: datetime
    milestones: List[Tuple[datetime, float]]  # [(date, cumN), ...]

    # Anchors
    out_cutoff: datetime
    out_target: float
    event60_date: datetime
    event60_target: float
    event72_date: datetime
    event72_target: float

    # Scenario knob
    deaths_at_66: float

    # Initial guess (optional)
    x0: Optional[Dict[str, float]] = None

    # Bounds (optional)
    bounds: Optional[Dict[str, Tuple[float, float]]] = None

    # Workbook provenance
    workbook_path: Optional[str] = None

    # HR / delayed-effect parameters
    p_nr: float = 0.0   # fraction non-responders within GPS arm
    tau: float = 6.0    # delay (months)
    theta: float = 0.65 # effect strength / shape


    def to_dict(self) -> Dict[str, Any]:
        def dt(x: datetime) -> str:
            return x.isoformat()

        return {
            "N": self.N,
            "accrual_start": dt(self.accrual_start),
            "milestones": [(dt(d), float(c)) for d, c in self.milestones],
            "out_cutoff": dt(self.out_cutoff),
            "out_target": float(self.out_target),
            "event60_date": dt(self.event60_date),
            "event60_target": float(self.event60_target),
            "event72_date": dt(self.event72_date),
            "event72_target": float(self.event72_target),
            "deaths_at_66": float(self.deaths_at_66),
            "x0": self.x0,
            "p_nr": float(self.p_nr),
            "tau": float(self.tau),
            "theta": float(self.theta),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in (self.bounds or {}).items()} if self.bounds else None,
            "workbook_path": self.workbook_path,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RegalInputs":
        def pdt(x: str) -> datetime:
            return datetime.fromisoformat(x)

        return RegalInputs(
            N=int(d["N"]),
            accrual_start=pdt(d["accrual_start"]),
            milestones=[(pdt(dd), float(cc)) for dd, cc in d["milestones"]],
            out_cutoff=pdt(d["out_cutoff"]),
            out_target=float(d.get("out_target", 66.0)),
            event60_date=pdt(d["event60_date"]),
            event60_target=float(d.get("event60_target", 60.0)),
            event72_date=pdt(d["event72_date"]),
            event72_target=float(d.get("event72_target", 72.0)),
            deaths_at_66=float(d.get("deaths_at_66", 30.0)),
            x0=d.get("x0"),
            bounds={k: (float(v[0]), float(v[1])) for k, v in (d.get("bounds") or {}).items()} if d.get("bounds") else None,
            workbook_path=d.get("workbook_path"),
            p_nr=float(d.get("p_nr", 0.0)),
            tau=float(d.get("tau", 6.0)),
            theta=float(d.get("theta", 0.65)),
        )
