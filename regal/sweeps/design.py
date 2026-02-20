from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List
import numpy as np

@dataclass(frozen=True)
class SweepRange:
    start: float
    stop: float
    step: float

    def values(self) -> List[float]:
        if self.step == 0:
            raise ValueError("step must be non-zero")
        # inclusive-ish end: like numpy arange but with endpoint if aligned
        vals = list(np.arange(self.start, self.stop + 1e-9, self.step))
        return [float(v) for v in vals]
