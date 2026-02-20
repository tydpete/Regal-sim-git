from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple

@dataclass(frozen=True)
class Anchors:
    out_cutoff: datetime
    event60_date: datetime
    event72_date: datetime

    def as_list(self) -> List[datetime]:
        return [self.out_cutoff, self.event60_date, self.event72_date]
