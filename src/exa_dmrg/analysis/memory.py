# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The memory report of a run (COMPOP_MEM_REPORT) and the check of its predictions.

    from exa_dmrg.analysis.memory import read_memory_report, prediction_gate

A report holds one JSON object per line, ``{"run", "sweep", "dir", "bond", "phase", "space", "tag",
"predicted", "measured", "kind"}`` in bytes. ``kind`` says what the predicted figure promises:
``exact`` (the bytes the engine allocates), ``bound`` (at least them), ``cap`` (a budget the bytes
stay within, whatever the operators' structure makes of it) or ``total`` (a phase's sum).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

MiB = 1 << 20


def read_memory_report(path: str) -> list[dict]:
    """The records of one report file.

    Args:
        path: the report file.

    Returns:
        One dict per line.
    """
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class GateResult:
    """What a prediction gate found: the checked records per class and the failures."""

    checked: dict[str, int] = field(default_factory=dict)
    # largest predicted/measured per class
    worst: dict[str, float] = field(default_factory=dict)
    # smallest predicted/measured per class
    least: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def note(self, cls: str, ratio: float) -> None:
        """Counts one checked record of class `cls` with its predicted/measured ratio."""
        self.checked[cls] = self.checked.get(cls, 0) + 1
        self.worst[cls] = max(self.worst.get(cls, ratio), ratio)
        self.least[cls] = min(self.least.get(cls, ratio), ratio)


def _where(r: dict) -> str:
    return f"sweep {r['sweep']} {r['dir']} b={r['bond']} {r['phase']} {r['space']}/{r['tag']}"


def prediction_gate(
    records: list[dict],
    bound_factor: float = 1.5,
    host_factor: float = 2.0,
    floor: int = MiB,
) -> GateResult:
    """Checks the predicted figures of a report against the measured ones.

    Exact sets must equal the measurement; bounds must be at least the measurement and at most
    ``bound_factor`` times it; caps and a phase's predicted total must be at least the measurement;
    host and disk figures must lie within ``host_factor`` of the measurement either way. Figures
    below ``floor`` bytes on both sides are not checked.

    Args:
        records: the records of one report file (``read_memory_report``).
        bound_factor: how far above the measurement a bound may lie.
        host_factor: the factor host and disk predictions must meet.
        floor: bytes below which a pair of figures is not checked.

    Returns:
        The number of records checked per class, the extreme ratios and every failure.
    """
    g = GateResult()
    for r in records:
        pred, meas = r.get("predicted"), r.get("measured")
        if pred is None or meas is None or max(pred, meas) < floor:
            continue
        kind = r.get("kind", "")
        space = r["space"]
        ratio = pred / meas if meas else float("inf")
        if space in ("host", "disk"):
            cls = space
            ok = meas > 0 and 1.0 / host_factor <= ratio <= host_factor
        elif kind == "exact":
            cls = "exact"
            ok = pred == meas
        elif kind == "bound":
            cls = "bound"
            ok = meas <= pred <= bound_factor * meas
        elif kind in ("cap", "total"):
            cls = kind
            ok = pred >= meas
        else:
            continue
        g.note(cls, ratio)
        if not ok:
            g.failures.append(
                f"{cls}: {_where(r)} predicted {pred} measured {meas} ({ratio:.3f})"
            )
    return g
