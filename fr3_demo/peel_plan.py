"""The collection sheet for the third peeling set: what to set up for each demonstration, and in what order.

One row is one configuration: a height band, a thin shim on top of it, a
lemon size and a place on the tray. The rows are drawn once, before any data
exist, so that what the trained policies are tested on is fixed in advance:

* the low and the high band train, apart from a few rows held out as a test
  at heights the policy has seen;
* the whole middle band is held out: half of it chooses which sensors to
  rely on (validation), the other half is the test at an unseen height;
* training rows sit on a 3 x 3 grid of places; the test rows at seen
  heights sit on the four places between the grid points, so they test a
  new place alone; the middle band has half its rows on grid places (a new
  height alone) and half between them (both new).

The shim and the lemon's size make the height at which the blade meets the
fruit differ from row to row by millimetres within a band. That is what the
cameras and the joints cannot tell and the gel can.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

PLAN_NAME = "peel3_plan.csv"
PLAN_SEED = 20261115
BANDS = ("low", "mid", "high")
# The spacer under the vice for each band, in mm. Edit the CSV if the lab's spacers differ; keep them fixed after.
BAND_MM = {"low": 0.0, "mid": 15.0, "high": 30.0}
SHIMS_MM = (1.0, 2.0, 3.0, 4.0)
LEMONS = ("small", "medium", "large")
# Places for the vice's reference corner, in cm from the centre mark. Training: the 3 x 3 grid; held out: between.
GRID_PITCH_CM = 3.0
TRAIN_CELLS = {
    f"{column}{row}": ((index_c - 1) * GRID_PITCH_CM, (index_r - 1) * GRID_PITCH_CM)
    for index_c, column in enumerate("abc")
    for index_r, row in enumerate("123")
}
HELD_CELLS = {
    name: (x * GRID_PITCH_CM / 2.0, y * GRID_PITCH_CM / 2.0)
    for name, (x, y) in {"p": (-1, -1), "q": (1, -1), "r": (-1, 1), "s": (1, 1)}.items()
}
# How many rows of each kind.
PILOT_PER_BAND = 5  # low and high only; they count as training rows
TRAIN_PER_BAND = 20  # low and high, the pilot rows included
TEST_SEEN_PER_BAND = 4  # low and high
VALIDATION_MID = 12
TEST_MID = 12
# Rows of one band come in runs of about this many, so the spacer is not changed for every demonstration,
# and the bands take turns, so no band belongs to one day or one state of the gel.
BLOCK = 6


@dataclass(frozen=True)
class PlanRow:
    config: int
    stage: str  # pilot | formal
    split: str  # train | validation | test
    band: str
    band_mm: float
    shim_mm: float
    lemon: str
    cell: str
    x_cm: float
    y_cm: float

    def metadata(self) -> dict[str, Any]:
        """What an episode's metadata keeps of its row."""

        return asdict(self)

    def describe(self) -> str:
        """The line the operator sets the scene up from."""

        where = "between the grid points" if self.cell in HELD_CELLS else "a grid point"
        return (
            f"configuration {self.config} ({self.stage}, {self.split}): {self.band} band "
            f"(spacer {self.band_mm:g} mm) + {self.shim_mm:g} mm shim, a {self.lemon} lemon, "
            f"place {self.cell} ({self.x_cm:+g}, {self.y_cm:+g} cm from the centre mark; {where}), vice as always"
        )


def _balanced(values: tuple[Any, ...], count: int, rng: np.random.Generator) -> list[Any]:
    """``count`` draws that use every value as evenly as possible, in random order."""

    out: list[Any] = []
    while len(out) < count:
        out.extend(rng.permutation(len(values)).tolist())
    return [values[index] for index in out[:count]]


def _rows(
    stage: str, split: str, band: str, count: int, cells: dict[str, tuple[float, float]], rng: np.random.Generator
) -> list[dict[str, Any]]:
    names = tuple(cells)
    return [
        {
            "stage": stage,
            "split": split,
            "band": band,
            "band_mm": BAND_MM[band],
            "shim_mm": shim,
            "lemon": lemon,
            "cell": cell,
            "x_cm": cells[cell][0],
            "y_cm": cells[cell][1],
        }
        for shim, lemon, cell in zip(
            _balanced(SHIMS_MM, count, rng), _balanced(LEMONS, count, rng), _balanced(names, count, rng)
        )
    ]


def generate_plan(seed: int = PLAN_SEED) -> list[PlanRow]:
    """Draw the sheet: the pilot first (low band, then high), then the rest in runs of one band."""

    rng = np.random.default_rng(seed)
    ordered: list[dict[str, Any]] = []
    for band in ("low", "high"):
        ordered += _rows("pilot", "train", band, PILOT_PER_BAND, TRAIN_CELLS, rng)
    by_band: dict[str, list[dict[str, Any]]] = {}
    for band in ("low", "high"):
        rows = _rows("formal", "train", band, TRAIN_PER_BAND - PILOT_PER_BAND, TRAIN_CELLS, rng)
        rows += _rows("formal", "test", band, TEST_SEEN_PER_BAND, HELD_CELLS, rng)
        by_band[band] = [rows[index] for index in rng.permutation(len(rows))]
    rows = []
    for split, count in (("validation", VALIDATION_MID), ("test", TEST_MID)):
        rows += _rows("formal", split, "mid", count // 2, TRAIN_CELLS, rng)
        rows += _rows("formal", split, "mid", count - count // 2, HELD_CELLS, rng)
    by_band["mid"] = [rows[index] for index in rng.permutation(len(rows))]
    blocks = {
        band: [list(chunk) for chunk in np.array_split(np.arange(len(rows)), max(1, round(len(rows) / BLOCK)))]
        for band, rows in by_band.items()
    }
    while any(blocks.values()):
        for band in [BANDS[index] for index in rng.permutation(len(BANDS))]:
            if blocks[band]:
                ordered += [by_band[band][index] for index in blocks[band].pop(0)]
    return [PlanRow(config=index + 1, **row) for index, row in enumerate(ordered)]


def write_plan(path: Path, rows: list[PlanRow]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field.name for field in fields(PlanRow)])
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def read_plan(path: Path) -> list[PlanRow]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            PlanRow(
                config=int(row["config"]),
                stage=row["stage"],
                split=row["split"],
                band=row["band"],
                band_mm=float(row["band_mm"]),
                shim_mm=float(row["shim_mm"]),
                lemon=row["lemon"],
                cell=row["cell"],
                x_cm=float(row["x_cm"]),
                y_cm=float(row["y_cm"]),
            )
            for row in csv.DictReader(handle)
        ]
    problems = check_plan(rows)
    if problems:
        raise ValueError(f"{path.name} is not a usable collection sheet: " + "; ".join(problems))
    return rows


def check_plan(rows: list[PlanRow]) -> list[str]:
    """Why a sheet must not be used: the held-out design is what the paper's test rests on."""

    problems = []
    configs = [row.config for row in rows]
    if len(set(configs)) != len(configs):
        problems.append("a configuration number appears twice")
    for row in rows:
        if row.band not in BANDS or row.split not in ("train", "validation", "test"):
            problems.append(f"configuration {row.config} has an unknown band or split")
        elif row.band == "mid" and row.split == "train":
            problems.append(f"configuration {row.config} trains on the middle band, which is held out")
        elif row.split == "validation" and row.band != "mid":
            problems.append(f"configuration {row.config} validates outside the middle band")
        if row.split == "train" and row.cell in HELD_CELLS:
            problems.append(f"configuration {row.config} trains on a held-out place")
        if row.split == "test" and row.band != "mid" and row.cell in TRAIN_CELLS:
            problems.append(f"configuration {row.config} tests a seen height on a training place: nothing is new")
        if row.cell not in TRAIN_CELLS and row.cell not in HELD_CELLS:
            problems.append(f"configuration {row.config} names an unknown place")
    return problems


def next_row(rows: list[PlanRow], done: set[int]) -> PlanRow | None:
    """The first configuration on the sheet with no usable episode yet."""

    return next((row for row in rows if row.config not in done), None)


def tally(rows: list[PlanRow], done: set[int]) -> dict[str, dict[str, int]]:
    """Per split and band: how many configurations there are and how many have a usable episode."""

    out: dict[str, dict[str, int]] = {}
    for row in rows:
        cell = out.setdefault(f"{row.split}/{row.band}", {"planned": 0, "usable": 0})
        cell["planned"] += 1
        cell["usable"] += row.config in done
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Write or show the collection sheet of the third peeling set.")
    parser.add_argument("path", type=Path, help=f"the sheet, e.g. trials/peel_v3/{PLAN_NAME}")
    parser.add_argument("--write", action="store_true", help="draw the sheet and write it (refuses to overwrite)")
    parser.add_argument("--seed", type=int, default=PLAN_SEED)
    args = parser.parse_args()
    if args.write:
        if args.path.exists():
            parser.error(f"{args.path} exists: a sheet is drawn once, before the data")
        args.path.parent.mkdir(parents=True, exist_ok=True)
        write_plan(args.path, generate_plan(args.seed))
    rows = read_plan(args.path)
    for row in rows:
        print(row.describe())
    for key, cell in sorted(tally(rows, set()).items()):
        print(f"{key}: {cell['planned']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
