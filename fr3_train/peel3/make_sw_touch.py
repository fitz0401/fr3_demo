"""Switch experiments peel-v3sw (2026-12-25): build sw_touch.npz, the recorded contact touch that E1 injects.

Run once on Leonardo (the operator does not run it); the output is committed next to this file.

    python make_sw_touch.py RETIME_TABLE_V2.npz FORCE_WINDOW.parquet OUT.npz

Source = the peel3 training pipeline's own inputs, so the values have the units and layout the policies were trained
on: tactile = the dataset's tactile_deformation (4 values, as stored in retime_table_v2.npz, checked equal to the
dataset on 2026-12-15); force = the training force table (16 bins x 13 channels per frame) pooled to 4 bins and cut to
the flange wrench, exactly as openpi's force_table.load_force_table(bins=4, channels="wrench") does it, i.e. the
24 values of observation/force (4 bins x fx fy fz mx my mz, oldest bin first).

Each snippet runs from START_REL = 4 frames after the first contact (0.27 s: the first reading that is clearly a
contact, demonstrations' median 1.4 px) to 8 frames before the knife point has risen 10 mm above its contact height
(the lift). Episodes, by a rule fixed before any trial: of the 14 replays of the raised pairs, which no policy was
trained on (held out), keep those whose gel shift stays above 0.5 px in every row of the snippet (12 of 14; episodes 90
and 100 drop below it 1.5 s into the stroke), and take the three with the most rows: 99, 93 and 119 (9.9 / 9.1 / 8.9 s).
"""
import json
import sys

import numpy as np
import pandas as pd

EPISODES = (99, 93, 119)
START_REL = 4
LIFT_MM = 10.0
LIFT_MARGIN = 8
FPS = 15.0
NATIVE_CHANNELS = 13
WRENCH = slice(7, 13)
BINS = 4


def main(table_path: str, force_path: str, out_path: str) -> None:
    table = np.load(table_path)
    native_bins = json.load(open(force_path.rsplit(".", 1)[0] + ".json"))["bins"]
    force = pd.read_parquet(force_path, columns=["episode_index", "frame_index", "force_window"])
    out = {"fps": np.float64(FPS), "episodes": np.array(EPISODES),
           "source": np.array("fitz0401/fr3_peel3_mix replays (held-out raised pairs); see make_sw_touch.py")}
    for episode in EPISODES:
        contact = int(table[f"contact_{episode}"])
        cpz = table[f"cpz_{episode}"].astype(np.float64)
        tactile = table[f"tactile_{episode}"].astype(np.float32)
        rows = force[force.episode_index == episode].sort_values("frame_index")
        assert np.array_equal(rows.frame_index.to_numpy(), np.arange(len(rows))) and len(rows) == len(cpz)
        window = np.stack(rows.force_window.to_numpy()).reshape(len(rows), native_bins, NATIVE_CHANNELS)
        pooled = window.reshape(len(rows), BINS, native_bins // BINS, NATIVE_CHANNELS).mean(axis=2)
        inputs = pooled[:, :, WRENCH].reshape(len(rows), -1).astype(np.float32)
        up = np.flatnonzero(cpz[contact:] > cpz[contact] + LIFT_MM)
        assert len(up), f"episode {episode}: no lift found"
        first, last = contact + START_REL, contact + int(up[0]) - LIFT_MARGIN
        name = f"ep{episode:03d}"
        out[f"tactile_{name}"], out[f"force_{name}"] = tactile[first:last], inputs[first:last]
        out[f"start_rel_{name}"] = np.int64(START_REL)
        out[f"contact_z_mm_{name}"] = np.float64(cpz[contact])
        shift = np.hypot(tactile[first:last, 0], tactile[first:last, 1])
        assert shift.min() > 0.5, f"episode {episode}: the gel leaves contact inside the snippet"
        free = inputs[max(contact - 45, 0):contact - 15].reshape(-1, BINS, 6).mean(axis=(0, 1))
        on = inputs[first:last].reshape(-1, BINS, 6).mean(axis=(0, 1))
        print(f"{name}: rows {last - first} ({(last - first) / FPS:.1f} s), contact at {cpz[contact]:.1f} mm; "
              f"gel shift first row {shift[0]:.2f} px, median {np.median(shift):.2f}, min {shift.min():.2f}, max {shift.max():.2f}; "
              f"F_z free air {free[2]:+.2f} N -> on the lemon {on[2]:+.2f} N")
    np.savez(out_path, **out)
    print("wrote", out_path)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
