"""Fixed exposure and white balance for the three WAM cameras (USER 2026-12-14: 固定曝光 for every real recording).

Why: all three colour sensors ran auto exposure and auto white balance in every snapshot so far (intrinsics.json exposure_at_start
auto = 1), so the same board came out at a different grey in every frame, and the twin cannot follow a camera that re-meters each frame.
How: `lock` lets each camera meter the scene once under the recording light (curtains closed, ceiling lights on), then switches it to
manual exposure / gain / white balance that give the same picture, and stores them in camera_lock.json; every later recording applies
that file (`apply`), so the picture no longer changes with what is in view.

Units: the colour sensors' exposure option counts 0.1 ms (range 1-10000, default 166 = 16.6 ms; read from the cameras on 12-09 / 12-13).
Exposure is a whole number of 10 ms when the frame period allows it: ceiling lights on 50 Hz mains flicker at 100 Hz, and an exposure of
whole 10 ms periods sees the same light in every frame. It is capped at 30 ms (motion blur) and at the frame period; the gain then makes
the mean grey equal to what auto exposure gave (bisection, gain is monotonic). White balance: the camera's own value when the frame
metadata reports it, else a search over the option's range for the value whose mean R/G and B/G match the auto-white-balance picture.
A camera is reported OK when the locked picture's mean grey is within 5 % of the auto picture's and R/G, B/G within 5 %."""
import json, math, time
import numpy as np

UNIT_MS = 0.1
FLICKER_MS = 10.0
CAP_MS = 30.0
SETTLE_S = 5.0
TOL = 0.05


def stats(imgs):
    """median over frames of the mean grey and mean R, G, B; coefficient of variation of the per-frame mean grey (flicker)"""
    m = np.array([[float(i.mean())] + [float(i[..., c].mean()) for c in range(3)] for i in imgs])
    med = np.median(m, 0); cv = float(m[:, 0].std() / max(m[:, 0].mean(), 1e-6))
    return dict(grey=float(med[0]), rgb=[float(x) for x in med[1:]], flicker_cv=round(cv, 4))


def ratios(s):
    r, g, b = s["rgb"]; g = max(g, 1e-6); return r / g, b / g


def choose_exposure_ms(ae_ms, fps):
    """whole 10 ms periods, at least 10 ms, at most min(30 ms, frame period); the auto value rounded when it is known"""
    hi = max(FLICKER_MS, min(CAP_MS, math.floor(1000.0 / fps / FLICKER_MS) * FLICKER_MS))
    if ae_ms is None or ae_ms <= 0: return FLICKER_MS
    return float(min(hi, max(FLICKER_MS, round(ae_ms / FLICKER_MS) * FLICKER_MS)))


def _set(rs, sensor, opt, v):
    sensor.set_option(opt, float(v)); return float(sensor.get_option(opt))


def lock_camera(rs, sensor, grab, fps, log=print):
    """sensor: the colour sensor; grab(n) -> (list of n RGB frames taken after the last option change, list of their metadata dicts).
    Returns the lock entry (dict); leaves the sensor in the locked manual state."""
    O = rs.option
    if sensor.supports(O.auto_exposure_priority): sensor.set_option(O.auto_exposure_priority, 0.0)
    sensor.set_option(O.enable_auto_exposure, 1.0)
    if sensor.supports(O.enable_auto_white_balance): sensor.set_option(O.enable_auto_white_balance, 1.0)
    time.sleep(SETTLE_S); imgs, meta = grab(12); ae = stats(imgs)
    md = {k: float(np.median([m[k] for m in meta])) for k in ("actual_exposure", "gain_level", "white_balance") if meta and all(k in m for m in meta)}
    ae_ms = md["actual_exposure"] * UNIT_MS if "actual_exposure" in md else None      # same 0.1 ms units as the option (checked by the grey match below)
    log(f"    auto: mean grey {ae['grey']:.1f}, R/G {ratios(ae)[0]:.3f}, B/G {ratios(ae)[1]:.3f}, flicker {ae['flicker_cv']:.3f}; metadata {md or 'none'}")
    sensor.set_option(O.enable_auto_exposure, 0.0)
    if sensor.supports(O.enable_auto_white_balance): sensor.set_option(O.enable_auto_white_balance, 0.0)
    e_ms = choose_exposure_ms(ae_ms, fps); e_set = _set(rs, sensor, O.exposure, round(e_ms / UNIT_MS))
    gr = sensor.get_option_range(O.gain); g0 = md.get("gain_level", gr.default)
    _set(rs, sensor, O.gain, min(max(g0, gr.min), gr.max))
    # white balance first (it moves the mean grey a little), then gain
    wb = None
    if sensor.supports(O.white_balance):
        wr = sensor.get_option_range(O.white_balance); want = np.log(ratios(ae))
        def wb_err(v):
            _set(rs, sensor, O.white_balance, v); s = stats(grab(4)[0]); return float(np.abs(np.log(ratios(s)) - want).sum())
        if "white_balance" in md:
            wb = float(min(max(md["white_balance"], wr.min), wr.max))
        else:
            step = max(wr.step, 1.0); coarse = np.arange(wr.min, wr.max + 1e-6, max(step, 500.0)); errs = [wb_err(v) for v in coarse]
            c = coarse[int(np.argmin(errs))]; fine = np.arange(max(wr.min, c - 400), min(wr.max, c + 400) + 1e-6, max(step, 100.0))
            ferr = [wb_err(v) for v in fine]; wb = float(fine[int(np.argmin(ferr))])
        wb = _set(rs, sensor, O.white_balance, wb)
    # gain: bisection on the mean grey; raise the exposure by 10 ms while the frame period allows and the top gain is still too dark
    def grey_at(g):
        _set(rs, sensor, O.gain, g); return stats(grab(4)[0])["grey"]
    lo, hi = gr.min, gr.max; direction = 0                       # exposure moves one way only (no back and forth)
    while True:
        if direction >= 0 and grey_at(hi) < ae["grey"] * (1 - TOL) and e_ms + FLICKER_MS <= min(CAP_MS, 1000.0 / fps):
            direction = 1; e_ms += FLICKER_MS; e_set = _set(rs, sensor, O.exposure, round(e_ms / UNIT_MS)); log(f"    top gain too dark -> exposure {e_ms:.0f} ms"); continue
        if direction <= 0 and grey_at(lo) > ae["grey"] * (1 + TOL) and e_ms > FLICKER_MS:
            direction = -1; e_ms -= FLICKER_MS; e_set = _set(rs, sensor, O.exposure, round(e_ms / UNIT_MS)); log(f"    lowest gain too bright -> exposure {e_ms:.0f} ms"); continue
        break
    for _ in range(8):
        mid = (lo + hi) / 2; (lo, hi) = (mid, hi) if grey_at(mid) < ae["grey"] else (lo, mid)
    g = _set(rs, sensor, O.gain, round((lo + hi) / 2))
    lk = stats(grab(12)[0]); rg = [lk["grey"] / max(ae["grey"], 1e-6)] + [a / max(b, 1e-6) for a, b in zip(ratios(lk), ratios(ae))]
    ok = all(abs(x - 1) <= TOL for x in rg)
    entry = dict(exposure_option=e_set, exposure_ms=round(e_set * UNIT_MS, 2), gain=g, white_balance=wb, auto=ae, locked=lk, metadata_at_auto=md,
                 grey_ratio=round(rg[0], 3), rg_ratio=round(rg[1], 3), bg_ratio=round(rg[2], 3), ok=bool(ok))
    log(f"    locked: exposure {entry['exposure_ms']} ms, gain {g:g}, white balance {wb}; grey {lk['grey']:.1f} ({rg[0]:.3f} x auto), R/G x {rg[1]:.3f}, "
        f"B/G x {rg[2]:.3f}, flicker {lk['flicker_cv']:.3f} -> {'OK' if ok else 'NOT OK'}")
    return entry


def load(path):
    try:
        with open(path) as f: return json.load(f)
    except FileNotFoundError:
        return None


def apply(rs, sensor, entry):
    """switch the colour sensor to the locked manual values; returns what the sensor reports back"""
    O = rs.option
    sensor.set_option(O.enable_auto_exposure, 0.0)
    if sensor.supports(O.enable_auto_white_balance): sensor.set_option(O.enable_auto_white_balance, 0.0)
    got = dict(exposure_option=_set(rs, sensor, O.exposure, entry["exposure_option"]), gain=_set(rs, sensor, O.gain, entry["gain"]))
    if entry.get("white_balance") is not None and sensor.supports(O.white_balance): got["white_balance"] = _set(rs, sensor, O.white_balance, entry["white_balance"])
    bad = [k for k, v in got.items() if abs(v - float(entry[k])) > 0.5 * max(1.0, abs(float(entry[k])) * 0.01)]
    if bad: raise RuntimeError(f"camera did not take the locked {bad}: asked {[entry[k] for k in bad]}, got {[got[k] for k in bad]}")
    return got
