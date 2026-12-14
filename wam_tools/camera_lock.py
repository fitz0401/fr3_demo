"""Fixed exposure and white balance for the three WAM cameras (USER 2026-12-14: 固定曝光 for every real recording).

Why: all three colour sensors ran auto exposure and auto white balance in every snapshot so far, so the same board came out at a different
grey in every frame, and the twin cannot follow a camera that re-meters each frame. `lock` sets each camera once to manual exposure, gain
and white balance and stores them in camera_lock.json; every later recording applies that file (`apply`).

Version 2 (12-14 afternoon), after the three runs of 11:33 / 11:40 / 11:42 were all NOT OK:
  v1 copied the auto picture: same whole-image mean grey, same whole-image R/G and B/G. The scenes are mostly black (curtains, board,
  gripper), so auto exposure brightens them until white paper clips (front: white marker cells at 252-255, black cells at 84; wrist:
  white cells pink, R and B at 252, G at 207), and the whole-image colour is the colour of the curtains, not of the light. v1 also chose
  white balance at 10 ms exposure with the default gain, i.e. in a dark picture, and the search ended at the bottom of the range.
  v2 meters on known white paper instead: the white cells of every ArUco marker in view (table markers 100-105 and block stickers; the
  code bits say which cells are white, the cell centres are sampled, the black cells give the black level). Targets:
    exposure: the longest whole number of 10 ms (100 Hz flicker of the ceiling lights) up to min(30 ms, frame period): least gain, least
              noise; 30 ms stays the motion-blur cap of v1. front 8 fps -> 30 ms, top 30 fps -> 30 ms, wrist 60 fps -> 10 ms.
    white balance: the value that makes the white cells grey (R = G = B), searched over the whole range, picture at a mid level first.
    gain: the white cells' brightest channel at WHITE = 200 of 255 (headroom for surfaces brighter than the paper: 255 / 200 = 1.27).
  A camera is OK when white level 190-210 (or up to 245 when even 10 ms at the lowest gain is brighter: no exposure below one flicker
  period unless the paper would clip), white R/G and B/G 0.95-1.05, flicker below 0.01, and at least one marker was used.
  Without a marker in view the camera waits up to WAIT_MARKER_S s for one (hold a block sticker or a table marker under it).

Units: the colour sensors' exposure option counts 0.1 ms (range 1-10000, default 166 = 16.6 ms). RealSense keeps manual settings on the
device after the program ends, so `set_auto` re-enables auto exposure explicitly."""
import json, math, time
import numpy as np
import cv2

UNIT_MS = 0.1
FLICKER_MS = 10.0
CAP_MS = 30.0
SETTLE_S = 5.0
WHITE = 200.0                    # target level of white paper (brightest channel, 0-255)
WHITE_TOL = 0.05                 # OK: white level within 5 % of WHITE
COLOUR_TOL = 0.05                # OK: white R/G, B/G within 5 % of 1; 5-10 % usable (the twin fits a cast), more: NOT OK
FLICKER_MAX = 0.01
CLIP = 250                       # a sample with any channel at or above this is clipped (not used for colour)
WAIT_MARKER_S = 60.0
BRIGHT_OK = 245.0                # at 10 ms and the lowest gain, a white level up to this is kept rather than going below one flicker period
_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)       # wam_tools/tagspec.py: ids 0..95 blocks, 100..105 table


def _detector():
    det = cv2.aruco.ArucoDetector(_DICT, cv2.aruco.DetectorParameters()); p = det.getDetectorParameters()
    p.minMarkerPerimeterRate = 0.01; p.adaptiveThreshWinSizeMax = 43; det.setDetectorParameters(p); return det


_DET = _detector()
_G = np.linspace(0.3, 0.7, 4)


def markers(img):
    """[(id, (4, 2) corners)] of the 5 x 5 markers in an RGB image whose cells are at least 3 px"""
    cs, ids, _ = _DET.detectMarkers(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY))
    out = []
    if ids is None: return out
    for c, i in zip(cs, ids.ravel()):
        c = c.reshape(4, 2).astype(np.float32)
        if np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1).min() / 7 >= 3: out.append((int(i), c))
    return out


def _bits(i):
    b = _DICT.bytesList[i]; return cv2.aruco.Dictionary.getBitsFromByteList(b.reshape(1, *b.shape) if b.ndim == 2 else b, 5)


def cell_points(mk):
    """pixel coordinates (int) of the sample points of the white and of the black cells of the markers"""
    W, B = [], []
    for i, c in mk:
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [7, 0], [7, 7], [0, 7]]), c); bits = _bits(i)
        for r in range(7):
            for q in range(7):
                pts = np.array([[q + u, r + v] for v in _G for u in _G], np.float32).reshape(-1, 1, 2)
                uv = cv2.perspectiveTransform(pts, H).reshape(-1, 2).round().astype(int)
                (W if (1 <= r <= 5 and 1 <= q <= 5 and bits[r - 1, q - 1] == 1) else B).append(uv)
    return (np.concatenate(W) if W else None), (np.concatenate(B) if B else None)


def bright_points(img):
    """fallback without a marker: pixels between the 90th and 99th percentile of grey whose colour is near the median colour of that set"""
    g = img.mean(-1); lo, hi = np.percentile(g, [90, 99]); y, x = np.nonzero((g >= lo) & (g <= hi)); p = img[y, x].astype(float) + 1
    lr = np.log(p[:, [0, 2]] / p[:, [1]]); keep = np.abs(lr - np.median(lr, 0)).max(1) < 0.1
    return np.stack([x[keep], y[keep]], 1)[:: max(1, int(keep.sum()) // 4000)]


def sample(img, pts):
    h, w = img.shape[:2]; x = np.clip(pts[:, 0], 0, w - 1); y = np.clip(pts[:, 1], 0, h - 1); return img[y, x].astype(float)


def white_stats(imgs, wp, bp):
    """median over frames of: white level (brightest of the per-channel medians), white R/G and B/G (unclipped samples), black level,
    share of clipped white samples, share of clipped image pixels; flicker = coefficient of variation of the white level over frames"""
    rows = []
    for im in imgs:
        W = sample(im, wp); m = np.median(W, 0); ok = W.max(1) < CLIP; mu = np.median(W[ok], 0) if ok.sum() >= 10 else m
        blk = float(np.median(sample(im, bp))) if bp is not None else float("nan")
        rows.append([m.max(), mu[0] / max(mu[1], 1e-6), mu[2] / max(mu[1], 1e-6), blk, 1 - ok.mean(), float((im.max(-1) >= 254).mean())])
    r = np.array(rows); med = np.median(r, 0)
    return dict(white=float(med[0]), rg=float(med[1]), bg=float(med[2]), black=float(med[3]), white_clipped=round(float(med[4]), 3),
                image_clipped=round(float(med[5]), 4), flicker_cv=round(float(r[:, 0].std() / max(r[:, 0].mean(), 1e-6)), 4))


def longest_exposure_ms(fps):
    """whole 10 ms periods, at least 10 ms, at most min(30 ms, frame period)"""
    return float(max(FLICKER_MS, min(CAP_MS, math.floor(1000.0 / fps / FLICKER_MS + 1e-9) * FLICKER_MS)))


def _set(sensor, opt, v):
    sensor.set_option(opt, float(v)); return float(sensor.get_option(opt))


def set_auto(rs, sensor):
    O = rs.option
    if sensor.supports(O.auto_exposure_priority): sensor.set_option(O.auto_exposure_priority, 0.0)      # never lower the frame rate
    if sensor.supports(O.enable_auto_exposure): sensor.set_option(O.enable_auto_exposure, 1.0)
    if sensor.supports(O.enable_auto_white_balance): sensor.set_option(O.enable_auto_white_balance, 1.0)


def lock_camera(rs, sensor, grab, fps, log=print, save=None):
    """sensor: the colour sensor; grab(n, skip) -> (n RGB frames that started more than `skip` frames after the call, their metadata).
    save(tag, img): optional, stores the auto and the locked picture. Returns the lock entry; leaves the sensor locked."""
    O = rs.option; skip = max(3, int(math.ceil(0.3 * fps)))          # 0.3 s after an option change before a frame counts
    set_auto(rs, sensor); time.sleep(SETTLE_S); imgs, _ = grab(6, skip)
    if save: save("auto", imgs[-1])
    mk = markers(imgs[-1]); t0 = time.monotonic()
    if not mk: log(f"    no marker in view: hold a block sticker or a table marker in front of this camera (waiting up to {WAIT_MARKER_S:.0f} s) ...")
    while not mk and time.monotonic() - t0 < WAIT_MARKER_S:
        time.sleep(1.0); imgs, _ = grab(6, skip); mk = markers(imgs[-1])
    if mk:
        wp, bp = cell_points(mk); src = f"white cells of markers {sorted(i for i, _ in mk)}"
    else:
        wp, bp = bright_points(imgs[-1]), None; src = "brightest neutral pixels (NO marker in view)"
    ae = white_stats(imgs, wp, bp)
    log(f"    auto picture: {src}; white {ae['white']:.0f}, R/G {ae['rg']:.3f}, B/G {ae['bg']:.3f}, black {ae['black']:.0f}, white clipped {ae['white_clipped']:.0%}")
    sensor.set_option(O.enable_auto_exposure, 0.0)
    if sensor.supports(O.enable_auto_white_balance): sensor.set_option(O.enable_auto_white_balance, 0.0)
    gr = sensor.get_option_range(O.gain); e_ms = longest_exposure_ms(fps); e_set = _set(sensor, O.exposure, round(e_ms / UNIT_MS))

    pts = dict(w=wp, b=bp)

    def meas(n=3):
        """white statistics of n new frames; the marker cells are found again in every batch (a held block may move), else kept"""
        ims = grab(n, skip)[0]
        if mk:
            m2 = markers(ims[-1])
            if m2: pts["w"], pts["b"] = cell_points(m2)
        return white_stats(ims, pts["w"], pts["b"])

    def gain_for(target):
        """bisection: the gain whose white level is target; the exposure drops by 10 ms while even the lowest gain is too bright"""
        nonlocal e_ms, e_set
        while True:
            _set(sensor, O.gain, gr.min); s = meas()
            if s["white"] <= target * (1 + WHITE_TOL) or e_ms <= 1.0: break
            if e_ms <= FLICKER_MS and s["white"] < BRIGHT_OK: break       # brighter than the target but unclipped beats flicker below 10 ms
            e_ms = e_ms - FLICKER_MS if e_ms > FLICKER_MS else max(1.0, e_ms / 2)          # below 10 ms the flicker check decides
            e_set = _set(sensor, O.exposure, round(e_ms / UNIT_MS)); log(f"    lowest gain too bright -> exposure {e_ms:g} ms{' (shorter than one flicker period)' if e_ms < FLICKER_MS else ''}")
        lo, hi = gr.min, gr.max
        for _ in range(10):
            mid = (lo + hi) / 2; _set(sensor, O.gain, round(mid)); (lo, hi) = (mid, hi) if meas()["white"] < target else (lo, mid)
        return _set(sensor, O.gain, round((lo + hi) / 2))

    gain_for(0.8 * WHITE)                              # a mid-level picture for the white-balance search (no clipped white cells)
    wb, curve = None, []
    if sensor.supports(O.white_balance):
        wr = sensor.get_option_range(O.white_balance); step = max(float(wr.step), 1.0)

        def err(v):
            v = _set(sensor, O.white_balance, v); s = meas(); curve.append((v, round(s["rg"], 4), round(s["bg"], 4)))
            return abs(math.log(s["rg"])) + abs(math.log(s["bg"]))
        coarse = np.arange(wr.min, wr.max + 1e-6, max(step, 300.0)); e1 = [err(v) for v in coarse]; c = float(coarse[int(np.argmin(e1))])
        fine = np.arange(max(wr.min, c - 300), min(wr.max, c + 300) + 1e-6, max(step, 50.0)); e2 = [err(v) for v in fine]
        wb = _set(sensor, O.white_balance, float(fine[int(np.argmin(e2))]))
    g = gain_for(WHITE)
    meas(1); imgs = grab(12, skip)[0]; lk = white_stats(imgs, pts["w"], pts["b"])
    if save: save("locked", imgs[-1])
    dark = g >= gr.max - 1e-6 and lk["white"] < WHITE * (1 - WHITE_TOL)
    bright = g <= gr.min + 1e-6 and WHITE * (1 + WHITE_TOL) < lk["white"] < BRIGHT_OK and e_ms >= FLICKER_MS
    cdev = max(abs(lk["rg"] - 1), abs(lk["bg"] - 1))
    checks = dict(white=abs(lk["white"] / WHITE - 1) <= WHITE_TOL or bright, colour=cdev <= COLOUR_TOL, flicker=lk["flicker_cv"] <= FLICKER_MAX, marker=bool(mk))
    ok = all(checks.values())
    entry = dict(version=2, exposure_option=e_set, exposure_ms=round(e_set * UNIT_MS, 2), gain=g, gain_range=[gr.min, gr.max], white_balance=wb,
                 white_source=src, auto=ae, locked=lk, wb_curve=curve, checks=checks, ok=bool(ok), colour_usable=bool(cdev <= 2 * COLOUR_TOL))
    log(f"    locked: exposure {entry['exposure_ms']:g} ms, gain {g:g} (range {gr.min:g}-{gr.max:g}), white balance {wb}")
    log(f"      white {lk['white']:.0f}  (normal 190-210{'; TOO DARK at the highest gain: more light' if dark else ''}{'; brighter at the lowest gain, not clipped: accepted' if bright else ''})")
    log(f"      white R/G {lk['rg']:.3f}, B/G {lk['bg']:.3f}  (normal 0.95-1.05; 0.90-1.10 usable)")
    log(f"      black {lk['black']:.0f}  (normal below 60), white cells clipped {lk['white_clipped']:.0%}  (normal 0 %), image clipped {lk['image_clipped']:.1%}  (normal below 2 %: lamps, windows)")
    log(f"      flicker {lk['flicker_cv']:.3f}  (normal below {FLICKER_MAX})  -> {'OK' if ok else 'NOT OK: ' + ', '.join(k for k, v in checks.items() if not v)}")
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
    got = dict(exposure_option=_set(sensor, O.exposure, entry["exposure_option"]), gain=_set(sensor, O.gain, entry["gain"]))
    if entry.get("white_balance") is not None and sensor.supports(O.white_balance): got["white_balance"] = _set(sensor, O.white_balance, entry["white_balance"])
    bad = [k for k, v in got.items() if abs(v - float(entry[k])) > 0.5 * max(1.0, abs(float(entry[k])) * 0.01)]
    if bad: raise RuntimeError(f"camera did not take the locked {bad}: asked {[entry[k] for k in bad]}, got {[got[k] for k in bad]}")
    return got
