"""Shared pieces of the WAM real-robot day-1 tools: camera intrinsics with RealSense distortion, the ArUco detector of tag_probe2.py,
measured sticker corners, projection, FR3 forward kinematics (fr3_demo's own kinematics.py, loaded by path)."""
import importlib.util, json, os, sys
import numpy as np, cv2
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import tagspec as TS
S = TS.S; NORM = [TS.FACES[f][0] for f in range(6)]
P = "/e/project1/e-dev-2026d09-192/du6"


def _find_kinematics():
    """fr3_demo's kinematics.py: $FR3_DEMO_DIR, else the working folder or one of its parents (run from the fr3_demo checkout), else the cluster copy"""
    cands = [os.environ.get("FR3_DEMO_DIR", "")] + [os.path.abspath(os.path.join(os.getcwd(), *[".."] * n)) for n in range(4)] + [f"{P}/fr3_demo_peel3"]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "fr3_demo", "kinematics.py")): return os.path.join(c, "fr3_demo", "kinematics.py")
    sys.exit("fr3_demo/kinematics.py not found: run from the fr3_demo folder or set FR3_DEMO_DIR")


_spec = importlib.util.spec_from_file_location("fr3_kinematics", _find_kinematics()); KIN = importlib.util.module_from_spec(_spec); sys.modules["fr3_kinematics"] = KIN; _spec.loader.exec_module(KIN)
FK = KIN.forward_kinematics                                         # q (7,) -> 4 x 4 flange (link8) pose in the base frame


class Cam:
    def __init__(self, name, c):
        self.name, self.W, self.H = name, int(c["width"]), int(c["height"]); self.K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1.0]])
        self.co = np.array(c.get("coeffs", [0] * 5), float); self.model = str(c.get("model", "")).lower(); self.rot = bool(c.get("rotate_180_in_fr3_demo", False))

    def undistort(self, uv):
        """detected (distorted) pixels -> ideal pinhole pixels with the same K"""
        if np.abs(self.co).max() < 1e-12: return uv
        if "inverse_brown" in self.model:                       # librealsense: these coefficients map distorted -> undistorted
            x = (uv[:, 0] - self.K[0, 2]) / self.K[0, 0]; y = (uv[:, 1] - self.K[1, 2]) / self.K[1, 1]; c = self.co; r2 = x * x + y * y; f = 1 + c[0] * r2 + c[1] * r2 ** 2 + c[4] * r2 ** 3
            ux = x * f + 2 * c[2] * x * y + c[3] * (r2 + 2 * x * x); uy = y * f + 2 * c[3] * x * y + c[2] * (r2 + 2 * y * y)
            return np.stack([ux * self.K[0, 0] + self.K[0, 2], uy * self.K[1, 1] + self.K[1, 2]], 1)
        return cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), self.K, self.co[:5], P=self.K).reshape(-1, 2)


def load_cams(folder):
    return {k: Cam(k, c) for k, c in json.load(open(os.path.join(folder, "intrinsics.json"))).items() if k in ("front", "top")}


def detector():
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TS.DICT), cv2.aruco.DetectorParameters()); par = det.getDetectorParameters()
    par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; par.minMarkerPerimeterRate = 0.01; par.adaptiveThreshWinSizeMax = 43; det.setDetectorParameters(par); return det


def detect(det, path, cam):
    """-> raw {id: (4,2) detected}, undistorted {id: (4,2)}"""
    img = cv2.imread(path); cs, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    raw = {int(i): c.reshape(4, 2).astype(np.float64) for c, i in zip(cs, ids.ravel())} if ids is not None else {}
    return img, raw, {m: cam.undistort(c) for m, c in raw.items()}


def sticker_corners(smap):
    def corners(b, f):
        k = f"B{b:02d}-F{f}"; return np.array(smap[k]["corners_block_m"], float) if k in smap else TS.marker_corners(f)
    return corners


def load_map(path=None, nominal=False):
    return {} if nominal else json.load(open(path or f"{D}/sticker_map_20261207.json"))["stickers"]


def proj(Xw, K, R, t):
    Xc = Xw @ R.T + t; uv = Xc @ K.T; return uv[:, :2] / uv[:, 2:3]


EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
BOXC = np.array([[(i >> 2 & 1) - 0.5, (i >> 1 & 1) - 0.5, (i & 1) - 0.5] for i in range(8)]) * S
