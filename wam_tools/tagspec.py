"""Canonical tag layout of the 50 mm cubes (WM-MARGIN real robot). One source for the printed sheets, the probes and the detector.
Family: ArUco 5 x 5, OpenCV DICT_5X5_250 (7 x 7 cells with its black border). Used ids: 0..95 on the blocks, 100..105 on the table; the smallest
  code distance between two used ids in any rotation is 7 (computed). Chosen 2026-12-04 over AprilTag 36h11 (tag_probe.py, front camera at
  1280 x 720: 88 % of the visible faces detected against 68 %; OpenCV corrects no bits for 36h11) and over ArUco 4 x 4 (91 %, but code distance 3).
  DICT_5X5_250 starts with the 100 ids of DICT_5X5_100, the dictionary of tag_probe.py.
Printed at 600 dpi with 120 pixels per cell:
  sticker = 9 cells = 45.72 mm (white, one cell of white border all round), marker (outer edge of the black border) = 7 cells = 35.56 mm.
  The printed marker edge must be measured with a ruler and entered as MARKER_M if it differs.
Faces of block b (block frame: origin at the centre, +Z = the face that carries F0):
  f  name    outward normal   marker's right   marker's up
  0  TOP     +Z               +X               +Y   (its top edge touches face 3)
  1  BOTTOM  -Z               +X               -Y   (its top edge touches face 5)
  2  SIDE    +X               +Y               +Z   (every side marker's top edge touches the TOP face)
  3  SIDE    +Y               -X               +Z
  4  SIDE    -X               -Y               +Z
  5  SIDE    -Y               +X               +Z
  seen from above, faces 2, 3, 4, 5 follow each other counter-clockwise.
Marker id = 6 b + f (b = 0..15 -> ids 0..95).
Table markers: ids 100..105, marker edge 70 mm (cell 10 mm, sticker 90 mm), flat on the table around the workspace (TABLE_XY is the suggested
  place of each centre in the robot's base frame, marker's up = +X; the real places are measured once by the top camera). Every camera
  re-estimates its own pose from the table markers in every frame (tag_probe2.py, condition D).
A block may rest on any face: its orientation is Rz(yaw) @ face_frame(u).T with u = the face that points up (rest_R)."""
import numpy as np, cv2
S = 0.050; CELLS = 7; PX_CELL = 120; DPI = 600; DICT = cv2.aruco.DICT_5X5_250; FAMILY = "aruco5x5_250"; LABEL_MM = 1.5       # label height: tag_probe2.py --phase label (1.5 mm costs 0-1 points of detection, 2.2 mm costs 3)
STICKER_M = (CELLS + 2) * PX_CELL / DPI * 0.0254; MARKER_M = CELLS * PX_CELL / DPI * 0.0254; CELL_M = PX_CELL / DPI * 0.0254
NAMES = ["TOP", "BOTTOM", "SIDE", "SIDE", "SIDE", "SIDE"]; TABLE_IDS = [100, 101, 102, 103, 104, 105]; TABLE_MARKER_M = 0.070
TABLE_XY = [(0.29, -0.36), (0.29, 0.36), (0.75, -0.36), (0.75, 0.36), (0.52, -0.40), (0.52, 0.40)]
_F = [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0)), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]
FACES = [tuple(np.array(v, float) for v in f) for f in _F]                      # (normal, right, up); right x up = normal
for n, r, u in FACES: assert np.allclose(np.cross(r, u), n)


def face_frame(f):
    """3 x 3, columns = marker right, marker up, outward normal, in the block frame"""
    n, r, u = FACES[f]; return np.stack([r, u, n], 1)


def rest_R(u, yaw):
    """orientation (block frame -> world) of a block that rests flat with face u up, turned by yaw about the vertical"""
    c, s = np.cos(yaw), np.sin(yaw); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ face_frame(u).T


def marker_corners(f, marker_m=None, lift=0.0):
    """the marker's four corners in the block frame, OpenCV order (top-left, top-right, bottom-right, bottom-left), (4, 3)"""
    e = (marker_m or MARKER_M) / 2; return np.array([face_frame(f) @ np.array([sx * e, sy * e, S / 2 + lift]) for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))])


def marker_image(mid, px_cell=PX_CELL):
    return cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), int(mid), CELLS * px_cell)


def sticker(b, f, px_cell=PX_CELL, label_mm=None):
    """the printed sticker of block b, face f: white square of 9 cells, the marker in the middle, a label with capitals label_mm high at the
    bottom of the bottom margin (upright when the marker is upright; 0 = no label). uint8, 0 = black."""
    label_mm = LABEL_MM if label_mm is None else label_mm
    n = (CELLS + 2) * px_cell; img = np.full((n, n), 255, np.uint8); img[px_cell:-px_cell, px_cell:-px_cell] = marker_image(6 * b + f, px_cell)
    if label_mm > 0:
        ppm = px_cell / (1000 * CELL_M); txt = f"B{b:02d}-F{f} {NAMES[f]}"; sc = label_mm * ppm / 22.0; th = max(1, int(round(sc * 2.0))); (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, th)
        cv2.putText(img, txt, ((n - w) // 2, n - int(round(0.6 * ppm))), cv2.FONT_HERSHEY_SIMPLEX, sc, 0, th, cv2.LINE_AA)
    return img


def table_corners(k, lift=0.0):
    """the four corners of table marker k in the table frame (= the robot's base frame in the probes), OpenCV order; marker's right = -Y, up = +X"""
    e = TABLE_MARKER_M / 2; cx, cy = TABLE_XY[k]; return np.array([[cx + sy * e, cy - sx * e, lift] for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))])


def table_sticker(k, px_cell=PX_CELL):
    """the printed table marker k: white square of 9 cells with the marker in the middle and the label T<k> in the bottom margin"""
    n = (CELLS + 2) * px_cell; img = np.full((n, n), 255, np.uint8); img[px_cell:-px_cell, px_cell:-px_cell] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), TABLE_IDS[k], CELLS * px_cell)
    sc = 0.45 * px_cell / 22.0; th = max(1, int(round(sc * 2.0))); txt = f"T{k} id {TABLE_IDS[k]}"; (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc, th)
    cv2.putText(img, txt, ((n - w) // 2, n - int(round(0.2 * px_cell))), cv2.FONT_HERSHEY_SIMPLEX, sc, 0, th, cv2.LINE_AA); return img
