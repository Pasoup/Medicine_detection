 
import numpy as np
from ultralytics import YOLO
 
from config import MED_BOX_MODEL, L4_CONF_RUN, L4_CONF_MIN
from utils.medicine_db import load_medicine_db
 
 
# ── Model singleton ───────────────────────────────────────────────────────────
# Loaded once at import time — avoids re-loading on every call.
_model = YOLO(MED_BOX_MODEL)
 
# Expose class names so other modules (medicine_db) can seed the DB baseline.
LAYER4_CLASS_NAMES: list = list(_model.names.values())
 
# ── Medicine DB (shared reference — populated in main before first use) ───────
# Injected via set_medicine_db() so layer4 and consensus share the same list.
_medicine_db: list = []
 
def set_medicine_db(db: list) -> None:
    """Inject the loaded medicine DB. Call once from main after load_medicine_db()."""
    global _medicine_db
    _medicine_db = db
 
 
# ── Full-frame scan ───────────────────────────────────────────────────────────
 
def layer4_scan_full_frame(frame: np.ndarray) -> list:
    """
    Run med_box.pt on the FULL frame.
 
    Returns
    -------
    list of dicts, sorted by confidence descending:
        {"name": str, "conf": float, "bbox": (x1, y1, x2, y2)}
    """
    if frame is None or frame.size == 0:
        return []
 
    results    = _model(frame, conf=L4_CONF_RUN)
    detections = []
 
    for r in results:
        # OBB model path
        if r.obb is not None and len(r.obb):
            for idx in range(len(r.obb)):
                cls  = int(r.obb.cls[idx])
                conf = float(r.obb.conf[idx])
                name = _model.names[cls]
                pts  = r.obb.xyxyxyxy.cpu().numpy()[idx]
                x_coords, y_coords = pts[:, 0], pts[:, 1]
                bbox = (int(min(x_coords)), int(min(y_coords)),
                        int(max(x_coords)), int(max(y_coords)))
                detections.append({"name": name, "conf": conf, "bbox": bbox})
 
        # Standard bbox model path (fallback)
        elif r.boxes is not None and len(r.boxes):
            for idx in range(len(r.boxes)):
                cls  = int(r.boxes.cls[idx])
                conf = float(r.boxes.conf[idx])
                name = _model.names[cls]
                x1, y1, x2, y2 = map(int, r.boxes.xyxy[idx].cpu().numpy())
                detections.append({"name": name, "conf": conf,
                                   "bbox": (x1, y1, x2, y2)})
 
    detections.sort(key=lambda d: d["conf"], reverse=True)
 
    print(f"  [L4] Full-frame scan — {len(detections)} detection(s):")
    for d in detections:
        print(f"    {d['name']}  conf={d['conf']:.2f}  bbox={d['bbox']}")
 
    return detections
 
 
# ── Per-box matching ──────────────────────────────────────────────────────────
 
def layer4_match_to_box(layer4_detections: list, box_bbox: tuple):
    """
    Find the highest-confidence Layer-4 detection whose centre falls inside
    *box_bbox* (from Layer 1).
 
    Applies L4_CONF_MIN threshold — detections below it are ignored.
 
    Returns
    -------
    (name: str, conf: float)
        name is "UNKNOWN" and conf is 0.0 if nothing qualifies.
    """
    bx1, by1, bx2, by2 = box_bbox
    best_name = "UNKNOWN"
    best_conf = 0.0
 
    for d in layer4_detections:
        if d["conf"] < L4_CONF_MIN:
            continue
        dx1, dy1, dx2, dy2 = d["bbox"]
        cx = (dx1 + dx2) / 2
        cy = (dy1 + dy2) / 2
        if bx1 <= cx <= bx2 and by1 <= cy <= by2:
            if d["conf"] > best_conf:
                best_name = d["name"]
                best_conf = d["conf"]
 
    if best_conf < L4_CONF_MIN:
        print(f"    [L4] conf too low ({best_conf:.2f}) → UNKNOWN")
        return "UNKNOWN", 0.0
 
    return best_name, best_conf
 