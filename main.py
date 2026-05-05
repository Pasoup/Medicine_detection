# =============================================================================
#  main.py — entry point
#
#  Responsibilities:
#    - Load models and medicine DB (once, at startup)
#    - Capture or load a frame
#    - Call each pipeline layer in order
#    - Print report and save annotated result
#
#  This file contains NO business logic — it only orchestrates.
# =============================================================================

import sys
import cv2
from datetime import datetime

sys.stdout.reconfigure(encoding='utf-8')

# ── Config ────────────────────────────────────────────────────────────────────
from config import (
    BOX_CLASS_ID, QR_CLASS_ID,
    CAM_INDEX, CAM_WIDTH, CAM_HEIGHT,
    LOG_DIR,
)

# ── Utilities ─────────────────────────────────────────────────────────────────
from utils.image       import put_text
from utils.medicine_db import load_medicine_db

# ── Pipeline layers ───────────────────────────────────────────────────────────
from pipeline.layer1_detect import load_layer1_model, layer1_detect
from pipeline.layer2_qr     import layer2_read_qr
from pipeline.layer3_ocr    import layer3_read_label
from pipeline.layer4_vision import (
    layer4_scan_full_frame,
    layer4_match_to_box,
    LAYER4_CLASS_NAMES,
)
from pipeline.consensus import consensus_check

import os
os.makedirs(LOG_DIR, exist_ok=True)


# ── Startup: load models and DB once ─────────────────────────────────────────
print("═" * 50)
print("  INITIALISING")
print("═" * 50)

layer1_model = load_layer1_model()
medicine_db  = load_medicine_db(yolo_class_names=LAYER4_CLASS_NAMES)
print(f"  Medicine DB: {len(medicine_db)} entries loaded.")


# ── Frame acquisition ─────────────────────────────────────────────────────────

def acquire_frame(image_path: str = None):
    """Load from file or capture from camera. Returns ndarray or None."""
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[ERROR] Cannot read image: {image_path}")
        else:
            print(f"[INFO] Loaded image: {image_path}")
        return frame

    print("[INFO] Opening camera — press SPACE to snapshot, Q to quit.")
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    print(f"[INFO] Camera: "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
          f"{int(cap.get(cv2.CAP_PROP_FPS))}fps")

    frame = None
    while True:
        ret, live = cap.read()
        if not ret:
            break
        display = put_text(live.copy(), "SPACE = snapshot  |  Q = quit",
                           (10, 30), font_size=22, color=(255, 255, 0))
        cv2.imshow("Camera Preview", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            frame = live.copy()
            print("[INFO] Snapshot taken.")
            break
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return frame


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(image_path: str = None, show_window: bool = True):
    frame = acquire_frame(image_path)
    if frame is None:
        print("[WARN] No frame captured — exiting.")
        return None, None

    # ── Layer 1 — shape detection ─────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("  LAYER 1 — Shape Detection")
    print("═" * 50)
    annotated, detections = layer1_detect(frame, layer1_model)
    print(f"  Found {len(detections)} region(s):")
    for i, d in enumerate(detections):
        print(f"  [{i+1}] {d['label'].upper()}  conf={d['conf']:.2f}  bbox={d['bbox']}")

    # Split detections into boxes (containers) and contents (QR / labels)
    boxes    = []
    contents = []
    for d in detections:
        if d["cls"] == BOX_CLASS_ID:
            boxes.append({
                "box_id": len(boxes) + 1,
                "bbox":   d["bbox"],
                "conf":   d["conf"],
                "qrs":    [],
                "labels": [],
            })
        else:
            contents.append(d)
    print(f"  Tracked {len(boxes)} container box(es).")

    # ── Layer 2 & 3 — read QR codes and text labels ───────────────────────────
    for i, d in enumerate(contents):
        if d["cls"] == QR_CLASS_ID:
            print(f"\n  LAYER 2 — QR/Barcode [{i+1}/{len(contents)}]")
            data_text = layer2_read_qr(d["crop"]) or "[decode failed]"
            label_str = (f"QR: {data_text[:20]}…"
                         if len(data_text) > 20 else f"QR: {data_text}")
            x1, y1, _, _ = d["bbox"]
            annotated = put_text(annotated, label_str,
                                 (x1, max(20, y1 - 10)),
                                 font_size=22, color=(0, 255, 255))
        else:
            print(f"\n  LAYER 3 — Text Label [{i+1}/{len(contents)}]")
            result    = layer3_read_label(d["crop"])
            data_text = result or "[no text found]"
            first_line = data_text[0] if isinstance(data_text, list) else data_text
            print(f"  OCR result: {data_text}")
            label_str = f"LBL: {first_line}"
            x1, y1, _, _ = d["bbox"]
            annotated = put_text(annotated, label_str,
                                 (x1, max(20, y1 - 10)),
                                 font_size=30, color=(57, 255, 20))

        # Assign this content to whichever box contains its centre point
        lx1, ly1, lx2, ly2 = d["bbox"]
        cx, cy = (lx1 + lx2) / 2, (ly1 + ly2) / 2
        assigned = False
        for b in boxes:
            bx1, by1, bx2, by2 = b["bbox"]
            if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                if d["cls"] == QR_CLASS_ID:
                    b["qrs"].append(data_text)
                else:
                    b["labels"].append(data_text)
                assigned = True
                print(f"    → Assigned to Box {b['box_id']}")
                break
        if not assigned:
            print(f"    [WARN] {d['label']} not inside any detected box!")

    # ── Layer 4 — full-frame medicine ID ─────────────────────────────────────
    print("\n" + "═" * 50)
    print("  LAYER 4 — Full-Frame Medicine ID")
    print("═" * 50)
    layer4_detections = layer4_scan_full_frame(frame)

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("  FINAL SCAN REPORT")
    print("═" * 50)
    print(f"  TOTAL BOXES: {len(boxes)}\n")

    inventory = {}

    for b in boxes:
        print(f"\n  BOX {b['box_id']} (L1 conf={b['conf']:.2f})")

        vision_name, vision_conf = layer4_match_to_box(layer4_detections, b["bbox"])
        print(f"    [L4 match] {vision_name}  conf={vision_conf:.2f}")

        # Flatten label/QR lists
        all_ocr_texts = [
            t for lbl in b["labels"]
            for t in (lbl if isinstance(lbl, list) else [lbl])
        ]
        all_qr_texts = [
            qr for qr in b["qrs"] if qr and qr != "[decode failed]"
        ]
        # Consensus currently expects a single joined string for OCR
        ocr_input = all_ocr_texts[0] if all_ocr_texts else ""

        verdict = consensus_check(
            ocr_texts   = [ocr_input],
            qr_texts    = all_qr_texts,
            vision_name = vision_name,
            vision_conf = vision_conf,
            medicine_db = medicine_db,
        )

        # Print verdict
        print(f"    [Consensus]  {verdict['status']}")
        print(f"    [Layer 4]    {verdict['layer4_note']}")
        print(f"    OCR DB:      {verdict['ocr_db_name']}  "
              f"(score={verdict['ocr_db_score']:.0f}, tier={verdict['ocr_db_tier']})")
        print(f"    Confidence:  {verdict['confidence']}")

        if verdict["final_name"] == "PENDING_REVIEW":
            print("    ⚠️  MANUAL REVIEW REQUIRED")
            print(f"       OCR candidate:    {verdict['ocr_name']}")
            print(f"       Layer4 candidate: {verdict['model_name']}  "
                  f"conf={verdict['model_conf']:.2f}")
        else:
            print(f"    Final ID:    {verdict['final_name']}")

        # Print raw evidence
        if not b["qrs"] and not b["labels"]:
            print("       → [No QR or label detected inside box]")
        for idx, qr in enumerate(b["qrs"]):
            print(f"       → QR  {idx+1}: {qr}")
        for idx, lbl in enumerate(b["labels"]):
            first = lbl[0] if isinstance(lbl, list) else lbl
            print(f"       → LBL {idx+1}: {first}")

        b["verdict"] = verdict
        box_type = verdict["final_name"]
        inventory[box_type] = inventory.get(box_type, 0) + 1

    # ── Inventory summary ─────────────────────────────────────────────────────
    print("\n  INVENTORY SUMMARY")
    print("═" * 50)
    for box_type, count in inventory.items():
        marker = "⚠️ " if box_type in ("UNKNOWN", "PENDING_REVIEW") else "  "
        print(f"{marker}{count}x  {box_type}")
    print("  " + "-" * 40)

    # ── Save annotated image ──────────────────────────────────────────────────
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(LOG_DIR, f"scan_result_{ts}.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"  Saved → {out_path}")

    # Only show the OpenCV window when run directly from the terminal.
    # When called from the UI, show_window=False so we don't block the Qt loop.
    if show_window:
        cv2.imshow("Scan Result", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ── Build and return verdict list for the UI ──────────────────────────────
    results = []
    for b in boxes:
        v = b.get("verdict", {})
        results.append({
            "box_id":      b["box_id"],
            "final_name":  v.get("final_name", "UNKNOWN"),
            "confidence":  v.get("confidence", "NONE"),
            "layer4_note": v.get("layer4_note", ""),
            "status":      v.get("status", ""),
            # scan_status is resolved by the UI against the expected list
        })
    return results, out_path


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    path    = sys.argv[1] if len(sys.argv) > 1 else None
    results, saved = run_pipeline(image_path=path, show_window=True)
    if results is None:
        print("[WARN] Pipeline returned no results.")