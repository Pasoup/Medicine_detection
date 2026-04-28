import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
 
from pipeline.consensus import consensus_check
 
# ── Minimal medicine DB for testing ──────────────────────────────────────────
TEST_DB = [
    "ATENOLOL",
    "AMLODIPINE",
    "METFORMIN",
    "IMPURIN50",
    "OMEPRAZOLE",
    "PARACETAMOL",
]
 
 
def run(label, ocr, qr, vision, conf):
    result = consensus_check(
        ocr_texts   = [ocr]   if ocr   else [],
        qr_texts    = [qr]    if qr    else [],
        vision_name = vision  or "UNKNOWN",
        vision_conf = conf,
        medicine_db = TEST_DB,
    )
    status = "PASS" if result["confidence"] != "UNEXPECTED" else "FAIL"
    print(f"\n[{label}]")
    print(f"  final_name  : {result['final_name']}")
    print(f"  confidence  : {result['confidence']}")
    print(f"  status      : {result['status']}")
    print(f"  layer4_note : {result['layer4_note']}")
    return result
 
 
def test_qr_wins():
    r = run("QR only", ocr=None, qr="atenolol", vision="UNKNOWN", conf=0.0)
    assert r["final_name"] == "ATENOLOL", f"Expected ATENOLOL, got {r['final_name']}"
    assert r["confidence"] == "HIGH"
    print("  ✅ PASS")
 
 
def test_qr_plus_ocr_agree():
    r = run("QR + OCR agree", ocr="atenolol 25mg", qr="atenolol",
            vision="UNKNOWN", conf=0.0)
    assert r["final_name"] == "ATENOLOL"
    assert r["confidence"] == "HIGH"
    print("  ✅ PASS")
 
 
def test_qr_plus_layer4_agree():
    r = run("QR + Layer4 agree", ocr=None, qr="atenolol",
            vision="Atenolol", conf=0.91)
    assert r["final_name"] == "ATENOLOL"
    assert r["layer4_agrees"] is True
    print("  ✅ PASS")
 
 
def test_ocr_db_high_plus_layer4_confirm():
    r = run("OCR HIGH + Layer4 confirm", ocr="atenolol",
            qr=None, vision="Atenolol", conf=0.88)
    assert r["final_name"] == "ATENOLOL"
    assert r["confidence"] == "HIGH"
    assert r["layer4_agrees"] is True
    print("  ✅ PASS")
 
 
def test_conflict_ocr_vs_layer4():
    """OCR says Atenolol, Layer4 says Metformin → should CONFLICT, never guess."""
    r = run("CONFLICT OCR vs Layer4", ocr="atenolol",
            qr=None, vision="Metformin", conf=0.90)
    assert r["final_name"] == "PENDING_REVIEW", \
        f"Expected PENDING_REVIEW, got {r['final_name']}"
    assert r["confidence"] == "NONE"
    print("  ✅ PASS")
 
 
def test_ocr_digit_confusion_impurin50():
    """
    OCR reads 'imuprin 5o' (letter o instead of 0).
    normalize_ocr should fix it to 'imuprin 50' → matches IMPURIN50 in DB.
    """
    r = run("OCR digit confusion imuprin50", ocr="imuprin 5o",
            qr=None, vision="IMPURIN50", conf=0.93)
    # After fix both OCR and Layer4 should agree on IMPURIN50
    assert r["final_name"] == "IMPURIN50", \
        f"Expected IMPURIN50, got {r['final_name']}"
    print("  ✅ PASS")
 
 
def test_layer4_only_low_conf():
    """No OCR, no QR, Layer4 result below threshold — should still be LOW."""
    r = run("Layer4 only", ocr=None, qr=None,
            vision="Paracetamol", conf=0.80)
    assert r["final_name"] == "PARACETAMOL"
    assert r["confidence"] == "LOW"
    print("  ✅ PASS")
 
 
def test_all_failed():
    r = run("All failed", ocr=None, qr=None, vision=None, conf=0.0)
    assert r["final_name"] == "UNKNOWN"
    assert r["confidence"] == "NONE"
    print("  ✅ PASS")
 
 
def test_ocr_not_in_db_layer4_agrees_softly():
    """OCR returns something not in DB, Layer4 agrees — LOW confidence."""
    r = run("OCR not in DB, soft agree", ocr="xyz drug",
            qr=None, vision="Xyz Drug", conf=0.85)
    assert r["confidence"] == "LOW"
    print("  ✅ PASS")
 
 
def test_ocr_not_in_db_layer4_conflicts():
    """OCR not in DB, Layer4 gives something different — PENDING_REVIEW."""
    r = run("OCR not in DB, Layer4 conflicts", ocr="random stuff",
            qr=None, vision="Atenolol", conf=0.88)
    assert r["final_name"] == "PENDING_REVIEW"
    assert r["confidence"] == "NONE"
    print("  ✅ PASS")
 
 
# ── Runner ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        test_qr_wins,
        test_qr_plus_ocr_agree,
        test_qr_plus_layer4_agree,
        test_ocr_db_high_plus_layer4_confirm,
        test_conflict_ocr_vs_layer4,
        test_ocr_digit_confusion_impurin50,
        test_layer4_only_low_conf,
        test_all_failed,
        test_ocr_not_in_db_layer4_agrees_softly,
        test_ocr_not_in_db_layer4_conflicts,
    ]
 
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"  ❌ FAIL — {e}")
            failed += 1
        except Exception as e:
            print(f"  ❌ ERROR — {e}")
            failed += 1
 
    print(f"\n{'═'*40}")
    print(f"  {passed}/{passed+failed} tests passed")
    print(f"{'═'*40}")