from utils.medicine_db import (
    normalize_ocr,
    db_match,
    db_confidence_tier,
    names_agree,
)
 
 
def consensus_check(
    ocr_texts:   list,
    qr_texts:    list,
    vision_name: str,
    vision_conf: float,
    medicine_db: list,
) -> dict:
    """
    Determine the final medicine identity for one detected box.
 
    Parameters
    ----------
    ocr_texts    : list of strings from Layer 3
    qr_texts     : list of strings from Layer 2
    vision_name  : best Layer 4 class name for this box ("UNKNOWN" if none)
    vision_conf  : Layer 4 confidence score
    medicine_db  : canonical name list from load_medicine_db()
 
    Returns
    -------
    dict with keys:
        status, confidence, final_name,
        qr_name, qr_db_score,
        ocr_name, ocr_db_name, ocr_db_score, ocr_db_tier, ocr_raw,
        model_name, model_conf, model_db_score,
        layer4_agrees, layer4_note
    """
    ocr_raw      = "".join(ocr_texts).strip()
    ocr_combined = ocr_raw.lower()
    qr_combined  = " ".join(qr_texts).lower().strip()
 
    # ── Stage 1 · QR ─────────────────────────────────────────────────────────
    qr_medicine = None
    qr_db_score = 0.0
    if qr_combined:
        qr_db_name, qr_db_score = db_match(qr_combined, medicine_db)
        qr_medicine = qr_db_name if qr_db_name else qr_combined.upper()
 
    # ── Stage 2 · OCR → DB ───────────────────────────────────────────────────
    ocr_medicine = None
    ocr_db_name  = None
    ocr_db_score = 0.0
    ocr_db_tier  = "NONE"
    if ocr_combined:
        ocr_clean              = normalize_ocr(ocr_combined)
        ocr_db_name, ocr_db_score = db_match(ocr_clean, medicine_db)
        ocr_db_tier            = db_confidence_tier(ocr_db_score)
        ocr_medicine           = ocr_db_name if ocr_db_name else ocr_raw
 
    # ── Stage 3 · Layer 4 YOLO ───────────────────────────────────────────────
    vision_medicine = None
    vision_db_score = 0.0
    vision_db_tier  = "NONE"
    if vision_name and vision_name != "UNKNOWN":
        vision_db_name, vision_db_score = db_match(vision_name, medicine_db)
        vision_db_tier  = db_confidence_tier(vision_db_score)
        vision_medicine = vision_db_name if vision_db_name else vision_name.upper()
 
    # ── Decision tree ─────────────────────────────────────────────────────────
    status        = ""
    confidence    = "NONE"
    final_name    = "UNKNOWN"
    layer4_agrees = False
    layer4_note   = "Layer 4: no detection"
 
    # ── Path A · QR present ──────────────────────────────────────────────────
    if qr_medicine:
        final_name = qr_medicine
        if ocr_medicine and ocr_db_name and names_agree(ocr_db_name, qr_medicine):
            status, confidence = "✅ VERIFIED — QR + OCR + DB agree", "HIGH"
        elif vision_medicine and names_agree(vision_medicine, qr_medicine):
            status, confidence = "✅ VERIFIED — QR + Layer4 agree", "HIGH"
        else:
            status, confidence = "✅ QR identified (no secondary confirmation)", "HIGH"
 
        if vision_medicine:
            if names_agree(vision_medicine, final_name):
                layer4_agrees = True
                layer4_note   = f"✅ Layer 4 confirms: {vision_medicine} (conf={vision_conf:.2f})"
            else:
                layer4_note   = (f"⚠️  Layer 4 says '{vision_medicine}' "
                                 f"— QR overrides (conf={vision_conf:.2f})")
 
    # ── Path B · OCR with DB match ────────────────────────────────────────────
    elif ocr_db_name:
        if vision_medicine and not names_agree(ocr_db_name, vision_medicine):
            # CONFLICT — two DB-validated names that don't agree → never guess
            status        = (f"❌ CONFLICT — OCR='{ocr_db_name}' (score={ocr_db_score:.0f}) "
                             f"vs Layer4='{vision_medicine}' (conf={vision_conf:.2f}) "
                             f"— manual review required")
            confidence    = "NONE"
            final_name    = "PENDING_REVIEW"
            layer4_note   = f"⚠️  Layer 4 MISMATCH: '{vision_medicine}'"
        else:
            final_name = ocr_db_name
            if vision_medicine and names_agree(vision_medicine, ocr_db_name):
                layer4_agrees = True
                layer4_note   = (f"✅ Layer 4 confirms: {vision_medicine} "
                                 f"(conf={vision_conf:.2f})")
                status     = (f"✅ VERIFIED — OCR (DB {ocr_db_tier}) + Layer4 agree")
                confidence = "HIGH"
            else:
                layer4_note = "Layer 4: no detection for this box"
                if ocr_db_tier == "HIGH":
                    status, confidence = "✅ OCR identified — DB HIGH confidence", "HIGH"
                else:
                    status     = "⚠️  OCR identified — DB MEDIUM (no Layer4 confirm)"
                    confidence = "MEDIUM"
 
    # ── Path C · OCR exists but not in DB ────────────────────────────────────
    elif ocr_medicine:
        if vision_medicine and names_agree(ocr_medicine, vision_medicine):
            final_name    = vision_medicine
            layer4_agrees = True
            layer4_note   = (f"⚠️  Layer 4 soft-agrees: {vision_medicine} "
                             f"(conf={vision_conf:.2f}) — neither DB-validated")
            status, confidence = "⚠️  OCR + Layer4 soft-agree — not DB-validated", "LOW"
        elif vision_medicine:
            status        = (f"❌ CONFLICT — OCR raw='{ocr_medicine}' "
                             f"vs Layer4='{vision_medicine}' — neither DB-validated")
            confidence    = "NONE"
            final_name    = "PENDING_REVIEW"
            layer4_note   = f"⚠️  Layer 4 MISMATCH: '{vision_medicine}'"
        else:
            status, confidence = "⚠️  OCR only — not found in medicine DB", "LOW"
            final_name    = ocr_medicine
            layer4_note   = "Layer 4: no detection for this box"
 
    # ── Path D · Layer 4 only ─────────────────────────────────────────────────
    elif vision_medicine:
        final_name  = vision_medicine
        status      = (f"⚠️  VISION ONLY — DB {vision_db_tier} "
                       f"— OCR/QR unreadable — human verify required")
        confidence  = "LOW"
        layer4_note = (f"Layer 4 sole result: {vision_medicine} "
                       f"(conf={vision_conf:.2f}, db_score={vision_db_score:.0f})")
 
    # ── Path E · All failed ───────────────────────────────────────────────────
    else:
        status      = "❌ UNKNOWN — all layers failed"
        confidence  = "NONE"
        final_name  = "UNKNOWN"
        layer4_note = "Layer 4: no detection"
 
    print(f"    [Cross-check] {layer4_note}")
 
    return {
        "status":         status,
        "confidence":     confidence,
        # QR
        "qr_name":        qr_medicine,
        "qr_db_score":    round(qr_db_score, 1),
        # OCR
        "ocr_name":       ocr_medicine,
        "ocr_db_name":    ocr_db_name,
        "ocr_db_score":   round(ocr_db_score, 1),
        "ocr_db_tier":    ocr_db_tier,
        "ocr_raw":        ocr_raw,
        # Layer 4
        "model_name":     vision_medicine,
        "model_conf":     vision_conf,
        "model_db_score": round(vision_db_score, 1),
        "layer4_agrees":  layer4_agrees,
        "layer4_note":    layer4_note,
        # Final
        "final_name":     final_name,
    }