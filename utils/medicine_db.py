import re
import os
import pandas as pd
 
from config import (
    MEDICINE_DB_PATH,
    DB_HIGH_THRESHOLD,
    DB_LOW_THRESHOLD,
)
 
# ── Optional rapidfuzz ────────────────────────────────────────────────────────
try:
    from rapidfuzz import fuzz, process as rfprocess
    _RAPIDFUZZ_AVAILABLE = True
except ImportError:
    _RAPIDFUZZ_AVAILABLE = False
    print("[WARN] rapidfuzz not installed — falling back to substring match.\n"
          "       Run: pip install rapidfuzz")
 
 
# ── Loader ────────────────────────────────────────────────────────────────────
 
def load_medicine_db(yolo_class_names: list = None) -> list:
    """
    Load canonical medicine names from MEDICINE_DB_PATH (CSV, column 'name').
    Falls back to yolo_class_names if the CSV is missing.
    Always deduplicates and upper-cases.
 
    Parameters
    ----------
    yolo_class_names : list of strings from medicine_id_model.names.values()
                       used as a baseline safety net.
    """
    names = set()
 
    if os.path.exists(MEDICINE_DB_PATH):
        try:
            df  = pd.read_csv(MEDICINE_DB_PATH)
            col = next(
                (c for c in df.columns if c.strip().lower() == "name"),
                df.columns[0],
            )
            names.update(
                str(v).strip().upper()
                for v in df[col].dropna()
                if str(v).strip()
            )
            print(f"[INFO] Loaded {len(names)} medicine names from '{MEDICINE_DB_PATH}'")
        except Exception as exc:
            print(f"[WARN] Could not read medicine DB: {exc}")
    else:
        print(f"[WARN] '{MEDICINE_DB_PATH}' not found — using YOLO class names as fallback.")
 
    if yolo_class_names:
        names.update(n.strip().upper() for n in yolo_class_names)
 
    return sorted(names)
 
 
# ── Text normalisation ────────────────────────────────────────────────────────
 
def normalize_ocr(text: str) -> str:
    """
    Clean raw OCR output before DB lookup:
      1. Fix common digit/letter confusions when digit-adjacent (e.g. "5o" → "50")
      2. Strip dosage tokens ("25mg", "100 tablet", etc.)
      3. Collapse whitespace
    """
    # Step 1 — digit/letter confusion fix (only when adjacent to a real digit)
    ocr_fixes = {'o': '0', 'O': '0', 'l': '1', 'I': '1', 'S': '5', 'B': '8'}
 
    def _fix(m):
        left_digit  = m.group(1) or ''
        ambiguous   = m.group(2) or m.group(3) or ''
        right_digit = m.group(4) or ''
        fixed = ocr_fixes.get(ambiguous, ambiguous)
        return left_digit + fixed + right_digit
 
    text = re.sub(
        r'(\d)([oOlISB])|([oOlISB])(\d)',
        _fix,
        text,
    )
 
    # Step 2 — strip dosage noise
    text = re.sub(
        r'\b\d+\s*(?:mg|mcg|ml|g|iu|tablet|tab|cap|capsule)s?\b',
        '',
        text,
        flags=re.IGNORECASE,
    )
 
    # Step 3 — collapse whitespace
    return ' '.join(text.split())
 
 
# ── Fuzzy match ───────────────────────────────────────────────────────────────
 
def db_match(text: str, db: list, threshold: float = DB_LOW_THRESHOLD):
    """
    Fuzzy-match *text* against the medicine DB.
 
    Returns
    -------
    (canonical_name: str | None, score: float)
        score is 0–100 (rapidfuzz token_sort_ratio scale).
        Returns (None, 0.0) if nothing clears the threshold.
 
    Strategy: tries both the normalised text AND a space-stripped version
    so that "IMUPRIN 50" matches "IMPURIN50" in the DB.
    """
    if not text or not db:
        return None, 0.0
 
    text_norm    = re.sub(r'[^a-zA-Z0-9\u0e00-\u0e7f]', ' ', text).strip().upper()
    text_nospace = text_norm.replace(' ', '')
 
    if not text_norm:
        return None, 0.0
 
    if _RAPIDFUZZ_AVAILABLE:
        best_result = None
        for candidate in [text_norm, text_nospace]:
            result = rfprocess.extractOne(
                candidate, db,
                scorer=fuzz.token_sort_ratio,
                score_cutoff=threshold,
            )
            if result and (best_result is None or result[1] > best_result[1]):
                best_result = result
        if best_result:
            return best_result[0], float(best_result[1])
        return None, 0.0
 
    else:
        # Graceful substring fallback
        for candidate in [text_norm.lower(), text_nospace.lower()]:
            for name in db:
                if name.lower() in candidate or candidate in name.lower():
                    return name, 80.0   # fixed MEDIUM score — no real scoring
        return None, 0.0
 
 
# ── Helpers ───────────────────────────────────────────────────────────────────
 
def db_confidence_tier(score: float) -> str:
    """Convert a raw fuzzy score to HIGH / MEDIUM / NONE."""
    if score >= DB_HIGH_THRESHOLD:
        return "HIGH"
    if score >= DB_LOW_THRESHOLD:
        return "MEDIUM"
    return "NONE"
 
 
def names_agree(a: str, b: str) -> bool:
    """
    Return True if two medicine name strings refer to the same drug.
    Uses substring check first (fast), then fuzzy score if rapidfuzz available.
    """
    a_l, b_l = a.lower(), b.lower()
    if a_l in b_l or b_l in a_l:
        return True
    if _RAPIDFUZZ_AVAILABLE:
        return fuzz.token_sort_ratio(a_l, b_l) >= DB_LOW_THRESHOLD
    return False
 