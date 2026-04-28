 
import cv2
import numpy as np
import re
import easyocr
 
from config import (
    OCR_LANGUAGES,
    OCR_TEXT_THRESHOLD, OCR_LOW_TEXT,
    OCR_WIDTH_THS, OCR_CONF_KEEP,
    OCR_ORIENT_MIN_H,
)
 
# Initialise EasyOCR once at import time (expensive — do not re-create per call)
_reader = easyocr.Reader(OCR_LANGUAGES)
 
 
# ── Contrast variants ─────────────────────────────────────────────────────────
 
def get_high_contrast_variants(img: np.ndarray) -> list:
    """
    Return a list of contrast-enhanced variants of *img*.
    Trims 5 % border first to remove coloured packaging edges.
    """
    variants = []
    h, w     = img.shape[:2]
 
    pad_y       = max(2, int(h * 0.05))
    pad_x       = max(2, int(w * 0.05))
    trimmed     = img[pad_y:h - pad_y, pad_x:w - pad_x]
    gray        = cv2.cvtColor(trimmed, cv2.COLOR_BGR2GRAY) \
                  if len(trimmed.shape) == 3 else trimmed
 
    clahe       = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    lut         = np.array([((i / 255.0) ** 0.4) * 255
                             for i in range(256)], dtype=np.uint8)
    brightened  = cv2.LUT(gray, lut)
    _, otsu     = cv2.threshold(brightened, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
 
    variants += [
        trimmed,
        gray,
        clahe.apply(gray),
        brightened,
        cv2.bitwise_not(gray),
        otsu,
        cv2.bitwise_not(otsu),
        cv2.equalizeHist(gray),
    ]
 
    if len(trimmed.shape) == 3:
        variants += list(cv2.split(trimmed))   # individual colour channels
 
    return variants
 
 
# ── OCR quality scoring ───────────────────────────────────────────────────────
 
def text_quality_score(results: list) -> float:
    """
    Score a set of EasyOCR results.
    Rewards clean, high-confidence, properly-cased text.
    Penalises gibberish (all-consonant runs, junk characters, mixed case chaos).
    """
    score = 0.0
    for _, text, conf in results:
        if conf < 0.3:
            continue
        text      = text.strip()
        clean     = re.sub(r'[^a-zA-Z0-9]',              '', text)
        clean_th  = re.sub(r'[^\u0e00-\u0e7f]',          '', text)
        clean_all = re.sub(r'[^a-zA-Z0-9\u0e00-\u0e7f]', '', text)
        if not clean_all:
            continue
 
        base = len(clean_all) * conf
 
        # Penalise implausible consonant/vowel runs
        if (re.search(r'[aeiouAEIOU]{4,}', clean) or
                re.search(r'[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ]{4,}', clean)):
            base *= 0.4
 
        vowels     = len(re.findall(r'[aeiouAEIOU]', clean))
        consonants = len(re.findall(r'[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ]', clean))
        total_alpha = vowels + consonants
        if total_alpha > 0:
            vowel_ratio = vowels / total_alpha
            base *= 1.4 if 0.2 <= vowel_ratio <= 0.6 else 0.5
 
        if any(c in text for c in '|_[]{}<>'):
            base *= 0.5
 
        if len(clean) > 3:
            if clean.isupper() or (clean[0].isupper() and clean[1:].islower()):
                base *= 1.3   # intentional capitalisation
            elif any(c.islower() for c in clean) and any(c.isupper() for c in clean[1:]):
                base *= 0.5   # random mixed case — likely noise
 
        if len(clean) >= 4 and conf > 0.6:
            base *= 1.2
        if clean_th:
            base *= 1.3
        if len(clean_all) >= 4 and conf > 0.6:
            base *= 1.2
 
        score += base
    return score
 
 
# ── Best score across variants ────────────────────────────────────────────────
 
def best_score_for(candidate: np.ndarray):
    """
    Run EasyOCR over all contrast variants of *candidate*.
    Returns (best_score: float, best_texts: list[str]).
    """
    best_score = 0.0
    best_texts = []
 
    for v in get_high_contrast_variants(candidate):
        try:
            results = _reader.readtext(
                v, detail=1, paragraph=False,
                width_ths=OCR_WIDTH_THS,
                text_threshold=OCR_TEXT_THRESHOLD,
                low_text=OCR_LOW_TEXT,
            )
            if not results:
                results = _reader.readtext(
                    v, detail=1, paragraph=False,
                    width_ths=1.0,
                    text_threshold=0.2,
                    low_text=0.1,
                    mag_ratio=2.0,
                )
            s = text_quality_score(results)
            if s > best_score:
                best_score = s
                best_texts = [t for _, t, c in results if c > OCR_CONF_KEEP]
        except Exception:
            continue
 
    return best_score, best_texts
 
 
# ── Orientation correction ────────────────────────────────────────────────────
 
def correct_orientation(crop: np.ndarray) -> np.ndarray:
    """
    Try 0° and 180° rotations, pick the one with the better OCR quality score.
    Upscales the crop if it is too small for reliable OCR.
    """
    h, w = crop.shape[:2]
 
    # Ensure landscape orientation
    if h > w:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        h, w = crop.shape[:2]
 
    # Upscale if too small
    if h < OCR_ORIENT_MIN_H:
        scale = OCR_ORIENT_MIN_H / h
        crop  = cv2.resize(crop,
                           (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_CUBIC)
 
    candidates  = {0: crop, 180: cv2.rotate(crop, cv2.ROTATE_180)}
    best_crop   = crop
    best_score  = -1.0
 
    for angle, candidate in candidates.items():
        score, texts = best_score_for(candidate)
        print(f"  [orient] {angle}°  score={score:.2f}  texts={texts}")
        if score > best_score:
            best_score = score
            best_crop  = candidate
 
    return best_crop
 
 
# ── Public API ────────────────────────────────────────────────────────────────
 
def layer3_read_label(crop: np.ndarray) -> list | None:
    """
    Read text from a label crop.
    Returns a list of text strings (best OCR pass), or None if crop is empty.
    """
    if crop is None or crop.size == 0:
        return None
 
    # Sharpen before OCR
    kernel = np.array([[0, -1, 0],
                       [-1,  5, -1],
                       [0, -1, 0]])
    crop = cv2.filter2D(crop, -1, kernel)
 
    _, texts = best_score_for(crop)
    return texts if texts else None