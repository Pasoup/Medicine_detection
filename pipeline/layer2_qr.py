import cv2
import numpy as np
import zxingcpp
import pandas as pd
 
def preprocess_qr(crop: np.ndarray):
    """
    Return a tuple of preprocessed variants of the QR crop for decode attempts.
    Tries sharpened + Otsu binarisations as well as the raw image.
    """
    h, w  = crop.shape[:2]
    scale = max(1, 600 // max(min(h, w), 1))
    if scale > 1:
        crop = cv2.resize(crop, (w * scale, h * scale),
                          interpolation=cv2.INTER_CUBIC)
 
    gray      = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred   = cv2.GaussianBlur(gray, (0, 0), 3)
    sharpened = cv2.addWeighted(gray, 2.5, blurred, -1.5, 0)
 
    _, otsu_sharp = cv2.threshold(sharpened, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_gray  = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
 
    return otsu_sharp, sharpened, otsu_gray, gray, crop
 
 
def layer2_read_qr(crop: np.ndarray) -> str | None:
    """
    Try to decode a QR code / barcode from *crop*.
    Returns the decoded text string, or None if decoding failed.
    """
    if crop is None or crop.size == 0:
        return None
 
    for img in preprocess_qr(crop):
        result = zxingcpp.read_barcodes(img)
        if result:
            df = pd.read_excel('Medicine_name_db.xlsx')
            matching_dict = dict(zip(df['item'], df['ชื่อยา']))
            original = result[0].text
            clean_result = original.split('@')[0]
            drug_name = matching_dict.get(clean_result, "Not Found")
            return drug_name
 
    return None