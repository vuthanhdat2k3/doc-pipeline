import cv2
import math
import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class OrientationCorrector:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(OrientationCorrector, cls).__new__(cls)
        return cls._instance

    def __init__(self, cls_model_dir: str = None, min_angle: float = 2.0, conf_threshold: float = 0.85):
        if not hasattr(self, 'initialized'):
            from paddleocr import PaddleOCR
            # Singleton init
            self.min_angle = min_angle
            self.conf_threshold = conf_threshold
            
            logger.info(f"Initializing PaddleOCR Cls Model from {cls_model_dir}")
            self.ocr = PaddleOCR(
                use_angle_cls=True,
                use_gpu=True,
                cls_model_dir=cls_model_dir,
                rec=False,
                det=False,
                show_log=False
            )
            self.initialized = True

    def _correct_skew_cv2(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Uses OpenCV Hough / MinAreaRect for small skew correction (5-30 deg).
        """
        gray = cv2.cvtColor(image, cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.shape[2]==3 else image, cv2.COLOR_RGB2GRAY) if len(image.shape)==3 else image
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
        dilate = cv2.dilate(thresh, kernel, iterations=2)
        
        contours, _ = cv2.findContours(dilate, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        if not contours:
            return image, 0.0

        largest_contour = contours[0]
        minAreaRect = cv2.minAreaRect(largest_contour)
        angle = minAreaRect[-1]
        
        # Adjust angle
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
            
        if abs(angle) < self.min_angle:
            return image, 0.0
            
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Calculate new image dimensions
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        nW = int((h * sin) + (w * cos))
        nH = int((h * cos) + (w * sin))
        
        M[0, 2] += (nW / 2) - center[0]
        M[1, 2] += (nH / 2) - center[1]
        
        rotated = cv2.warpAffine(image, M, (nW, nH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated, angle

    def correct_crop(self, crop: np.ndarray, force_cls: bool = False) -> Tuple[np.ndarray, float]:
        """
        Runs 90-degree fast orientation classification, then fine-skew correction.
        """
        applied_angle = 0.0
        
        if force_cls:
            # Predict 0/90/180/270
            try:
                # PaddleOCR expects BGR for cv2 convention internally, but usually works with RGB depending on their wrapper.
                # Actually, PaddleOCR cls expects generic inputs processed via their resize.
                res = self.ocr.ocr(crop, cls=True, det=False, rec=False)
                if res and isinstance(res, list) and len(res) > 0 and len(res[0]) > 0:
                    cls_res = res[0]
                    # cls_res shape might be like (['0', 0.99])
                    if isinstance(cls_res, tuple) and len(cls_res) == 2:
                        label, conf = cls_res
                        if float(conf) > self.conf_threshold:
                            angle_90_idx = int(label) if str(label).isdigit() else 0
                            # PaddleOCR cls returns 0, 1, 2, 3 mapped to 0, 90, 180, 270 typically. Or '0', '180' etc.
                            # Standard PP-OCR angle cls returns ('0', conf) or ('180', conf)
                            if label == '180':
                                crop = cv2.rotate(crop, cv2.ROTATE_180)
                                applied_angle += 180.0
                            elif label == '90':
                                crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)  # Depending on mapping
                            elif label == '270':
                                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            except Exception as e:
                logger.warning(f"Orientation Cls failed: {e}")

        # Correct small skews
        crop, fine_angle = self._correct_skew_cv2(crop)
        applied_angle += fine_angle
        
        return crop, applied_angle
