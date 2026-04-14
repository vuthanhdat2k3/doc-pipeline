import logging
import numpy as np
from typing import List, Optional
from .schemas import OCRResult
from .gpu_utils import timed_cuda_op
from pathlib import Path

logger = logging.getLogger(__name__)

class OCREngine:
    def __init__(self, 
                 det_model_dir: str, 
                 rec_model_dir: str, 
                 rec_char_dict_path: str,
                 batch_size: int = 16):
        self.batch_size = batch_size
        
        try:
            from paddleocr import PaddleOCR
            
            # Use EXACT settings given
            self.ocr = PaddleOCR(
                use_angle_cls=False, # We handle orientation outside
                use_gpu=True,
                gpu_id=0,
                det_model_dir=str(det_model_dir),
                rec_model_dir=str(rec_model_dir),
                rec_char_dict_path=str(rec_char_dict_path),
                rec_batch_num=self.batch_size,
                det_db_thresh=0.3,
                det_db_box_thresh=0.5,
                show_log=False
            )
            logger.info("Initialized PaddleOCR v5 server engine with custom Vietnamese vocabulary.")
        except Exception as e:
            logger.error(f"Failed to load OCREngine: {e}")
            raise

    @timed_cuda_op("PaddleOCR_Batch")
    def recognize_batch(self, crops: List[np.ndarray]) -> List[OCRResult]:
        """
        Runs Text Det and Recog on a list of crops. Crops are generally small bounding boxes 
        detected as 'text' or 'title' or 'caption'.
        Pre-sorts crops by height internally to minimize padding.
        """
        if not crops:
            return []
            
        # Optimization: Pre-sort crops by height to minimize padding waste in batches
        sorted_indices = sorted(range(len(crops)), key=lambda k: crops[k].shape[0])
        sorted_crops = [crops[i] for i in sorted_indices]
        
        # Output buffer
        results_sorted = []
        
        for crop in sorted_crops:
            # We call OCR on each crop. In reality, paddleocr's .ocr() acts on full images 
            # and does det+rec. For tight crops (where we already detected the text block), 
            # we can skip DET and do REC only to save time if the block is just a single line.
            # But paragraphs have multiple lines, so we might need DET+REC inside the crop.
            res = self.ocr.ocr(crop, cls=False, det=True, rec=True)
            
            full_text = []
            min_conf = 1.0
            
            if res and res[0] is not None:
                lines = res[0]
                # Sort lines top-to-bottom within the crop
                lines = sorted(lines, key=lambda l: l[0][0][1])  # l[0] is bbox, l[0][0] is top-left, [1] is Y
                
                for line in lines:
                    box = line[0]
                    txt, conf = line[1]
                    full_text.append(txt)
                    if conf < min_conf:
                        min_conf = float(conf)
            
            text_str = "\n".join(full_text)
            
            results_sorted.append(OCRResult(
                text=text_str,
                confidence=min_conf if full_text else 0.0,
                low_confidence=(min_conf < 0.4 and len(full_text) > 0)
            ))
            
        # Restore original order
        results = [None] * len(crops)
        for i, original_idx in enumerate(sorted_indices):
            results[original_idx] = results_sorted[i]
            
        return results

    def warmup(self):
        dummy_batch = np.zeros((48, 200, 3), dtype=np.uint8)
        self.recognize_batch([dummy_batch])
