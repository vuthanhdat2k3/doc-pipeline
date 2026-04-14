import numpy as np
import logging
from typing import List
from .schemas import Detection
from .gpu_utils import timed_cuda_op
import importlib

logger = logging.getLogger(__name__)

class LayoutDetector:
    def __init__(self, model_engine_path: str, imgsz: int = 1024, conf_thres: float = 0.25, iou_thres: float = 0.45):
        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.model = None
        
        try:
            # We use ultralytics to load the TRT engine or PyTorch pt
            from ultralytics import YOLO
            self.model = YOLO(model_engine_path, task='detect')
            logger.info(f"Loaded layout model from {model_engine_path}")
        except Exception as e:
            logger.error(f"Failed to load layout model: {e}")
            raise
            
        # DocLayout-YOLO label mapping (depends on specific DocStructBench export)
        self.names = self.model.names if hasattr(self.model, 'names') else {
            0: 'title', 1: 'text', 2: 'table', 3: 'figure', 4: 'caption', 5: 'header', 6: 'footer'
        }

    @timed_cuda_op("YOLO_Layout_Detection")
    def batch_detect(self, images: List[np.ndarray], angle_hints: List[dict] = None) -> List[List[Detection]]:
        """
        angle_hints: optional list of dictionaries per page giving native text angle metadata.
        """
        results = []
        if not images:
            return results

        # Run inference using Ultralytics YOLO TRT
        preds = self.model.predict(
            source=images, 
            imgsz=self.imgsz, 
            conf=self.conf_thres, 
            iou=self.iou_thres, 
            verbose=False,
            device='cuda:0'
        )

        for i, pred in enumerate(preds):
            page_detections = []
            boxes = pred.boxes
            if boxes is None:
                results.append([])
                continue
                
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            
            hints = angle_hints[i] if angle_hints and len(angle_hints) > i else {}
            
            for j in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[j]
                c = float(conf[j])
                label_id = int(cls[j])
                label = self.names.get(label_id, 'text')
                
                # Check for angle hints by checking if bbox overlaps with native text dict hints
                # Simplified strategy: default angle_hint = None. We'll populate if we find intersection
                assigned_angle = None
                
                # ... Optional: matching logic for angle hint with boxes
                
                det = Detection(
                    type=label,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=c,
                    angle_hint=assigned_angle
                )
                page_detections.append(det)
                
            results.append(page_detections)
            
        return results

    def warmup(self):
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.batch_detect([dummy] * 3)
