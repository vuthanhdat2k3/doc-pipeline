import yaml
import logging
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Union, List

# Imports
from .schemas import PageResult
from .gpu_utils import CUDAStreamManager, warmup_models
from .ingest import render_pdf_pages, extract_angle_hints
from .layout import LayoutDetector
from .orientation import OrientationCorrector
from .ocr import OCREngine
from .table import TableParser
from .assembler import ResultAssembler
import cv2

logger = logging.getLogger(__name__)

class DocumentPipeline:
    def __init__(self, config_path: str = "configs/pipeline.yaml"):
        # Load Config
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)
            
        logging.basicConfig(level=logging.INFO)
            
        self.stream_manager = CUDAStreamManager()
        self.thread_pool = ThreadPoolExecutor(max_workers=4) # CPU-bound overlap
        
        paths = self.cfg["paths"]
        
        # Init models ONE-TIME
        self.layout_det = LayoutDetector(
            model_engine_path=paths["layout_engine"],
            imgsz=self.cfg["layout_imgsz"],
            conf_thres=self.cfg["layout_conf_threshold"],
            iou_thres=self.cfg["layout_iou_threshold"]
        )
        
        self.orientation = OrientationCorrector(
            cls_model_dir=paths["cls_model_dir"],
            min_angle=self.cfg["orientation_min_angle"],
            conf_threshold=self.cfg["orientation_confidence_threshold"]
        )
        
        self.ocr = OCREngine(
            det_model_dir=paths["det_model_dir"],
            rec_model_dir=paths["rec_model_dir"],
            rec_char_dict_path=paths["vi_dict"],
            batch_size=self.cfg["ocr_batch_size"]
        )
        
        self.table = TableParser(
            slanet_model_dir=paths["slanet_model_dir"],
            dict_path=paths["vi_dict"] # Approximate
        )
        
        self.assembler = ResultAssembler()
        
    def warmup(self):
        warmup_models(self.layout_det, self.ocr, self.table)

    def process_pdf(self, path: Union[str, Path], batch_size: int = 4) -> List[PageResult]:
        logger.info(f"Processing PDF: {path}")
        
        # Generator overlap pattern
        page_generator = render_pdf_pages(path, dpi=self.cfg["dpi"])
        # hints mapping from native pdf
        angle_hints = extract_angle_hints(path)
        
        all_results = []
        
        # Process serially for the code (thread pool usually loops internally or runs parallel batches)
        for page_num, img, coarse_rot in page_generator:
            res = self.process_image(img, angle_hints.get(page_num, []), page_num)
            all_results.append(res)
            
        # Stitch
        all_results = self.assembler.stitch_multi_page_tables(all_results)
        
        return all_results

    def process_image(self, img: np.ndarray, page_hints: list = [], page_num: int = 0) -> PageResult:
        # Layout
        dets_batch = self.layout_det.batch_detect([img], [page_hints])
        detections = dets_batch[0] if dets_batch else []
        
        ocr_inputs = []
        ocr_det_ids = []
        table_inputs = []
        table_det_ids = []
        
        # Crop logic
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            
            # Apply padding bounds check
            pad = 5
            x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
            x2 = min(img.shape[1], x2 + pad); y2 = min(img.shape[0], y2 + pad)
            
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
                
            # Orientation verification
            force_cls = False
            if det.angle_hint is None:
                force_cls = True
            elif abs(det.angle_hint) > self.cfg["orientation_min_angle"]:
                force_cls = True
            elif det.type in ['table', 'title']:
                force_cls = True
                
            corrected_crop, applied_angle = self.orientation.correct_crop(crop, force_cls=force_cls)
            det.applied_rotation = applied_angle
            
            if det.type == 'table':
                table_inputs.append(corrected_crop)
                table_det_ids.append(det.id)
            elif det.type in ['title', 'text', 'header', 'footer']:
                ocr_inputs.append(corrected_crop)
                ocr_det_ids.append(det.id)
                
        # Batch recognition runs over corrected crops
        # Here we could use threadpool to run Table and OCR in parallel since they use diff models.
        future_ocr = self.thread_pool.submit(self.ocr.recognize_batch, ocr_inputs)
        future_table = self.thread_pool.submit(lambda: [self.table.parse_table(c) for c in table_inputs])
        
        ocr_batch_res = future_ocr.result()
        table_batch_res = future_table.result()
        
        # Dictionary mappings
        ocr_map = {det_id: res for det_id, res in zip(ocr_det_ids, ocr_batch_res)}
        table_map = {det_id: res for det_id, res in zip(table_det_ids, table_batch_res)}
        
        # Assemble
        page_res = self.assembler.assemble(
            page_num=page_num,
            page_img=img,
            detections=detections,
            ocr_results=ocr_map,
            table_results=table_map
        )
        return page_res
