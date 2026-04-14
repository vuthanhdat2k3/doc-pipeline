import logging
import numpy as np
from bs4 import BeautifulSoup
from .schemas import TableResult, CellResult
from .gpu_utils import timed_cuda_op

logger = logging.getLogger(__name__)

class TableParser:
    def __init__(self, slanet_model_dir: str, dict_path: str):
        try:
            from paddleocr import PPStructure
            
            # Init PPStructure specifically targeting SLANet+ tables
            # We only want table_engine
            self.table_engine = PPStructure(
                show_log=False,
                layout=False, # We use YOLO
                table=True,
                ocr=True,
                use_gpu=True,
                table_model_dir=slanet_model_dir,
                table_char_dict_path=dict_path,   # Dict for structure
                rec_char_dict_path=dict_path      # Dict for contents OCR
            )
            logger.info("Initialized PP-StructureV3 Table Engine.")
        except Exception as e:
            logger.error(f"Failed to load Table Parser: {e}")
            raise
            
    def _parse_html_to_cells(self, html_str: str) -> list[CellResult]:
        """
        Naive BS4 parser to extract simple row/col spans from basic exported HTML
        Because TableResult expects cell level coordinates which PP-Structure natively returns in res['res']
        """
        soup = BeautifulSoup(html_str, 'html.parser')
        cells = []
        for tds in soup.find_all('td'):
            colspan = int(tds.get('colspan', 1))
            rowspan = int(tds.get('rowspan', 1))
            cells.append(CellResult(
                row_span=rowspan,
                col_span=colspan,
                bbox=(0.0, 0.0, 0.0, 0.0), # To be mapped downstream
                text=tds.get_text().strip()
            ))
        return cells

    @timed_cuda_op("Table_Parsing")
    def parse_table(self, crop: np.ndarray) -> TableResult:
        try:
            res = self.table_engine(crop)
            if not res:
                return TableResult(html="", cells=[], confidence=0.0)
                
            # Parse PPStructure output
            html_str = ""
            for region in res:
                if region['type'] == 'table':
                    html_str = region['res']['html']
                    break
                    
            if not html_str:
                return TableResult(html="", cells=[], confidence=0.0)
                
            cells = self._parse_html_to_cells(html_str)
            
            return TableResult(
                html=html_str,
                cells=cells,
                confidence=0.85 # Heuristic, could extract from tokens
            )
            
        except Exception as e:
            logger.warning(f"Table parsing failed fallback to degraded OCR: {e}")
            return TableResult(html="", cells=[], confidence=0.0)

    def warmup(self):
        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        self.parse_table(dummy)
