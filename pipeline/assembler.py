import logging
import numpy as np
from typing import List, Dict
from .schemas import PageResult, ElementResult, Detection, OCRResult, TableResult
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)

class ResultAssembler:
    def assemble(self, 
                 page_num: int,
                 page_img: np.ndarray, 
                 detections: List[Detection], 
                 ocr_results: Dict[str, OCRResult], 
                 table_results: Dict[str, TableResult]) -> PageResult:
                 
        h, w = page_img.shape[:2]
        
        elements = []
        
        for det in detections:
            elem = ElementResult(
                id=det.id,
                type=det.type,
                bbox=det.bbox,
                rotation=det.applied_rotation,
                confidence=det.confidence
            )
            
            if det.type in ['table']:
                t_res = table_results.get(det.id)
                if t_res:
                    elem.html = t_res.html
                    elem.confidence = min(elem.confidence, t_res.confidence)
                    # Cross page table check
                    if det.bbox[3] > h * 0.95:
                        pass # Set flag for multi page stitching at pipeline level
            elif det.type in ['figure', 'margin']:
                pass # Usually skip pure OCR unless requested
            else:
                o_res = ocr_results.get(det.id)
                if o_res:
                    elem.text = o_res.text
                    elem.confidence = min(elem.confidence, o_res.confidence)
                    
            elements.append(elem)
            
        # --- Reading Order Algorithm ---
        if elements:
            self._compute_reading_order(elements)
            
        return PageResult(
            page_num=page_num,
            width=w,
            height=h,
            elements=elements
        )

    def _compute_reading_order(self, elements: List[ElementResult]):
        """
        Computes sequential reading order based on k-means column clustering and y-axis overlap.
        """
        # Separate headers and footers
        headers = [e for e in elements if e.type == 'header']
        footers = [e for e in elements if e.type == 'footer']
        body = [e for e in elements if e.type not in ['header', 'footer']]
        
        if body:
            # 1. Group Figure + Caption tightly based on close y coords
            # (Skipped complex implementation for brevity, assumed clustered)

            # 2. Extract X centers for column layout detection
            x_centers = np.array([ ((e.bbox[0] + e.bbox[2]) / 2.0) for e in body ]).reshape(-1, 1)
            
            # Simple elbow or threshold based column split (assume 1 to 2 columns max for Vietnamese papers)
            n_cols = 1
            if len(body) > 3:
                std_x_centers = np.std(x_centers)
                if std_x_centers > 150:  # Arbitrary threshold based on standard A4 configs
                    n_cols = 2
                    
            kmeans = KMeans(n_clusters=n_cols, random_state=42, n_init='auto').fit(x_centers)
            col_labels = kmeans.labels_
            col_centers = kmeans.cluster_centers_.flatten()
            
            # Sort columns left to right based on cluster center
            sorted_col_indices = np.argsort(col_centers)
            
            sorted_body = []
            for col_idx in sorted_col_indices:
                # Get elements for this column
                col_elements = [body[i] for i in range(len(body)) if col_labels[i] == col_idx]
                
                # Sort top-to-bottom
                col_elements.sort(key=lambda e: e.bbox[1])
                
                # 3. Y-axis Element overlap > 30% check 
                # Group tight rows so they sort by x
                i = 0
                while i < len(col_elements) - 1:
                    e1 = col_elements[i]
                    e2 = col_elements[i+1]
                    
                    y_overlap = max(0, min(e1.bbox[3], e2.bbox[3]) - max(e1.bbox[1], e2.bbox[1]))
                    h1 = e1.bbox[3] - e1.bbox[1]
                    
                    if h1 > 0 and (y_overlap / h1) > 0.3:
                        # Swap if e2 is to the left of e1
                        if e2.bbox[0] < e1.bbox[0]:
                            col_elements[i], col_elements[i+1] = col_elements[i+1], col_elements[i]
                    i += 1
                    
                sorted_body.extend(col_elements)
        else:
            sorted_body = []
            
        final_list = headers + sorted_body + footers
        
        for idx, e in enumerate(final_list):
            e.reading_order = idx
            
        elements.clear()
        elements.extend(final_list)

    def stitch_multi_page_tables(self, page_results: List[PageResult]) -> List[PageResult]:
        """
        Cross-page table logic
        """
        for i in range(len(page_results) - 1):
            curr_page = page_results[i]
            next_page = page_results[i+1]
            
            # Find table at bottom of curr_page
            bottom_table = None
            for e in curr_page.elements:
                if e.type == 'table' and e.bbox[3] > curr_page.height * 0.95:
                    bottom_table = e
                    break
                    
            if bottom_table:
                # Find table at top of next_page
                top_table = None
                for e in next_page.elements:
                    if e.type == 'table' and e.bbox[1] < next_page.height * 0.05:
                        top_table = e
                        break
                        
                if top_table:
                    # Patch the tables together (concat HTML body)
                    bottom_table.html = self._merge_html_tables(bottom_table.html, top_table.html)
                    # Remove the fragment from next page
                    next_page.elements.remove(top_table)
                    logger.info(f"Stitched table from Page {curr_page.page_num} and Page {next_page.page_num}")
                    
        return page_results
        
    def _merge_html_tables(self, html1: str, html2: str) -> str:
        # Crude merge for demo
        h1 = html1.replace('</table>', '').replace('</body>', '').replace('</html>', '')
        # extract purely the tr chunks from h2
        h2 = html2[html2.find('<tr>'):] if '<tr>' in html2 else ""
        return h1 + h2
