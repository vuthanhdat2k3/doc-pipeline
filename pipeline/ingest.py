import fitz  # PyMuPDF
import numpy as np
import logging
from typing import Generator, Tuple, Union
from pathlib import Path

logger = logging.getLogger(__name__)

def render_pdf_pages(pdf_path: Union[str, Path], dpi: int = 150) -> Generator[Tuple[int, np.ndarray, float], None, None]:
    """
    Renders PDF pages to RGB numpy arrays (H, W, 3) in uint8 using a generator pattern.
    Applies coarse rotation correction based on metadata page rotation (0/90/180/270).
    
    Returns:
        Generator yielding (page_num, image_array, applied_coarse_rotation)
    """
    pdf_path = str(pdf_path)
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Failed to open PDF {pdf_path}: {e}")
        raise

    # Adjust DPI to zoom factor
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        rotation = page.rotation
        
        # We want to apply rotation correction if metadata exists.
        # PyMuPDF's get_pixmap usually handles metadata rotation if we leave it,
        # but to be explicit and control it, we can force rotation or just let fitz handle it.
        # We will let fitz render using its current rotation matrix which includes page.rotation.
        # But we must track what angle was in the metadata to possibly return it, or 
        # we can just zero it out and ensure it renders upright.
        
        # Setting rotation to 0 to get the raw un-rotated page, then applying matrix 
        # is one way. However, PyMuPDF get_pixmap(matrix=mat) will naturally render it 
        # in its upright metadata orientation. So we just track what it was.
        
        pix = page.get_pixmap(matrix=mat, alpha=False)
        
        # Convert to numpy array
        # pix.samples provides flat image data
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        
        if pix.n == 1:
            # Grayscale to RGB
            img = np.stack([img.squeeze(-1)] * 3, axis=-1)
        elif pix.n == 4: # CMYK
            # Highly unusual for alpha=False but just in case
            pass 
        
        # RGB is expected
        yield page_num, img, float(rotation)
        
    doc.close()

def extract_angle_hints(pdf_path: Union[str, Path]) -> dict:
    """
    Extracts explicit rotation hints from PDF text layer if available.
    Returns a dictionary mapping page_num -> list of (bbox, angle)
    bbox is in unscaled PDF coordinates (must scale by DPI for AABB mapping).
    """
    hints = {}
    doc = fitz.open(str(pdf_path))
    for page_num in range(len(doc)):
        page_hints = []
        try:
            page_dict = page.get_text("rawdict")
            for block in page_dict.get("blocks", []):
                if "lines" in block:
                    for line in block["lines"]:
                        # line["dir"] holds direction vector (cosine, sine)
                        # angle = atan2(sine, cosine)
                        dir_tuple = line.get("dir", (1.0, 0.0))
                        cos_a, sin_a = dir_tuple
                        angle = np.degrees(np.arctan2(sin_a, cos_a))
                        if abs(angle) > 0.5:
                            bbox = line.get("bbox")
                            page_hints.append((bbox, angle))
        except Exception:
            pass
        hints[page_num] = page_hints
    doc.close()
    return hints
