import uuid
from typing import List, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field

class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

class Detection(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: str # 'text','title','table','figure','caption','header','footer'
    bbox: Tuple[float, float, float, float]
    confidence: float
    angle_hint: Optional[float] = None
    applied_rotation: float = 0.0

class OCRResult(BaseModel):
    text: str
    confidence: float
    char_boxes: Optional[List[Tuple[float, float, float, float]]] = None
    low_confidence: bool = False

class CellResult(BaseModel):
    row_span: int
    col_span: int
    bbox: Tuple[float, float, float, float]
    text: str = ""

class TableResult(BaseModel):
    html: str
    cells: List[CellResult]
    confidence: float
    continues_on_next_page: bool = False

class ElementResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    id: str
    type: str
    bbox: Tuple[float, float, float, float]  # x1,y1,x2,y2
    rotation: float
    text: str = ""
    html: str = ""
    confidence: float
    reading_order: int = -1

class PageResult(BaseModel):
    page_num: int
    width: int
    height: int
    elements: List[ElementResult]
