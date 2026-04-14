import pytest
import numpy as np
from pipeline.schemas import Detection, PageResult, ElementResult
from pipeline.assembler import ResultAssembler

def test_reading_order_assembler():
    assembler = ResultAssembler()
    # Dummy elements out of order
    dets = [
        Detection(id="1", type="text", bbox=(10, 10, 100, 50), confidence=0.9),  # Top
        Detection(id="2", type="text", bbox=(10, 80, 100, 120), confidence=0.9), # Bottom
        Detection(id="3", type="text", bbox=(10, 50, 100, 80), confidence=0.9)   # Middle
    ]
    res = assembler.assemble(1, np.zeros((200, 200, 3)), dets, {}, {})
    
    # After kmeans reading order, should be top->bottom for exactly same X coord
    assert res.elements[0].id == "1"
    assert res.elements[1].id == "3" 
    assert res.elements[2].id == "2"

def test_multi_page_table_stitch():
    assembler = ResultAssembler()
    p1 = PageResult(page_num=1, width=800, height=1000, elements=[
        ElementResult(id="t1", type="table", bbox=(50, 960, 400, 1000), rotation=0, html="<table><body><tr><td>H1</td></tr>", confidence=0.9)
    ])
    p2 = PageResult(page_num=2, width=800, height=1000, elements=[
        ElementResult(id="t2", type="table", bbox=(50, 0, 400, 40), rotation=0, html="<table><body><tr><td>H2</td></tr></body></table>", confidence=0.9)
    ])
    
    stitched = assembler.stitch_multi_page_tables([p1, p2])
    
    assert len(stitched[0].elements) == 1
    assert "<tr><td>H2</td></tr>" in stitched[0].elements[0].html
    assert len(stitched[1].elements) == 0 # second fragment is gone
