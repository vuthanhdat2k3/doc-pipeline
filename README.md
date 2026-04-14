# Document Processing Pipeline (RTX 3060)

Production-grade document processing pipeline optimized for 12GB VRAM RTX 3060.
Handles multilingual PDFs and Vietnamese specific layouts, with skew detection (5-30 degrees) and cross-page table logic.

## Setup Instructions

### Environment Setup (Conda / Local)
```bash
conda create -n doc-pipeline python=3.10
conda activate doc-pipeline
pip install -r requirements.txt
```

### Model Downloads
The pipeline requires PaddleOCR and DocLayout-YOLO models. Download them locally:
```bash
python scripts/download_models.py
```

### TensorRT Export
Export DocLayout-YOLO to a FP16 TensorRT `.engine` file to maximize throughput:
```bash
python scripts/export_trt.py
```

## Usage Example

```python
import json
from pipeline import DocumentPipeline

# Initialize once (will run warm-ups internally)
pipe = DocumentPipeline("configs/pipeline.yaml")
pipe.warmup()

# Process document
results = pipe.process_pdf("tests/fixtures/sample_straight.pdf")

# Output Page Results to JSON
for page in results:
    print(page.model_dump_json(indent=2))
```

## Benchmarks
Run a benchmark to evaluate actual P50/P99 latencies, VRAM constraints, and Pages/Sec metrics.
```bash
python scripts/benchmark.py
```

## Architecture
- **Ingestion**: PyMuPDF -> NumPy generator. Extracts native PDF angle hints.
- **Layout**: DocLayout-YOLO (FP16 TRT Engine).
- **Orientation**: PP-OCRv5 `cls` + `cv2.minAreaRect` skew algorithm.
- **OCR**: PP-OCRv5 server side model with Vietnamese custom characters.
- **Assembler**: K-means reading order with column auto-detect and multi-page table stitches.
