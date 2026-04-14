import json
import argparse
from pathlib import Path
from pipeline import DocumentPipeline

def main():
    parser = argparse.ArgumentParser(description="Test PDF processing pipeline")
    parser.add_argument("--input", "-i", type=str, default="data/rotated_tables_clean.pdf", help="Path to input PDF")
    parser.add_argument("--output", "-o", type=str, default="output.json", help="Path to output JSON")
    parser.add_argument("--config", "-c", type=str, default="configs/pipeline.yaml", help="Path to pipeline config YAML")
    args = parser.parse_args()

    print(f"Initializing pipeline with config: {args.config}")
    pipeline = DocumentPipeline(config_path=args.config)
    
    print("Warming up models...")
    pipeline.warmup()
    
    print(f"Processing PDF: {args.input}")
    results = pipeline.process_pdf(args.input)
    
    output_data = []
    for page in results:
        # Compatibility with pydantic v2 and v1
        if hasattr(page, "model_dump"):
            page_dict = page.model_dump()
        else:
            page_dict = page.dict()
        output_data.append(page_dict)
        
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        
    print(f"Success! Processed {len(results)} pages.")
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
