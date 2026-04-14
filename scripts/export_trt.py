from ultralytics import YOLO
import sys
import os

def export_yolo_to_trt(model_path="models/doclayout_yolo.pt", output_dir="models/"):
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run download_models.py first.")
        sys.exit(1)
        
    print(f"Loading {model_path} for TensorRT FP16 Export...")
    model = YOLO(model_path)
    
    try:
        # Dynamic batched FP16 TRT engine export
        output_path = model.export(
            format='engine', 
            workspace=2,      # GiB
            half=True,        # FP16
            dynamic=True,     # Dynamic batch sizes
            imgsz=1024,
            batch=4,          # Opt batch size
            simplify=True
        )
        
        # Typically saved as doclayout_yolo.engine in same dir
        expected_output = model_path.replace('.pt', '.engine')
        target_output = os.path.join(output_dir, 'doclayout_yolo_fp16.engine')
        
        if os.path.exists(expected_output):
            os.rename(expected_output, target_output)
            print(f"Successfully exported TRT engine to: {target_output}")
        else:
            print(f"Export succeeded but engine output path mapped differently: {output_path}")
            
    except Exception as e:
        print(f"TRT Export failed. Ensure TensorRT is correctly installed. Error: {e}")
        
if __name__ == "__main__":
    export_yolo_to_trt()
