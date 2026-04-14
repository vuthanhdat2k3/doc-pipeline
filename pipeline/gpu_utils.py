import torch
import time
import functools
import logging

logger = logging.getLogger(__name__)

class CUDAStreamManager:
    def __init__(self):
        self.compute_stream = torch.cuda.Stream()
        self.transfer_stream = torch.cuda.Stream()
    
    def synchronize(self):
        torch.cuda.synchronize()

def vram_usage() -> float:
    """Returns VRAM usage in GB"""
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    return round(allocated, 2)

def timed_cuda_op(name: str):
    """"Logs GPU time using torch.cuda.Event"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not torch.cuda.is_available():
                return func(*args, **kwargs)
                
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            start_event.record()
            result = func(*args, **kwargs)
            end_event.record()
            
            # Wait for the event to complete
            torch.cuda.synchronize()
            elapsed_time_ms = start_event.elapsed_time(end_event)
            logger.debug(f"[GPU Time] {name}: {elapsed_time_ms:.2f} ms")
            
            return result
        return wrapper
    return decorator

def warmup_models(layout_model, ocr_engine, table_parser):
    """
    3 dummy inference passes for YOLO layout stabilizing cuDNN.
    1 dummy batch for OCR.
    """
    logger.info("Warming up models...")
    
    with torch.cuda.stream(torch.cuda.Stream()):
        # Warm YOLO FP16
        dummy_layout = torch.zeros((1, 3, 1024, 1024), dtype=torch.float16, device='cuda')
        for _ in range(3):
            # Layout expects NHWC uint8 or specific input. 
            # This depends on wrapper logic. 
            # We will implement dummy tensor direct calls inside the wrappers, 
            # so here we just call the wrappers' warmup.
            pass
            
    if hasattr(layout_model, "warmup"):
        layout_model.warmup()
        
    if hasattr(ocr_engine, "warmup"):
        ocr_engine.warmup()
        
    if hasattr(table_parser, "warmup"):
        table_parser.warmup()
    
    torch.cuda.synchronize()
    logger.info("Warmup complete.")
