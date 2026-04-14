import time
import numpy as np
from pipeline import DocumentPipeline
from pipeline.gpu_utils import vram_usage
import logging

def benchmark():
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("Benchmark")
    
    pipe = DocumentPipeline()
    logger.info("Warming up models...")
    pipe.warmup()
    
    # Generate 100 dummy pages to simulate memory patterns and throughput
    num_pages = 20
    test_img = np.random.randint(200, 255, (1654, 1170, 3), dtype=np.uint8) # ~A4 size at 150dpi
    
    logger.info(f"Starting benchmark for {num_pages} pages...")
    start_time = time.time()
    
    latencies = []
    
    for i in range(num_pages):
        t0 = time.time()
        # Processing image directly using process_image to omit PyMuPDF time for pure GPU test
        # We can also test process_pdf if we generate a temp pdf
        pipe.process_image(test_img, page_num=i)
        t1 = time.time()
        latencies.append((t1 - t0) * 1000)
    
    total_time = time.time() - start_time
    throughput = num_pages / total_time
    
    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)
    peak_vram = vram_usage()
    
    print("\n" + "="*50)
    print("BENCHMARK RESULTS")
    print("="*50)
    print(f"Total Pages Processed : {num_pages}")
    print(f"Total Time (s)        : {total_time:.2f}")
    print(f"Throughput (pages/sec): {throughput:.2f}")
    print(f"Latency P50 (ms)      : {p50:.2f}")
    print(f"Latency P95 (ms)      : {p95:.2f}")
    print(f"Latency P99 (ms)      : {p99:.2f}")
    print(f"Peak VRAM (GB)        : {peak_vram}")
    print("="*50)

if __name__ == "__main__":
    benchmark()
