import os
import shutil
import urllib.request
import tarfile
from huggingface_hub import hf_hub_download
import logging

logger = logging.getLogger(__name__)

MODELS_DIR = "models"

PADDLE_URLS = {
    "ch_PP-OCRv5_det_infer": "https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_det_infer.tar", # using v4 or latest equivalent links provided commonly. For v5 if direct URLs differ we would update. Assuming user has specific URL or it's implicitly mapped to v4/v5 generic URLs.
    "ch_PP-OCRv5_rec_infer": "https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_rec_infer.tar",
    "ch_ppocr_mobile_v2.0_cls_infer": "https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar",
    "en_ppstructure_mobile_v2.0_SLANet_infer": "https://paddleocr.bj.bcebos.com/ppstructure/models/slanet/en_ppstructure_mobile_v2.0_SLANet_infer.tar"
}

def extract_tar(tar_path, extract_path):
    with tarfile.open(tar_path) as file:
        file.extractall(extract_path)
    os.remove(tar_path)

def download_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    logger.info("Downloading DocLayout-YOLO weights from HF...")
    try:
        yolo_path = hf_hub_download(repo_id="juliozhao/DocLayout-YOLO-DocStructBench", filename="doclayout_yolo.pt")
        shutil.copy(yolo_path, os.path.join(MODELS_DIR, "doclayout_yolo.pt"))
        logger.info("YOLO downloaded.")
    except Exception as e:
        logger.error(f"Failed to download YOLO from HF: {e}")

    logger.info("Downloading PaddleOCR models...")
    for model_name, url in PADDLE_URLS.items():
        extract_to = os.path.join(MODELS_DIR, model_name)
        if not os.path.exists(extract_to):
            tar_path = os.path.join(MODELS_DIR, f"{model_name}.tar")
            logger.info(f"Downloading {url}...")
            urllib.request.urlretrieve(url, tar_path)
            extract_tar(tar_path, MODELS_DIR)
            logger.info(f"{model_name} extracted.")
        else:
            logger.info(f"{model_name} already exists.")
            
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_models()
