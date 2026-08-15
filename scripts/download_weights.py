import os
import urllib.request
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MEDSAM_URL = "https://github.com/bowang-lab/MedSAM/releases/download/v1.0/medsam_vit_b.pth"
TARGET_PATH = os.path.join(os.path.dirname(__file__), "medsam_vit_b.pth")

def download_medsam():
    if not os.path.exists(TARGET_PATH):
        logger.info(f"Downloading MedSAM weights from {MEDSAM_URL}...")
        urllib.request.urlretrieve(MEDSAM_URL, TARGET_PATH)
        logger.info(f"Successfully downloaded to {TARGET_PATH}")
    else:
        logger.info(f"Weights already exist at {TARGET_PATH}")

if __name__ == "__main__":
    download_medsam()
