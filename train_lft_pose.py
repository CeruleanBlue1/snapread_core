################################################################################
################################################################################
# Snapread: Quantification of Lateral Flow Tests 2025 - 2026
# Maintainers:
# nataliec
#
# Description:
# Script for refining YOLO11 model once data has been annotated and split.
#
# Tags:
#
################################################################################
################################################################################

from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    # Load pretrained pose model
    model = YOLO("yolo11n-pose.pt")

    # Train on your dataset
    model.train(
        data=r"C:*\full_annotated_lfts\lft_pose.yaml", # Path to where the YOLO
                                                       # YAML file is.
        epochs=100,
        imgsz=640,
        device=0,
        workers=0,
    )

if __name__ == "__main__":
    freeze_support()
    main()