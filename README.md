# Dental Cavity Detection (YOLO11)

Real-time dental cavity detection using fine-tuned YOLO11s (ANN terminal project).
The model is fine-tuned on the CAV-TEE Research Team dataset (Roboflow, CC BY 4.0) with 2 classes: cavity and normal.

## Files
- Dental_Cavity_YOLO11_Colab.ipynb: training, evaluation and failure-analysis notebook
- realtime_webcam.py: real-time webcam/video demo with live dashboard
- best.pt: trained weights (best checkpoint)
- cavity_results/: training outputs (metrics, curves, confusion matrices, previews)
- demo_output_h264.mp4: demo video produced by the deployed pipeline

## Run the demo
pip install ultralytics opencv-python
python realtime_webcam.py --weights best.pt

Press q to quit the live window.
