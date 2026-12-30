ARK Fresher Selection Tasks (2.1 – 2.3)

Author: Shubir Singh
Google Drive Archive (Reports, Videos & Raw Media): (https://drive.google.com/drive/folders/1wWW0aCT-cW_QJWCNjEROVFC8qH3DzYui?usp=sharing)

Repository Contents


Task 2.1 — ResNet Paper Summary

• Task_2_1_Report.pdf / Task_2_1_Report.tex: Technical summary of Deep Residual Learning for Image Recognition (degradation problem, identity skip connections, architecture scaling, and object detection backbones).
• residual_block.jpg: Residual block architecture diagram.

Task 2.2 — Real-Time 7-Segment Digital Meter Reader

• Task_2_2_Report.pdf / Task_2_2_Report.tex: Report detailing the two-state hybrid pipeline (YOLO11n INT8 TFLite localization + OpenCV Otsu segment sampling with auto-recovery).
• train.py & inference.py: Model training and real-time inference scripts.
• best_int8.tflite: Quantized INT8 TFLite weights (3.02 MB).
• results.png: Training and validation performance curves.

Task 2.3 — Optical Flow Tracking, Collision Prediction & Feature Mapping

• Task_2_3_Report.pdf / Task_2_3_Report.tex: Full mathematical derivation, parameter analysis, failure modes, and unified code appendix.
• task_2_3_main.py: Unified script executing sparse iterative Lucas-Kanade optical flow, dual-subject trajectory tracking, linear collision forecasting, and ORB feature mapping.
• Outputs & Intermediate Data:
	• flow vectors.mp4 & flow_vectors_sample.png: Frame-to-frame velocity vector visualization.
	• trajectories.mp4: Separated left/right subject centroid trajectories across scene transitions.
	• collision plot.png & collision frame.png: Linear regression extrapolation predicting impact at (453.8, 288.0).
	• feature mapping.png: Cross-checked ORB keypoint correspondences across zoom/scale changes.
	• charge_left.npy & charge_right.npy: Saved sprint trajectory coordinate arrays.

Quick Start (Task 2.3)

Place Optical Flow Task.mp4 in the root directory and run:
bash
pip install opencv-python numpy matplotlib
python task_2_3_main.py
