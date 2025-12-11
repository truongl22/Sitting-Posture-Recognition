# Sitting Posture Recognition System

A real-time computer vision system  detect posture in real time using a webcam, provides immediate visual feedback, and, alerts users after sustained poor posture


## Intructions

1. Clone or navigate to the project directory

2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Pick model you want to train:

Train a CNN model using transfer learning (ResNet18/MobileNetV2):

```bash
python train.py --epochs 20 --batch_size 32 --lr 0.001 --model_name resnet18
``` 
Train Pose-Based Model using MediaPipe pose features:

```bash
python train_pose.py --epochs 50 --batch_size 32 --lr 0.001
```

4. Pick the application you want

For real-time posture detection using pose features: (Recommend)

```bash
python inference_webcam_pose.py --model_path checkpoints/best_pose_model.pth --hidden_dims 128 64
```

For real-time posture detection using the trained CNN:

```bash
python inference_webcam.py --model_path checkpoints/best_model.pth --model_name resnet18
```

- Press `q` to quit