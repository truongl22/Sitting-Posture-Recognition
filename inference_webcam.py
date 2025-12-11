import argparse
import cv2
import torch
import numpy as np
from PIL import Image
import time
import sys
from pathlib import Path

from models.posture_model import create_model
from utils import get_transforms


class PostureDetector:

    def __init__(self, model_path: str, model_name: str = 'resnet18', image_size: int = 224, device: str = 'cpu',
                 bad_threshold_frames: int = 30, fps: int = 30):
        self.device = torch.device(device)
        self.image_size = image_size
        self.bad_threshold_frames = bad_threshold_frames
        self.fps = fps

        print(f"Loading model from {model_path}...")
        self.model = create_model(
            num_classes=2,
            model_name=model_name,
            pretrained=False,
            device=self.device
        )

        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()
        print("Model loaded successfully!")

        _, self.transform = get_transforms(image_size, augment=False)
        self.bad_frame_count = 0
        self.last_prediction = None
        self.frame_times = []

    def preprocess_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        tensor = self.transform(pil_image)
        tensor = tensor.unsqueeze(0)
        return tensor.to(self.device)

    def predict(self, frame):
        with torch.no_grad():
            input_tensor = self.preprocess_frame(frame)
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            class_idx = predicted.item()
            confidence_score = confidence.item()
            return class_idx, confidence_score

    def draw_overlay(self, frame, prediction: int, confidence: float, show_warning: bool = False):
        h, w = frame.shape[:2]
        if prediction == 1:
            color = (0, 255, 0)
            text = "GOOD POSTURE"
            self.bad_frame_count = 0
        else:
            color = (0, 0, 255)
            text = "BAD POSTURE"
            self.bad_frame_count += 1

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(frame, (10, 10), (text_width + 30, text_height + 40), (0, 0, 0), -1)
        cv2.putText(frame, text, (20, 40), font, font_scale, color, thickness)

        conf_text = f"Confidence: {confidence:.2f}"
        cv2.putText(frame, conf_text, (20, 70), font, 0.6, (255, 255, 255), 1)

        if show_warning:
            warning_text = "FIX YOUR POSTURE!"
            warning_font_scale = 1.5
            warning_thickness = 3
            (warn_width, warn_height), _ = cv2.getTextSize(warning_text, font, warning_font_scale, warning_thickness)
            x = (w - warn_width) // 2
            y = h // 2
            cv2.rectangle(frame, (x - 20, y - warn_height - 20), (x + warn_width + 20, y + 20), (0, 0, 0), -1)
            cv2.putText(frame, warning_text, (x, y), font, warning_font_scale, (0, 0, 255), warning_thickness)
            timer_text = f"Bad for: {self.bad_frame_count} frames"
            cv2.putText(frame, timer_text, (20, h - 30), font, 0.7, (0, 0, 255), 2)

        if len(self.frame_times) > 0:
            avg_fps = 1.0 / np.mean(self.frame_times[-10:])
            fps_text = f"FPS: {avg_fps:.1f}"
            cv2.putText(
                frame, fps_text, (w - 150, 30),
                font, 0.6, (255, 255, 255), 1
            )

        return frame

    def run(self, camera_id: int = 0):
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("\nStarting real-time posture detection")
        print("Press 'q' to quit")

        try:
            while True:
                start_time = time.time()
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break

                prediction, confidence = self.predict(frame)
                self.last_prediction = prediction
                show_warning = (self.bad_frame_count >= self.bad_threshold_frames)
                frame = self.draw_overlay(frame, prediction, confidence, show_warning)
                elapsed = time.time() - start_time
                self.frame_times.append(elapsed)
                if len(self.frame_times) > 100:
                    self.frame_times.pop(0)
                cv2.imshow('Posture Recognition', frame)
                if show_warning and self.bad_frame_count == self.bad_threshold_frames:
                    try:
                        print("\a", end='', flush=True)
                    except:
                        pass
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Real-time posture recognition with webcam')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint (best_model.pth)')
    parser.add_argument('--model_name', type=str, default='resnet18',
                        choices=['resnet18', 'mobilenet_v2'],
                        help='Model architecture name')
    parser.add_argument('--camera_id', type=int, default=0,
                        help='Camera device ID (usually 0 for default)')
    parser.add_argument('--image_size', type=int, default=224,
                        help='Input image size')
    parser.add_argument('--bad_threshold', type=int, default=30,
                        help='Number of consecutive bad frames before warning')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda'],
                        help='Device to run inference on')

    args = parser.parse_args()

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    print(f"Using device: {device}")

    if not Path(args.model_path).exists():
        print(f"Error: Model file not found: {args.model_path}")
        print("Please train a model first using train.py")
        sys.exit(1)

    detector = PostureDetector(model_path=args.model_path, model_name=args.model_name,
                               image_size=args.image_size, device=device, bad_threshold_frames=args.bad_threshold)

    detector.run(camera_id=args.camera_id)

if __name__ == '__main__':
    main()
