import argparse
import cv2
import torch
import numpy as np
import time
import sys
from pathlib import Path
from models.pose_model import PoseFeatureExtractor, create_pose_model


class PosePostureDetector:

    def __init__(self, model_path: str, hidden_dims: list = [128, 64], device: str = 'cpu',
                 bad_threshold_frames: int = 30):
        self.device = torch.device(device)
        self.bad_threshold_frames = bad_threshold_frames
        self.feature_extractor = PoseFeatureExtractor()
        print(f"Loading model from {model_path}")
        self.model = create_pose_model(
            input_dim=109,
            hidden_dims=hidden_dims,
            num_classes=2,
            device=self.device
        )

        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()
        print("Model loaded successfully!")
        self.bad_frame_count = 0
        self.frame_times = []

    def predict(self, frame):
        features = self.feature_extractor.extract_features(frame)

        if features is None:
            return None, 0.0

        features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        features_tensor = features_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(features_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            class_idx = predicted.item()
            confidence_score = confidence.item()
            return class_idx, confidence_score

    def draw_overlay(self, frame, prediction: int, confidence: float, show_warning: bool = False,
                     pose_detected: bool = True):
        h, w = frame.shape[:2]

        if not pose_detected:
            color = (0, 165, 255)
            text = "NO POSE DETECTED"
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(frame, text, (20, 40), font, 1.0, color, 2)
            return frame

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

        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )
        cv2.rectangle(
            frame, (10, 10), (text_width + 30, text_height + 40),
            (0, 0, 0), -1
        )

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
            cv2.putText(frame, fps_text, (w - 150, 30), font, 0.6, (255, 255, 255), 1)

        return frame

    def run(self, camera_id: int = 0):
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("\nStarting pose-based posture detection")
        print("Press 'q' to quit")

        try:
            while True:
                start_time = time.time()
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame")
                    break

                prediction, confidence = self.predict(frame)
                pose_detected = (prediction is not None)

                if pose_detected:
                    show_warning = (self.bad_frame_count >= self.bad_threshold_frames)
                    frame = self.draw_overlay(frame, prediction, confidence, show_warning, True)

                    if show_warning and self.bad_frame_count == self.bad_threshold_frames:
                        try:
                            print("\a", end='', flush=True)
                        except:
                            pass
                else:
                    frame = self.draw_overlay(frame, 0, 0.0, False, False)

                elapsed = time.time() - start_time
                self.frame_times.append(elapsed)
                if len(self.frame_times) > 100:
                    self.frame_times.pop(0)

                cv2.imshow('Pose-Based Posture Recognition', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Real-time pose-based posture recognition')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained pose model checkpoint')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128, 64],
                        help='Hidden layer dimensions (must match training)')
    parser.add_argument('--camera_id', type=int, default=0,
                        help='Camera device ID')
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
        print("Please train a pose model first using train_pose.py")
        sys.exit(1)

    detector = PosePostureDetector(model_path=args.model_path, hidden_dims=args.hidden_dims,
                                   device=device, bad_threshold_frames=args.bad_threshold)
    detector.run(camera_id=args.camera_id)


if __name__ == '__main__':
    main()
