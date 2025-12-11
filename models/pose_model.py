import numpy as np
import torch.nn as nn
import mediapipe as mp
from typing import List, Optional
import cv2


class PoseFeatureExtractor:

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

    def extract_keypoints(self, image: np.ndarray) -> Optional[np.ndarray]:
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return None

        keypoints = []
        for landmark in results.pose_landmarks.landmark:
            keypoints.extend([landmark.x, landmark.y, landmark.z])

        return np.array(keypoints, dtype=np.float32)

    def calculate_angles(self, keypoints: np.ndarray) -> np.ndarray:
        if keypoints is None or len(keypoints) < 33 * 3:
            return np.zeros(10, dtype=np.float32)

        kp = keypoints.reshape(33, 3)

        angles = []

        try:
            left_shoulder = kp[11]
            right_shoulder = kp[12]
            nose = kp[0]
            neck_angle = self._angle_between_vectors(left_shoulder[:2] - nose[:2], right_shoulder[:2] - nose[:2])
            angles.append(neck_angle)
            shoulder_angle = self._angle_between_vectors(right_shoulder[:2] - left_shoulder[:2], np.array([1, 0]))
            angles.append(shoulder_angle)

            left_hip = kp[23]
            right_hip = kp[24]
            hip_mid = (left_hip + right_hip) / 2
            shoulder_mid = (left_shoulder + right_shoulder) / 2
            back_angle = self._angle_between_vectors(hip_mid[:2] - shoulder_mid[:2], np.array([0, 1]))
            angles.append(back_angle)

            left_elbow = kp[13]
            left_shoulder_elbow_angle = self._angle_between_vectors(
                left_elbow[:2] - left_shoulder[:2],
                left_hip[:2] - left_shoulder[:2]
            )
            angles.append(left_shoulder_elbow_angle)

            right_elbow = kp[14]
            right_shoulder_elbow_angle = self._angle_between_vectors(
                right_elbow[:2] - right_shoulder[:2],
                right_hip[:2] - right_shoulder[:2]
            )
            angles.append(right_shoulder_elbow_angle)

            left_knee = kp[25]
            right_knee = kp[26]

            left_hip_knee_angle = self._angle_between_vectors(
                left_knee[:2] - left_hip[:2],
                np.array([0, 1])
            )
            angles.append(left_hip_knee_angle)

            right_hip_knee_angle = self._angle_between_vectors(
                right_knee[:2] - right_hip[:2],
                np.array([0, 1])
            )
            angles.append(right_hip_knee_angle)

            torso_angle = self._angle_between_vectors(
                shoulder_mid[:2] - hip_mid[:2],
                np.array([0, 1])
            )
            angles.append(torso_angle)

            head_angle = self._angle_between_vectors(
                nose[:2] - shoulder_mid[:2],
                np.array([0, 1])
            )
            angles.append(head_angle)

            posture_score = np.linalg.norm(shoulder_mid[:2] - hip_mid[:2])
            angles.append(posture_score)

        except (IndexError, ValueError) as e:
            print(f"Error calculating angles: {e}")
            angles = [0.0] * 10

        return np.array(angles, dtype=np.float32)

    def _angle_between_vectors(self, v1: np.ndarray, v2: np.ndarray) -> float:
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        return np.degrees(angle)

    def extract_features(self, image: np.ndarray) -> Optional[np.ndarray]:
        keypoints = self.extract_keypoints(image)
        if keypoints is None:
            return None

        angles = self.calculate_angles(keypoints)
        features = np.concatenate([keypoints, angles])

        return features


class PosePostureClassifier(nn.Module):

    def __init__(self, input_dim: int = 109, hidden_dims: List[int] = [128, 64], num_classes: int = 2,
                 dropout: float = 0.3):
        super(PosePostureClassifier, self).__init__()
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        return self.classifier(x)


def create_pose_model(input_dim: int = 109, hidden_dims: List[int] = [128, 64],
                      num_classes: int = 2, device: str = 'cpu') -> PosePostureClassifier:
    model = PosePostureClassifier(input_dim=input_dim, hidden_dims=hidden_dims, num_classes=num_classes)
    return model.to(device)
