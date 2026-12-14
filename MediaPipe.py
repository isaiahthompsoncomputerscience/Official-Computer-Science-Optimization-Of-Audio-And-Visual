import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class VisibleLandmarkExtractor:
    MODEL_URL = (
        "https://googleapis.com"
        "pose_landmarker/pose_landmarker_lite/float16/latest/"
        "pose_landmarker_lite.task"
    )
    MODEL_PATH = "pose_landmarker_lite.task"

    LANDMARK_NAMES = {
        0: "nose",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
    }

    POSE_CONNECTIONS = [
        (11, 12),
        (11, 23),
        (12, 24),
        (23, 24),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
        (23, 25),
        (24, 26),
        (25, 27),
        (26, 28),
    ]

    def __init__(self, visibility_threshold=0.5):
        self.visibility_threshold = visibility_threshold
        self._ensure_model_exists()

        base_options = python.BaseOptions(model_asset_path=self.MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)

    def _ensure_model_exists(self):
        if not os.path.exists(self.MODEL_PATH):
            print("Downloading pose_landmarker_lite.task (~5.5 MB)...")
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_PATH)
            print("Download complete.")

    def process_image(self, image_path, output_image_path="landmarks_preview.jpg", output_data_path="visible_landmarks.npz"):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        bgr_image = cv2.imread(image_path)
        if bgr_image is None:
            raise ValueError(f"Failed to decode image: {image_path}")

        height, width, _ = bgr_image.shape
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

        detection_result = self.detector.detect(mp_image)
        if not detection_result.pose_landmarks:
            print("No person detected in the image.")
            return None

        norm_landmarks = detection_result.pose_landmarks[0]
        world_landmarks = detection_result.pose_world_landmarks[0]

        visible_indices = []
        pixel_coords = []
        world_coords = []
        visibilities = []

        print("\n--- Extracted Visible Key Landmarks ---")
        for idx, (norm_lm, world_lm) in enumerate(zip(norm_landmarks, world_landmarks)):
            px = int(round(norm_lm.x * width))
            py = int(round(norm_lm.y * height))
            in_frame = (0 <= px < width) and (0 <= py < height)

            if norm_lm.visibility >= self.visibility_threshold and in_frame:
                visible_indices.append(idx)
                pixel_coords.append([px, py, norm_lm.z])
                world_coords.append([world_lm.x, world_lm.y, world_lm.z])
                visibilities.append(norm_lm.visibility)

                if idx in self.LANDMARK_NAMES:
                    print(
                        f"[{idx:2d}] {self.LANDMARK_NAMES[idx]:<15} | "
                        f"Pixel: ({px:4d}, {py:4d}) | "
                        f"3D World (m): ({world_lm.x:+.3f}, {world_lm.y:+.3f}, {world_lm.z:+.3f}) | "
                        f"Vis: {norm_lm.visibility:.2f}"
                    )

        visible_set = set(visible_indices)
        annotated = bgr_image.copy()

        for start_idx, end_idx in self.POSE_CONNECTIONS:
            if start_idx in visible_set and end_idx in visible_set:
                p1 = (
                    int(round(norm_landmarks[start_idx].x * width)),
                    int(round(norm_landmarks[start_idx].y * height)),
                )
                p2 = (
                    int(round(norm_landmarks[end_idx].x * width)),
                    int(round(norm_landmarks[end_idx].y * height)),
                )
                cv2.line(annotated, p1, p2, (0, 255, 0), 3)

        for idx in visible_indices:
            cx = int(round(norm_landmarks[idx].x * width))
            cy = int(round(norm_landmarks[idx].y * height))
            cv2.circle(annotated, (cx, cy), 6, (0, 0, 255), -1)
            cv2.circle(annotated, (cx, cy), 8, (255, 255, 255), 1)

        cv2.imwrite(output_image_path, annotated)
        np.savez(
            output_data_path,
            indices=np.array(visible_indices, dtype=np.int32),
            pixel_coords=np.array(pixel_coords, dtype=np.float32),
            world_coords=np.array(world_coords, dtype=np.float32),
            visibilities=np.array(visibilities, dtype=np.float32),
            image_shape=np.array([height, width], dtype=np.int32),
        )

        print(f"\nSaved annotated preview to: {output_image_path}")
        print(f"Saved landmark arrays to:   {output_data_path}")
        self.detector.close()
        return output_data_path


if __name__ == "__main__":
    target_file = input("Enter image filename (default: input.jpg): ").strip() or "input.jpg"
    extractor = VisibleLandmarkExtractor(visibility_threshold=0.5)
    extractor.process_image(target_file)
