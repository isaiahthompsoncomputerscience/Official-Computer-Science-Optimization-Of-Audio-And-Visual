import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import mediapipe as mp
from diffusers import DDIMScheduler
from optimum.intel.openvino import OVStableDiffusionInpaintPipeline
from ultralytics import YOLO


class DeterministicPersonFeatureEditor:
    """
    Lightweight, offline, deterministic person feature editor for Windows 11.
    Uses YOLO11-seg for person silhouette extraction, MediaPipe Pose for anatomical
    feature masking ('face', 'hair', 'clothes', 'hands', 'full_body'), and OpenVINO
    DDIM (eta = 0.0) for bit-exact local inpainting.
    """

    def __init__(
        self,
        local_model_dir: str = "./offline_inpaint_ov",
        yolo_weights: str = "yolo11n-seg.pt",
        hub_model_id: str = "rac2026/stable-diffusion-inpainting-openvino",
        device: str = "CPU"
    ):
        self.local_model_dir = local_model_dir
        self.device = device

        # 1. Initialize YOLO11 nano segmentation for clean person boundaries
        self.detector = YOLO(yolo_weights)

        # 2. Initialize MediaPipe Pose (static image mode for deterministic landmarks)
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5
        )

        # 3. Load portable OpenVINO pipeline offline or export once
        if os.path.exists(os.path.join(self.local_model_dir, "model_index.json")):
            print(f"Loading portable offline model from : {self.local_model_dir}")
            self.pipe = OVStableDiffusionInpaintPipeline.from_pretrained(
                self.local_model_dir,
                device=self.device,
                local_files_only=True
            )
        else:
            print(f"Downloading & saving portable OpenVINO model to : {self.local_model_dir}")
            self.pipe = OVStableDiffusionInpaintPipeline.from_pretrained(
                hub_model_id,
                device=self.device,
                local_files_only=False
            )
            os.makedirs(self.local_model_dir, exist_ok=True)
            self.pipe.save_pretrained(self.local_model_dir)

        # Lock strictly deterministic DDIM scheduler
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

    def _get_person_silhouette(self, image_path: str, conf_threshold: float = 0.35) -> np.ndarray:
        """Extracts a binary numpy mask (0 or 255) of all detected people via YOLO11-seg."""
        with Image.open(image_path) as img:
            orig_w, orig_h = img.size

        results = self.detector.predict(
            source=image_path,
            conf=conf_threshold,
            classes=[0],  # Class 0 = 'person' in COCO
            verbose=False
        )[0]

        person_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        if results.masks is not None:
            for poly in results.masks.xy:
                if len(poly) > 0:
                    poly_img = Image.new("L", (orig_w, orig_h), 0)
                    draw = ImageDraw.Draw(poly_img)
                    draw.polygon([tuple(pt) for pt in poly], fill=255)
                    person_mask = np.maximum(person_mask, np.array(poly_img))

        if np.max(person_mask) == 0:
            raise ValueError(f"No person silhouette detected in '{image_path}'.")

        return person_mask

    def create_feature_mask(
        self,
        image_path: str,
        feature: str = "clothes",
        dilate_pixels: int = 8
    ) -> Image.Image:
        """
        Generates a targeted binary mask for a specific human feature :
        - 'face'      : Facial oval around eyes, nose, and mouth
        - 'hair'      : Upper head/scalp silhouette excluding the face
        - 'clothes'   : Torso and limb garments excluding head and hands
        - 'hands'     : Left and right wrist/palm/finger regions
        - 'full_body' : Entire person silhouette
        """
        feature_key = feature.strip().lower()
        valid_features = {"face", "hair", "clothes", "hands", "full_body"}
        if feature_key not in valid_features:
            raise ValueError(f"Invalid feature '{feature}'. Choose from : {sorted(valid_features)}")

        person_mask = self._get_person_silhouette(image_path)
        orig_h, orig_w = person_mask.shape

        if feature_key == "full_body":
            final_arr = person_mask
        else:
            with Image.open(image_path) as img:
                rgb_arr = np.array(img.convert("RGB"))

            pose_results = self.pose.process(rgb_arr)
            if not pose_results.pose_landmarks:
                raise ValueError("MediaPipe Pose could not detect body landmarks in the image.")

            lm = pose_results.pose_landmarks.landmark

            def pt(idx: int) -> tuple[int, int]:
                return (int(lm[idx].x * orig_w), int(lm[idx].y * orig_h))

            # Key anatomical landmark coordinates
            nose = pt(0)
            left_ear = pt(7)
            right_ear = pt(8)
            mouth_left = pt(9)
            mouth_right = pt(10)
            left_shoulder = pt(11)
            right_shoulder = pt(12)
            left_wrist = pt(15)
            right_wrist = pt(16)
            left_index = pt(19)
            right_index = pt(20)
            head_width = max(int(np.hypot(left_ear[0] - right_ear[0], left_ear[1] - right_ear[1])), 24)
            face_radius_x = int(head_width * 0.55)
            face_radius_y = int(head_width * 0.72)
            face_center = (
                (nose[0] + (mouth_left[0] + mouth_right[0]) // 2) // 2,
                (nose[1] + (mouth_left[1] + mouth_right[1]) // 2) // 2
            )

            region_img = Image.new("L", (orig_w, orig_h), 0)
            draw = ImageDraw.Draw(region_img)

            # Build helper face ellipse mask
            face_img = Image.new("L", (orig_w, orig_h), 0)
            face_draw = ImageDraw.Draw(face_img)
            face_draw.ellipse(
                [
                    face_center[0] - face_radius_x,
                    face_center[1] - face_radius_y,
                    face_center[0] + face_radius_x,
                    face_center[1] + face_radius_y
                ],
                fill=255
            )
            face_arr = np.array(face_img)

            # Build helper hand circles
            hand_img = Image.new("L", (orig_w, orig_h), 0)
            hand_draw = ImageDraw.Draw(hand_img)
            hand_radius = max(int(head_width * 0.45), 20)
            for wrist, index_tip in [(left_wrist, left_index), (right_wrist, right_index)]:
                hx = (wrist[0] + index_tip[0]) // 2
                hy = (wrist[1] + index_tip[1]) // 2
                hand_draw.ellipse(
                    [hx - hand_radius, hy - hand_radius, hx + hand_radius, hy + hand_radius],
                    fill=255
                )
            hand_arr = np.array(hand_img)

            if feature_key == "face":
                final_arr = np.minimum(person_mask, face_arr)

            elif feature_key == "hair":
                # Upper head region intersected with person silhouette, minus face
                hair_box_img = Image.new("L", (orig_w, orig_h), 0)
                h_draw = ImageDraw.Draw(hair_box_img)
                neck_y = (left_shoulder[1] + right_shoulder[1]) // 2
                h_draw.rectangle(
                    [
                        max(0, face_center[0] - int(head_width * 1.4)),
                        max(0, face_center[1] - int(head_width * 1.6)),
                        min(orig_w, face_center[0] + int(head_width * 1.4)),
                        min(orig_h, neck_y)
                    ],
                    fill=255
                )
                hair_region = np.minimum(person_mask, np.array(hair_box_img))
                final_arr = np.where(face_arr > 0, 0, hair_region).astype(np.uint8)

            elif feature_key == "hands":
                final_arr = hand_arr

            elif feature_key == "clothes":
                # Person silhouette minus head/face/hair and hands
                neck_y = int((left_shoulder[1] + right_shoulder[1]) * 0.48)
                body_box = Image.new("L", (orig_w, orig_h), 0)
                b_draw = ImageDraw.Draw(body_box)
                b_draw.rectangle([0, max(0, neck_y), orig_w, orig_h], fill=255)
                torso_and_limbs = np.minimum(person_mask, np.array(body_box))
                no_face = np.where(face_arr > 0, 0, torso_and_limbs)
                final_arr = np.where(hand_arr > 0, 0, no_face).astype(np.uint8)

        mask_pil = Image.fromarray(final_arr, mode="L")
        if dilate_pixels > 0:
            k_size = (dilate_pixels * 2) + 1
            mask_pil = mask_pil.filter(ImageFilter.MaxFilter(size=k_size))

        return mask_pil

    def edit_person_feature(
        self,
        image_path: str,
        feature: str,
        prompt: str,
        negative_prompt: str = "deformed anatomy, extra fingers, blurry, distorted, artifacts",
        seed: int = 42,
        steps: int = 20,
        guidance_scale: float = 7.5,
        strength: float = None,
        dilate_pixels: int = 8,
        save_mask_path: str = "feature_mask.png",
        output_path: str = "edited_person.png"
    ) -> str:
        """
        Deterministically edits a specific feature ('face', 'hair', 'clothes', 'hands', 'full_body')
        while keeping all unmasked pixels bit-identical to the input image.
        """
        # Default optimal denoising strength per anatomical feature
        default_strengths = {
            "face": 0.45,
            "hair": 0.78,
            "clothes": 0.85,
            "hands": 0.75,
            "full_body": 0.88
        }
        active_strength = strength if strength is not None else default_strengths.get(feature.lower(), 0.80)

        with Image.open(image_path) as img:
            orig_img = img.convert("RGB")
            orig_size = orig_img.size

        # 1. Generate targeted anatomical mask
        full_mask = self.create_feature_mask(
            image_path=image_path,
            feature=feature,
            dilate_pixels=dilate_pixels
        )
        if save_mask_path:
            full_mask.save(save_mask_path)

        # 2. Prepare 512x512 tensors for fast CPU OpenVINO execution
        work_size = (512, 512)
        resized_img = orig_img.resize(work_size, Image.Resampling.LANCZOS)
        resized_mask = full_mask.resize(work_size, Image.Resampling.NEAREST)

        # 3. Execute deterministic DDIM ODE (eta = 0.0) on CPU
        generator = torch.Generator(device="cpu").manual_seed(seed)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=resized_img,
            mask_image=resized_mask,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            strength=active_strength,
            eta=0.0,
            generator=generator
        ).images[0]

        # 4. Composite edited feature onto untouched original image
        final_edit = result.resize(orig_size, Image.Resampling.LANCZOS)
        composited = Image.composite(final_edit, orig_img, full_mask)
        composited.save(output_path)
        return output_path


if __name__ == "__main__":
    sample_input = "person.png"

    if not os.path.exists(sample_input):
        print(f"Place an image named '{sample_input}' in : {os.getcwd()}")
    else:
        editor = DeterministicPersonFeatureEditor(
            local_model_dir="./offline_inpaint_ov",
            yolo_weights="yolo11n-seg.pt",
            device="CPU"
        )

        # Example 1 : Change clothing while keeping face, hair, hands, and background identical
        out_clothes = editor.edit_person_feature(
            image_path=sample_input,
            feature="clothes",
            prompt="wearing a tailored navy blue corduroy jacket over a white crew neck shirt",
            seed=1337,
            steps=20,
            save_mask_path="mask_clothes.png",
            output_path="edited_clothes.png"
        )
        print(f"Saved clothing edit to : {out_clothes}")

        # Example 2 : Change hairstyle without altering facial identity
        out_hair = editor.edit_person_feature(
            image_path=sample_input,
            feature="hair",
            prompt="short wavy silver-grey hair, natural studio lighting",
            seed=2026,
            steps=20,
            save_mask_path="mask_hair.png",
            output_path="edited_hair.png"
        )
        print(f"Saved hair edit to     : {out_hair}")
