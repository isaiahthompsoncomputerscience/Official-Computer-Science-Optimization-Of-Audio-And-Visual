import numpy as np

class BodyShapeEstimator:
    # MediaPipe Pose landmark indices
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24

    def __init__(self, npz_path="visible_landmarks.npz"):
        data = np.load(npz_path)
        self.indices = data["indices"]
        self.pixel_coords = data["pixel_coords"]
        self.world_coords = data["world_coords"]
        self.visibilities = data["visibilities"]
        self.image_shape = data["image_shape"]

        self.world_map = {
            int(idx): coord for idx, coord in zip(self.indices, self.world_coords)
        }
        self.pixel_map = {
            int(idx): coord for idx, coord in zip(self.indices, self.pixel_coords)
        }

    def _dist(self, p1, p2, dims=3):
        return float(np.linalg.norm(p1[:dims] - p2[:dims]))

    def analyze(self):
        required = [
            self.LEFT_SHOULDER,
            self.RIGHT_SHOULDER,
            self.LEFT_HIP,
            self.RIGHT_HIP,
        ]
        missing = [idx for idx in required if idx not in self.world_map]
        if missing:
            raise ValueError(f"Missing core torso landmarks: {missing}")

        ls = self.world_map[self.LEFT_SHOULDER]
        rs = self.world_map[self.RIGHT_SHOULDER]
        lh = self.world_map[self.LEFT_HIP]
        rh = self.world_map[self.RIGHT_HIP]

        shoulder_mid = 0.5 * (ls + rs)
        hip_mid = 0.5 * (lh + rh)

        # Core 3D world distances (in meters, hip-centered scale)
        shoulder_width = self._dist(ls, rs, dims=3)
        hip_width = self._dist(lh, rh, dims=3)
        torso_length = self._dist(shoulder_mid, hip_mid, dims=3)

        # Scale-invariant anthropometric ratios
        shoulder_to_hip_ratio = shoulder_width / max(hip_width, 1e-6)
        torso_aspect_ratio = torso_length / max(shoulder_width, 1e-6)

        # Left arm measurements (fully visible in the preview)
        arm_span_est = None
        upper_to_forearm_ratio = None
        if all(k in self.world_map for k in (self.LEFT_ELBOW, self.LEFT_WRIST)):
            le = self.world_map[self.LEFT_ELBOW]
            lw = self.world_map[self.LEFT_WRIST]
            upper_arm = self._dist(ls, le, dims=3)
            forearm = self._dist(le, lw, dims=3)
            total_arm = upper_arm + forearm
            upper_to_forearm_ratio = upper_arm / max(forearm, 1e-6)
            # Standard anthropometric wingspan approximation: 2 * arm + shoulder width
            arm_span_est = (2.0 * total_arm) + shoulder_width

        # Estimate unseen lower-body & full stature in SMPL-normalized scale
        # Standard human trunk-to-stature proportion (~0.30 of standing height)
        est_total_height_m = torso_length / 0.30
        est_leg_length_m = est_total_height_m * 0.48
        est_head_neck_m = est_total_height_m * 0.22

        # Derive approximate first 2 SMPL shape components (beta_0: height, beta_1: build)
        # Reference neutral SMPL-X/SMPL average height ~1.70m, shoulder/hip ratio ~1.35
        beta_0_height = (est_total_height_m - 1.70) / 0.08
        beta_1_build = (1.35 - shoulder_to_hip_ratio) / 0.15

        print("\n=== Step 2: Upper-Body Anthropometrics & Full-Body Estimation ===")
        print(f"Visible Shoulder Width (3D):  {shoulder_width:.3f} m")
        print(f"Visible Hip Width (3D):       {hip_width:.3f} m")
        print(f"Visible Torso Length (3D):    {torso_length:.3f} m")
        print("-" * 55)
        print(f"Shoulder-to-Hip Ratio:        {shoulder_to_hip_ratio:.2f}")
        print(f"Torso Length-to-Width Ratio:  {torso_aspect_ratio:.2f}")
        if upper_to_forearm_ratio is not None:
            print(f"Upper-Arm to Forearm Ratio:   {upper_to_forearm_ratio:.2f}")
        print("-" * 55)
        print(f"Inferred Leg Length (hip-floor): {est_leg_length_m:.3f} m")
        print(f"Inferred Standing Height:        {est_total_height_m:.3f} m")
        if arm_span_est is not None:
            print(f"Inferred Wingspan:               {arm_span_est:.3f} m")
        print("-" * 55)
        print(f"Estimated SMPL Shape Beta[0] (Scale/Height): {beta_0_height:+.2f}")
        print(f"Estimated SMPL Shape Beta[1] (Frame/Build):  {beta_1_build:+.2f}")

        np.savez(
            "estimated_body_shape.npz",
            shoulder_width=shoulder_width,
            hip_width=hip_width,
            torso_length=torso_length,
            shoulder_to_hip_ratio=shoulder_to_hip_ratio,
            est_leg_length_m=est_leg_length_m,
            est_total_height_m=est_total_height_m,
            smpl_betas_est=np.array([beta_0_height, beta_1_build], dtype=np.float32),
        )
        print("\nSaved full-body shape estimates to: estimated_body_shape.npz")

if __name__ == "__main__":
    estimator = BodyShapeEstimator("visible_landmarks.npz")
    estimator.analyze()
