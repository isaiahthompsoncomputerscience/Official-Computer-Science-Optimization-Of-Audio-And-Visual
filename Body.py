import os
import cv2
import numpy as np


class TextureMapped3DReposer:
    def __init__(
        self,
        image_path="input.jpg",
        landmarks_npz="visible_landmarks.npz",
        obj_path="reconstructed_body.obj",
    ):
        for p in (image_path, landmarks_npz, obj_path):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Required file not found: {p}")

        self.raw_image = cv2.imread(image_path)
        if self.raw_image is None:
            raise ValueError(f"Could not read image: {image_path}")
        self.img_h, self.img_w = self.raw_image.shape[:2]

        lm_data = np.load(landmarks_npz)
        self.indices = lm_data["indices"]
        self.pixel_coords = lm_data["pixel_coords"]
        self.px_map = {
            int(idx): coord[:2] for idx, coord in zip(self.indices, self.pixel_coords)
        }

        self.image = self._clean_torso_occlusions(self.raw_image)
        self.vertices, self.faces = self._load_obj(obj_path)
        self._add_neck_connector()
        self.uvs, self.out_of_bounds = self._project_front_uvs()
        self.skin_bgr, self.pants_bgr = self._sample_fallback_colors()

    def _clean_torso_occlusions(self, img):
        """Inpaint raised wrists/hands that overlap the torso box so they don't bake onto the shirt."""
        required = (11, 12, 23, 24)
        if not all(k in self.px_map for k in required):
            return img.copy()

        ls, rs = self.px_map[11], self.px_map[12]
        lh, rh = self.px_map[23], self.px_map[24]

        x_min = int(min(ls[0], rs[0], lh[0], rh[0]))
        x_max = int(max(ls[0], rs[0], lh[0], rh[0]))
        y_min = int(min(ls[1], rs[1]))
        y_max = int(max(lh[1], rh[1]))

        torso_w = max(x_max - x_min, 1)
        mask = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        needs_inpaint = False

        # Check right wrist/fingers (16, 18, 20, 22) and left wrist/fingers (15, 17, 19, 21)
        for lm_idx in (15, 16, 17, 18, 19, 20, 21, 22):
            if lm_idx in self.px_map:
                wx, wy = int(self.px_map[lm_idx][0]), int(self.px_map[lm_idx][1])
                if (x_min - int(0.15 * torso_w) <= wx <= x_max + int(0.15 * torso_w)) and (
                    y_min - int(0.15 * torso_w) <= wy <= y_max
                ):
                    cv2.circle(mask, (wx, wy), int(0.24 * torso_w), 255, -1)
                    needs_inpaint = True

        if not needs_inpaint:
            return img.copy()

        return cv2.inpaint(img, mask, inpaintRadius=12, flags=cv2.INPAINT_TELEA)

    def _sample_fallback_colors(self):
        """Sample average skin color (face) and pants/shorts color (hips) for out-of-frame legs."""
        skin_bgr = np.array([150, 175, 210], dtype=np.uint8)
        pants_bgr = np.array([45, 45, 50], dtype=np.uint8)

        if 0 in self.px_map:
            nx, ny = int(self.px_map[0][0]), int(self.px_map[0][1])
            patch = self.image[max(0, ny - 10) : min(self.img_h, ny + 10), max(0, nx - 10) : min(self.img_w, nx + 10)]
            if patch.size > 0:
                skin_bgr = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8)

        if 23 in self.px_map and 24 in self.px_map:
            hx = int(0.5 * (self.px_map[23][0] + self.px_map[24][0]))
            hy = int(0.5 * (self.px_map[23][1] + self.px_map[24][1]))
            patch = self.image[max(0, hy) : min(self.img_h, hy + 25), max(0, hx - 20) : min(self.img_w, hx + 20)]
            if patch.size > 0:
                pants_bgr = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8)

        return skin_bgr, pants_bgr

    def _load_obj(self, path):
        verts = []
        faces = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if parts[0] == "v" and len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif parts[0] == "f" and len(parts) >= 4:
                    idxs = [int(p.split("/")[0]) - 1 for p in parts[1:]]
                    for i in range(1, len(idxs) - 1):
                        faces.append([idxs[0], idxs[i], idxs[i + 1]])
        return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)

    def _add_neck_connector(self):
        """Bridge any vertical gap between top of torso and bottom of head ellipsoid."""
        y_min = float(self.vertices[:, 1].min())
        y_max = float(self.vertices[:, 1].max())
        mesh_h = y_max - y_min

        y_bot = y_min + 0.77 * mesh_h
        y_top = y_min + 0.87 * mesh_h
        slices = 16
        r_x, r_z = 0.052, 0.055

        angles = np.linspace(0.0, 2.0 * np.pi, slices, endpoint=False, dtype=np.float32)
        new_verts = []
        for y_val in (y_bot, y_top):
            for ang in angles:
                new_verts.append([r_x * np.cos(ang), y_val, r_z * np.sin(ang)])

        offset = len(self.vertices)
        new_faces = []
        for s in range(slices):
            s_next = (s + 1) % slices
            v00 = offset + s
            v01 = offset + s_next
            v10 = offset + slices + s
            v11 = offset + slices + s_next
            new_faces.append([v00, v10, v11])
            new_faces.append([v00, v11, v01])

        self.vertices = np.vstack([self.vertices, np.array(new_verts, dtype=np.float32)])
        self.faces = np.vstack([self.faces, np.array(new_faces, dtype=np.int32)])

    def _project_front_uvs(self):
        """Align 3D torso box to 2D photo pixels without horizontal mirroring."""
        ls_px, rs_px = self.px_map[11], self.px_map[12]
        lh_px, rh_px = self.px_map[23], self.px_map[24]

        px_sh_mid = 0.5 * (ls_px + rs_px)
        px_hip_mid = 0.5 * (lh_px + rh_px)
        px_sh_w = float(np.linalg.norm(ls_px - rs_px))
        px_torso_h = float(np.linalg.norm(px_sh_mid - px_hip_mid))

        y_min = float(self.vertices[:, 1].min())
        y_max = float(self.vertices[:, 1].max())
        mesh_h = y_max - y_min

        mesh_y_hip = y_min + 0.48 * mesh_h
        mesh_y_sh = mesh_y_hip + 0.30 * mesh_h
        mesh_torso_h = mesh_y_sh - mesh_y_hip

        sh_band = np.abs(self.vertices[:, 1] - mesh_y_sh) < 0.05
        mesh_sh_w = (
            float(self.vertices[sh_band, 0].max() - self.vertices[sh_band, 0].min())
            if np.any(sh_band)
            else 0.36
        )

        scale_x = px_sh_w / max(mesh_sh_w, 1e-5)
        scale_y = px_torso_h / max(mesh_torso_h, 1e-5)

        # Positive X sign keeps left/right un-mirrored (viewer left = mesh -X)
        u_raw = px_sh_mid[0] + self.vertices[:, 0] * scale_x
        v_raw = px_sh_mid[1] - (self.vertices[:, 1] - mesh_y_sh) * scale_y

        out_of_bounds = (
            (u_raw < 0)
            | (u_raw >= self.img_w)
            | (v_raw < 0)
            | (v_raw >= self.img_h)
        )

        u_px = np.clip(u_raw, 0, self.img_w - 1)
        v_px = np.clip(v_raw, 0, self.img_h - 1)
        return np.stack([u_px, v_px], axis=1).astype(np.float32), out_of_bounds

    def _rotate_points(self, pts, pivot, rx_deg=0.0, ry_deg=0.0, rz_deg=0.0):
        rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)

        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
        R = Rz @ Ry @ Rx

        return ((pts - pivot) @ R.T) + pivot
    def apply_pose(
        self,
        torso_yaw_deg=15.0,
        right_arm_raise_deg=35.0,
        right_arm_forward_deg=25.0,
        left_arm_raise_deg=-15.0,
        left_arm_forward_deg=10.0,
    ):
        """Articulate upper-body joints in 3D space using smooth distance weights."""
        posed = self.vertices.copy()
        y_min = float(posed[:, 1].min())
        y_max = float(posed[:, 1].max())
        mesh_h = y_max - y_min

        y_hip = y_min + 0.48 * mesh_h
        y_sh = y_hip + 0.30 * mesh_h
        sh_x = 0.17 * (mesh_h / 1.70)

        # 1. Rotate upper body around hip pivot
        hip_pivot = np.array([0.0, y_hip, 0.0], dtype=np.float32)
        upper_w = np.clip((posed[:, 1] - (y_hip - 0.03)) / 0.12, 0.0, 1.0)
        if np.any(upper_w > 0):
            rot_upper = self._rotate_points(posed, hip_pivot, ry_deg=torso_yaw_deg)
            posed = posed * (1.0 - upper_w[:, None]) + rot_upper * upper_w[:, None]

        # 2. Rotate Subject's Right Arm (viewer's left: -X side of mesh)
        r_sh_pivot = self._rotate_points(
            np.array([[-sh_x, y_sh, 0.0]], dtype=np.float32),
            hip_pivot,
            ry_deg=torso_yaw_deg,
        )[0]
        r_arm_mask = (self.vertices[:, 0] < -sh_x * 0.85) & (
            self.vertices[:, 1] < y_sh + 0.06
        )
        r_w = np.zeros(len(posed), dtype=np.float32)
        r_w[r_arm_mask] = np.clip(
            (-self.vertices[r_arm_mask, 0] - sh_x * 0.85) / 0.06, 0.0, 1.0
        )
        if np.any(r_w > 0):
            rot_r = self._rotate_points(
                posed,
                r_sh_pivot,
                rx_deg=-right_arm_forward_deg,
                rz_deg=-right_arm_raise_deg,
            )
            posed = posed * (1.0 - r_w[:, None]) + rot_r * r_w[:, None]

        # 3. Rotate Subject's Left Arm (viewer's right: +X side of mesh)
        l_sh_pivot = self._rotate_points(
            np.array([[sh_x, y_sh, 0.0]], dtype=np.float32),
            hip_pivot,
            ry_deg=torso_yaw_deg,
        )[0]
        l_arm_mask = (self.vertices[:, 0] > sh_x * 0.85) & (
            self.vertices[:, 1] < y_sh + 0.06
        )
        l_w = np.zeros(len(posed), dtype=np.float32)
        l_w[l_arm_mask] = np.clip(
            (self.vertices[l_arm_mask, 0] - sh_x * 0.85) / 0.06, 0.0, 1.0
        )
        if np.any(l_w > 0):
            rot_l = self._rotate_points(
                posed,
                l_sh_pivot,
                rx_deg=-left_arm_forward_deg,
                rz_deg=left_arm_raise_deg,
            )
            posed = posed * (1.0 - l_w[:, None]) + rot_l * l_w[:, None]

        return posed

    def render_textured(self, posed_verts, output_path="reposed_output.png", out_w=720, out_h=960):
        """Textured triangle rasterizer with clean shading for cropped/unseen limbs."""
        canvas = np.full((out_h, out_w, 3), (24, 26, 32), dtype=np.uint8)

        center = 0.5 * (posed_verts.min(axis=0) + posed_verts.max(axis=0))
        centered = posed_verts - center
        span = float(np.max(posed_verts.max(axis=0) - posed_verts.min(axis=0)))
        scale = (out_h * 0.84) / max(span, 1e-6)

        proj_x = out_w * 0.5 + centered[:, 0] * scale
        proj_y = out_h * 0.52 - centered[:, 1] * scale
        proj_z = centered[:, 2]

        y_min_m = float(self.vertices[:, 1].min())
        mesh_h = float(self.vertices[:, 1].max() - y_min_m)
        y_shorts_end = y_min_m + 0.36 * mesh_h

        tri_z = proj_z[self.faces].mean(axis=1)
        order = np.argsort(tri_z)

        for f_idx in order:
            i0, i1, i2 = self.faces[f_idx]
            dst_tri = np.array(
                [[proj_x[i0], proj_y[i0]], [proj_x[i1], proj_y[i1]], [proj_x[i2], proj_y[i2]]],
                dtype=np.float32,
            )

            area = (dst_tri[1, 0] - dst_tri[0, 0]) * (dst_tri[2, 1] - dst_tri[0, 1]) - (
                dst_tri[1, 1] - dst_tri[0, 1]
            ) * (dst_tri[2, 0] - dst_tri[0, 0])
            if abs(area) < 0.5:
                continue

            x_min = max(int(np.floor(dst_tri[:, 0].min())), 0)
            y_min = max(int(np.floor(dst_tri[:, 1].min())), 0)
            x_max = min(int(np.ceil(dst_tri[:, 0].max())), out_w - 1)
            y_max = min(int(np.ceil(dst_tri[:, 1].max())), out_h - 1)
            bw, bh = x_max - x_min + 1, y_max - y_min + 1
            if bw <= 1 or bh <= 1:
                continue

            dst_local = dst_tri - np.array([x_min, y_min], dtype=np.float32)
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.int32(np.round(dst_local)), 255)
            roi = canvas[y_min : y_max + 1, x_min : x_max + 1]

            # If triangle projects outside the cropped photo (e.g. lower legs), shade cleanly
            if self.out_of_bounds[i0] or self.out_of_bounds[i1] or self.out_of_bounds[i2]:
                avg_y = float(self.vertices[[i0, i1, i2], 1].mean())
                base_col = self.pants_bgr if avg_y >= y_shorts_end else self.skin_bgr
                # Subtle 3D shading based on triangle normal Z
                v0, v1, v2 = posed_verts[i0], posed_verts[i1], posed_verts[i2]
                normal = np.cross(v1 - v0, v2 - v0)
                norm_len = np.linalg.norm(normal)
                shade = 0.75 + 0.25 * abs(normal[2] / max(norm_len, 1e-6))
                shaded_col = np.clip(base_col.astype(np.float32) * shade, 0, 255).astype(np.uint8)
                roi[mask > 0] = shaded_col
                continue

            src_tri = np.array(
                [self.uvs[i0], self.uvs[i1], self.uvs[i2]],
                dtype=np.float32,
            )
            sx_min = max(int(np.floor(src_tri[:, 0].min())), 0)
            sy_min = max(int(np.floor(src_tri[:, 1].min())), 0)
            sx_max = min(int(np.ceil(src_tri[:, 0].max())), self.img_w - 1)
            sy_max = min(int(np.ceil(src_tri[:, 1].max())), self.img_h - 1)
            sw, sh = sx_max - sx_min + 1, sy_max - sy_min + 1
            if sw <= 1 or sh <= 1:
                continue

            src_crop = self.image[sy_min : sy_max + 1, sx_min : sx_max + 1]
            src_local = src_tri - np.array([sx_min, sy_min], dtype=np.float32)

            M = cv2.getAffineTransform(src_local, dst_local)
            warped = cv2.warpAffine(
                src_crop, M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            roi[mask > 0] = warped[mask > 0]

        cv2.imwrite(output_path, canvas)
        print(f"\n=== Step 5: Re-Posed 3D Texture Render Complete ===")
        print(f"Saved re-posed image to: {output_path}")
        return output_path


if __name__ == "__main__":
    img_file = input("Enter source image filename (default: input.jpg): ").strip() or "input.jpg"
    yaw = float(input("Torso rotation angle in degrees (default: 15): ").strip() or "15")
    r_raise = float(input("Right arm raise angle in degrees (default: 35): ").strip() or "35")
    l_raise = float(input("Left arm raise angle in degrees (default: -15): ").strip() or "-15")

    reposer = TextureMapped3DReposer(
        image_path=img_file,
        landmarks_npz="visible_landmarks.npz",
        obj_path="reconstructed_body.obj",
    )
    new_verts = reposer.apply_pose(
        torso_yaw_deg=yaw,
        right_arm_raise_deg=r_raise,
        left_arm_raise_deg=l_raise,
    )
    reposer.render_textured(new_verts, output_path="reposed_output.png")
