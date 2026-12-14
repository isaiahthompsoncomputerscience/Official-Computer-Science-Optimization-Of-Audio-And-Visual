import os
import numpy as np


class BodyMeshReconstructor:
    def __init__(self, shape_npz_path="estimated_body_shape.npz", smpl_weights_path="SMPL_NEUTRAL.npz"):
        if not os.path.exists(shape_npz_path):
            raise FileNotFoundError(
                f"Missing '{shape_npz_path}'. Run Step 2 (estimate_body_shape.py) first."
            )

        data = np.load(shape_npz_path)
        self.shoulder_width = float(data["shoulder_width"])
        self.hip_width = float(data["hip_width"])
        self.torso_length = float(data["torso_length"])
        self.est_leg_length = float(data["est_leg_length_m"])
        self.est_total_height = float(data["est_total_height_m"])
        self.betas_est = data["smpl_betas_est"].astype(np.float32)
        self.smpl_weights_path = smpl_weights_path

    def reconstruct_from_smpl_weights(self):
        smpl = np.load(self.smpl_weights_path, allow_pickle=True)
        v_template = np.asarray(smpl["v_template"], dtype=np.float32)
        shapedirs = np.asarray(smpl["shapedirs"], dtype=np.float32)
        faces = np.asarray(smpl["f"], dtype=np.int32)

        num_betas = shapedirs.shape[-1]
        beta_vec = np.zeros(num_betas, dtype=np.float32)
        n_copy = min(len(self.betas_est), num_betas)
        beta_vec[:n_copy] = self.betas_est[:n_copy]

        # Pure NumPy SMPL shape blend-shape evaluation: V = T_bar + shapedirs @ beta
        vertices = v_template + np.tensordot(shapedirs, beta_vec, axes=([2], [0]))

        # Shift Y so feet rest at y = 0.0
        vertices[:, 1] -= np.min(vertices[:, 1])
        return vertices, faces

    def _create_limb_tube(self, start_pt, end_pt, r_start, r_end, radial_segments=16, height_segments=8):
        start_pt = np.asarray(start_pt, dtype=np.float32)
        end_pt = np.asarray(end_pt, dtype=np.float32)
        axis = end_pt - start_pt
        length = np.linalg.norm(axis)
        if length < 1e-6:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

        z_dir = axis / length
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(np.dot(z_dir, ref)) > 0.95:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        x_dir = np.cross(ref, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)

        angles = np.linspace(0.0, 2.0 * np.pi, radial_segments, endpoint=False, dtype=np.float32)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        verts = []
        for h_idx in range(height_segments + 1):
            t = h_idx / height_segments
            center = start_pt + t * axis
            r = (1.0 - t) * r_start + t * r_end
            for ca, sa in zip(cos_a, sin_a):
                pt = center + r * (ca * x_dir + sa * y_dir)
                verts.append(pt)

        faces = []
        for h_idx in range(height_segments):
            row0 = h_idx * radial_segments
            row1 = (h_idx + 1) * radial_segments
            for r_idx in range(radial_segments):
                r_next = (r_idx + 1) % radial_segments
                v00 = row0 + r_idx
                v01 = row0 + r_next
                v10 = row1 + r_idx
                v11 = row1 + r_next
                faces.append([v00, v10, v11])
                faces.append([v00, v11, v01])

        return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)

    def _create_ellipsoid(self, center, radii, stacks=12, slices=16):
        center = np.asarray(center, dtype=np.float32)
        rx, ry, rz = radii
        verts = []
        for i in range(stacks + 1):
            phi = np.pi * i / stacks
            sp, cp = np.sin(phi), np.cos(phi)
            for j in range(slices):
                theta = 2.0 * np.pi * j / slices
                x = rx * sp * np.cos(theta)
                y = ry * cp
                z = rz * sp * np.sin(theta)
                verts.append(center + np.array([x, y, z], dtype=np.float32))

        faces = []
        for i in range(stacks):
            row0 = i * slices
            row1 = (i + 1) * slices
            for j in range(slices):
                j_next = (j + 1) % slices
                v00 = row0 + j
                v01 = row0 + j_next
                v10 = row1 + j
                v11 = row1 + j_next
                faces.append([v00, v10, v11])
                faces.append([v00, v11, v01])

        return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)

    def reconstruct_parametric_mesh(self):
        # Anatomical landmarks along Y (meters, standing upright from y = 0)
        y_ankle = 0.06
        y_knee = y_ankle + 0.48 * self.est_leg_length
        y_hip = self.est_leg_length
        y_waist = y_hip + 0.35 * self.torso_length
        y_chest = y_hip + 0.72 * self.torso_length
        y_shoulder = y_hip + self.torso_length
        y_neck = y_shoulder + 0.06 * self.est_total_height
        y_head_center = y_neck + 0.075 * self.est_total_height

        # Half-widths and depths derived from visible Step 2 measurements
        hw_hip = 0.50 * self.hip_width
        hw_waist = 0.42 * self.hip_width
        hw_chest = 0.48 * self.shoulder_width
        hw_shoulder = 0.52 * self.shoulder_width

        # Lofted torso cross-sections (from pelvis to neck)
        torso_levels = [
            (y_hip - 0.04, hw_hip * 0.95, hw_hip * 0.65),
            (y_hip,        hw_hip * 1.05, hw_hip * 0.70),
            (y_waist,      hw_waist,      hw_waist * 0.72),
            (y_chest,      hw_chest,      hw_chest * 0.68),
            (y_shoulder,   hw_shoulder,   hw_shoulder * 0.55),
            (y_neck,       0.065,         0.065),
        ]

        slices = 24
        angles = np.linspace(0.0, 2.0 * np.pi, slices, endpoint=False, dtype=np.float32)
        all_verts = []
        all_faces = []

        for y_val, rx, rz in torso_levels:
            for ang in angles:
                all_verts.append([rx * np.cos(ang), y_val, rz * np.sin(ang)])

        for lvl in range(len(torso_levels) - 1):
            r0 = lvl * slices
            r1 = (lvl + 1) * slices
            for s in range(slices):
                s_next = (s + 1) % slices
                all_faces.append([r0 + s, r1 + s, r1 + s_next])
                all_faces.append([r0 + s, r1 + s_next, r0 + s_next])

        all_verts = np.array(all_verts, dtype=np.float32)
        all_faces = np.array(all_faces, dtype=np.int32)

        def append_part(v_new, f_new):
            nonlocal all_verts, all_faces
            if len(v_new) == 0:
                return
            offset = len(all_verts)
            all_verts = np.vstack([all_verts, v_new])
            all_faces = np.vstack([all_faces, f_new + offset])

        # Head
        head_rx = 0.082 * (self.est_total_height / 1.70)
        head_ry = 0.105 * (self.est_total_height / 1.70)
        head_rz = 0.095 * (self.est_total_height / 1.70)
        v_head, f_head = self._create_ellipsoid([0.0, y_head_center, 0.01], [head_rx, head_ry, head_rz])
        append_part(v_head, f_head)

        # Left & Right Arms (A-pose)
        arm_len = 0.33 * self.est_total_height
        for side in (-1.0, 1.0):
            p_sh = [side * hw_shoulder, y_shoulder - 0.02, 0.0]
            p_el = [side * (hw_shoulder + 0.14 * arm_len), y_shoulder - 0.52 * arm_len, -0.01]
            p_wr = [side * (hw_shoulder + 0.22 * arm_len), y_shoulder - 0.98 * arm_len, 0.02]
            v_ua, f_ua = self._create_limb_tube(p_sh, p_el, 0.052, 0.042)
            v_fa, f_fa = self._create_limb_tube(p_el, p_wr, 0.041, 0.030)
            append_part(v_ua, f_ua)
            append_part(v_fa, f_fa)

        # Inferred Left & Right Legs (hip -> knee -> ankle -> foot)
        leg_x = 0.52 * hw_hip
        for side in (-1.0, 1.0):
            p_hip = [side * leg_x, y_hip, 0.0]
            p_kn = [side * (leg_x * 0.92), y_knee, 0.01]
            p_an = [side * (leg_x * 0.88), y_ankle, 0.0]
            p_toe = [side * (leg_x * 0.88), 0.02, 0.14]
            v_th, f_th = self._create_limb_tube(p_hip, p_kn, hw_hip * 0.56, 0.058)
            v_ca, f_ca = self._create_limb_tube(p_kn, p_an, 0.056, 0.038)
            v_ft, f_ft = self._create_limb_tube(p_an, p_toe, 0.038, 0.028, radial_segments=12, height_segments=4)
            append_part(v_th, f_th)
            append_part(v_ca, f_ca)
            append_part(v_ft, f_ft)

        return all_verts, all_faces

    def export_obj(self, output_obj_path="reconstructed_body.obj"):
        if os.path.exists(self.smpl_weights_path):
            print(f"Found official SMPL weights ({self.smpl_weights_path}). Evaluating exact mesh...")
            vertices, faces = self.reconstruct_from_smpl_weights()
            mode = "SMPL Parametric Mesh"
        else:
            print("SMPL_NEUTRAL.npz not found. Generating built-in anthropometric 3D body mesh...")
            vertices, faces = self.reconstruct_parametric_mesh()
            mode = "Built-in Anthropometric Mesh"

        with open(output_obj_path, "w", encoding="utf-8") as f:
            f.write(f"# Reconstructed 3D Body Mesh ({mode})\n")
            f.write(f"# Estimated Standing Height: {self.est_total_height:.3f} m\n")
            for v in vertices:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in faces:
                # OBJ indices are 1-based
                f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")

        bounds_min = vertices.min(axis=0)
        bounds_max = vertices.max(axis=0)
        span = bounds_max - bounds_min

        print(f"\n=== Step 3: 3D Body Mesh Exported ===")
        print(f"Mode:          {mode}")
        print(f"Vertices:      {len(vertices)}")
        print(f"Triangles:     {len(faces)}")
        print(f"3D Bounding Box (W x H x D): {span[0]:.3f}m x {span[1]:.3f}m x {span[2]:.3f}m")
        print(f"Saved OBJ to:  {output_obj_path}")
        return output_obj_path


if __name__ == "__main__":
    reconstructor = BodyMeshReconstructor(
        shape_npz_path="estimated_body_shape.npz",
        smpl_weights_path="SMPL_NEUTRAL.npz",
    )
    reconstructor.export_obj("reconstructed_body.obj")

