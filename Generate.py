import os
import numpy as np
from PIL import Image, ImageDraw


class MeshAnthropometryAndRenderer:
    def __init__(self, obj_path="reconstructed_body.obj"):
        if not os.path.exists(obj_path):
            raise FileNotFoundError(
                f"Missing '{obj_path}'. Run Step 3 (reconstruct_3d_mesh.py) first."
            )
        self.obj_path = obj_path
        self.vertices, self.faces = self._load_obj(obj_path)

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

    def _slice_mesh_at_y(self, y_plane, x_filter=None):
        """Intersect all mesh triangles with horizontal plane Y = y_plane."""
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]

        y0, y1, y2 = v0[:, 1], v1[:, 1], v2[:, 1]
        y_min = np.minimum(np.minimum(y0, y1), y2)
        y_max = np.maximum(np.maximum(y0, y1), y2)

        mask = (y_min <= y_plane) & (y_max >= y_plane) & ((y_max - y_min) > 1e-7)
        tri_indices = np.where(mask)[0]

        points_2d = []
        for idx in tri_indices:
            tri = self.vertices[self.faces[idx]]
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                ya, yb = tri[a, 1], tri[b, 1]
                if (ya <= y_plane <= yb) or (yb <= y_plane <= ya):
                    denom = yb - ya
                    if abs(denom) > 1e-8:
                        t = (y_plane - ya) / denom
                        if 0.0 <= t <= 1.0:
                            pt = tri[a] + t * (tri[b] - tri[a])
                            pts.append(pt)
            if len(pts) >= 2:
                mid_x = 0.5 * (pts[0][0] + pts[1][0])
                if x_filter is None or x_filter(mid_x):
                    points_2d.append([pts[0][0], pts[0][2]])
                    points_2d.append([pts[1][0], pts[1][2]])

        if len(points_2d) < 3:
            return 0.0

        pts_arr = np.unique(np.round(np.array(points_2d, dtype=np.float32), 5), axis=0)
        if len(pts_arr) < 3:
            return 0.0

        # Order points angularly around centroid and compute closed loop perimeter
        center = pts_arr.mean(axis=0)
        angles = np.arctan2(pts_arr[:, 1] - center[1], pts_arr[:, 0] - center[0])
        ordered = pts_arr[np.argsort(angles)]
        rolled = np.roll(ordered, -1, axis=0)
        perimeter = float(np.sum(np.linalg.norm(rolled - ordered, axis=1)))
        return perimeter
    def compute_circumferences(self, output_txt="body_circumferences.txt"):
        y_min = float(np.min(self.vertices[:, 1]))
        y_max = float(np.max(self.vertices[:, 1]))
        height = y_max - y_min

        total_inches = height * 39.3701
        feet = int(total_inches // 12)
        rem_inches = total_inches % 12.0
        if rem_inches >= 11.95:
            feet += 1
            rem_inches = 0.0

        # Standard anatomical height fractions from floor
        y_chest = y_min + 0.72 * height
        y_waist = y_min + 0.61 * height
        y_hip = y_min + 0.51 * height
        y_thigh = y_min + 0.42 * height

        # Filter out arms when slicing chest/waist (keep central torso X band)
        torso_half_band = 0.22 * height
        in_torso = lambda x: abs(x) <= torso_half_band
        left_thigh_band = lambda x: (-torso_half_band <= x < -0.005)

        chest_circ = self._slice_mesh_at_y(y_chest, x_filter=in_torso)
        waist_circ = self._slice_mesh_at_y(y_waist, x_filter=in_torso)
        hip_circ = self._slice_mesh_at_y(y_hip, x_filter=in_torso)
        thigh_circ = self._slice_mesh_at_y(y_thigh, x_filter=left_thigh_band)

        report_lines = [
            "=== 3D Mesh Cutting-Plane Anthropometric Report ===",
            f"Source Mesh           : {self.obj_path}",
            f"Total Mesh Height     : {height:.3f} m ({feet} ft {rem_inches:.1f} in / {total_inches:.1f} in)",
            f"Chest Circumference   : {chest_circ * 100:.1f} cm ({chest_circ * 39.3701:.1f} in)",
            f"Waist Circumference   : {waist_circ * 100:.1f} cm ({waist_circ * 39.3701:.1f} in)",
            f"Hip Circumference     : {hip_circ * 100:.1f} cm ({hip_circ * 39.3701:.1f} in)",
            f"Thigh Circumference   : {thigh_circ * 100:.1f} cm ({thigh_circ * 39.3701:.1f} in)",
            f"Waist-to-Hip Ratio    : {waist_circ / max(hip_circ, 1e-6):.2f}",
        ]
        report_text = "\n".join(report_lines)

        print("\n" + report_text)

        with open(output_txt, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")
        print(f"Saved circumference report to: {output_txt}")

        return {
            "height_m": height,
            "height_ft": feet,
            "height_in": rem_inches,
            "chest_cm": chest_circ * 100.0,
            "waist_cm": waist_circ * 100.0,
            "hip_cm": hip_circ * 100.0,
            "thigh_cm": thigh_circ * 100.0,
        }

    def render_three_view(self, output_png="mesh_3view_preview.png", panel_w=420, panel_h=720):
        # Extract unique triangle edges for fast wireframe rendering
        e01 = self.faces[:, [0, 1]]
        e12 = self.faces[:, [1, 2]]
        e20 = self.faces[:, [2, 0]]
        edges = np.vstack([e01, e12, e20])
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)

        center = 0.5 * (self.vertices.min(axis=0) + self.vertices.max(axis=0))
        centered = self.vertices - center
        max_span = float(np.max(self.vertices.max(axis=0) - self.vertices.min(axis=0)))
        scale = (panel_h * 0.82) / max(max_span, 1e-6)

        views = [
            ("FRONT (0 deg)", 0.0),
            ("3/4 VIEW (38 deg)", np.deg2rad(38.0)),
            ("SIDE PROFILE (90 deg)", np.deg2rad(90.0)),
        ]

        canvas = Image.new("RGB", (panel_w * len(views), panel_h), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)

        for idx, (label, yaw) in enumerate(views):
            cos_y, sin_y = np.cos(yaw), np.sin(yaw)
            rx = centered[:, 0] * cos_y + centered[:, 2] * sin_y
            ry = centered[:, 1]
            rz = -centered[:, 0] * sin_y + centered[:, 2] * cos_y

            x_offset = idx * panel_w + panel_w * 0.5
            y_offset = panel_h * 0.52

            px = x_offset + rx * scale
            py = y_offset - ry * scale

            # Painter's algorithm: sort edges back-to-front by Z depth
            edge_z = 0.5 * (rz[edges[:, 0]] + rz[edges[:, 1]])
            order = np.argsort(edge_z)
            z_min, z_max = float(edge_z.min()), float(edge_z.max())
            z_range = max(z_max - z_min, 1e-6)

            for e_idx in order:
                a, b = edges[e_idx]
                depth_norm = (edge_z[e_idx] - z_min) / z_range
                c_r = int(45 + 95 * depth_norm)
                c_g = int(120 + 135 * depth_norm)
                c_b = int(165 + 90 * depth_norm)
                draw.line(
                    [(float(px[a]), float(py[a])), (float(px[b]), float(py[b]))],
                    fill=(c_r, c_g, c_b),
                    width=1,
                )

            if idx > 0:
                draw.line([(idx * panel_w, 0), (idx * panel_w, panel_h)], fill=(45, 50, 62), width=2)
            draw.text((idx * panel_w + 16, 16), label, fill=(235, 240, 248))

        canvas.save(output_png)
        print(f"\n=== Step 4B: 3-View Preview Rendered ===")
        print(f"Saved 3-angle wireframe render to: {output_png}")
        return output_png


if __name__ == "__main__":
    analyzer = MeshAnthropometryAndRenderer("reconstructed_body.obj")
    analyzer.compute_circumferences("body_circumferences.txt")
    analyzer.render_three_view("mesh_3view_preview.png")
