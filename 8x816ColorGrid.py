import os
import sys
import math
import colorsys
from PIL import Image, ImageDraw

class PureHue8x8GridMapper:
    """
    Universal 8x8 pure-hue grid mapper and automatic color harmonizer
    using the exact 16-color palette starting at Pure Blue (0, 0, 255),
    plus full-resolution 8x8 grid overlays (before and after harmonization)
    blended at tint_strength with 2-pixel grid lines.
    Compatible with Pydroid 3 (Android) and Windows 11.
    """

    # Exact 16 Pure-Hue Palette from Video Averager Class (starting at Pure Blue)
    RAW_16_PALETTE = [
        ("Pure Blue",         (  0,   0, 255)),  # 1
        ("Cerulean Blue",     (  0,  95, 255)),  # 2
        ("Sky Blue",          (  0, 191, 255)),  # 3
        ("Aquamarine / Cyan", (  0, 255, 223)),  # 4
        ("Mint Green",        (  0, 255, 127)),  # 5
        ("Kelly Green",       (  0, 255,  31)),  # 6
        ("Lime Green",        ( 63, 255,   0)),  # 7
        ("Chartreuse",        (159, 255,   0)),  # 8
        ("Pure Yellow",       (255, 255,   0)),  # 9
        ("Safety Orange",     (255, 159,   0)),  # 10
        ("Red-Orange",        (255,  63,   0)),  # 11
        ("Pure Red",          (255,   0,  31)),  # 12
        ("Fuchsia / Pink",    (255,   0, 127)),  # 13
        ("Magenta",           (255,   0, 223)),  # 14
        ("Deep Purple",       (191,   0, 255)),  # 15
        ("Indigo / Violet",   ( 95,   0, 255)),  # 16
    ]

    def __init__(self, grid_size=8, preview_size=512, line_width=2, line_color=(20, 20, 20)):
        self.grid_size = grid_size
        self.preview_size = preview_size
        self.line_width = line_width
        self.line_color = line_color

        # Build (name, exact_hsv_hue_deg, rgb) tuples in exact list order
        self.PURE_HUE_16_PALETTE = []
        for name, rgb in self.RAW_16_PALETTE:
            deg = self.rgb_to_hue_degrees(*rgb)
            self.PURE_HUE_16_PALETTE.append((name, round(deg, 2), rgb))

        # Precompute clockwise hue-sorted indices for building contiguous analogous arcs
        self.HUE_SORTED_INDICES = sorted(
            range(16), key=lambda i: self.PURE_HUE_16_PALETTE[i][1]
        )

    @staticmethod
    def rgb_to_hue_degrees(r, g, b):
        """Converts an 8-bit RGB triple to an HSV hue angle in [0, 360)."""
        h, _, _ = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        return (h * 360.0) % 360.0

    @staticmethod
    def circular_distance(deg_a, deg_b):
        """Shortest angular distance in degrees on a 360-degree hue wheel."""
        diff = abs(deg_a - deg_b) % 360.0
        return min(diff, 360.0 - diff)

    @staticmethod
    def signed_circular_diff(target_deg, source_deg):
        """Signed shortest angular step in [-180, +180] from source_deg to target_deg."""
        return (target_deg - source_deg + 180.0) % 360.0 - 180.0

    def map_hue_to_16_palette(self, hue_deg):
        """Snaps a 0-360 hue angle to the closest pure-hue entry by circular hue distance."""
        best_idx = min(
            range(16),
            key=lambda i: self.circular_distance(hue_deg, self.PURE_HUE_16_PALETTE[i][1]),
        )
        return best_idx, self.PURE_HUE_16_PALETTE[best_idx]
    def get_whole_image_euclidean_hue(self, rgb_img):
        """
        Computes the whole-frame raw average RGB triple and finds the closest match
        among the exact 16 pure-hue colors using unscaled 3D Euclidean RGB distance,
        matching the 4-frame video averager class 100% identically:
          - Safety Orange (255, 159, 0) on warm indoor portraits
          - Fuchsia / Pink (255, 0, 127) on Bhaisajyaguru
        """
        pixels = list(rgb_img.getdata())
        count = len(pixels)
        avg_r = sum(p[0] for p in pixels) / count
        avg_g = sum(p[1] for p in pixels) / count
        avg_b = sum(p[2] for p in pixels) / count

        best_idx = 0
        best_dist_sq = float("inf")

        for idx, (_, _, (pr, pg, pb)) in enumerate(self.PURE_HUE_16_PALETTE):
            dist_sq = (avg_r - pr) ** 2 + (avg_g - pg) ** 2 + (avg_b - pb) ** 2
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_idx = idx

        avg_rgb_rounded = (round(avg_r, 1), round(avg_g, 1), round(avg_b, 1))
        return best_idx, self.PURE_HUE_16_PALETTE[best_idx], avg_rgb_rounded

    def build_euclidean_driven_harmony_sets(self, euc_anchor_idx):
        """
        Centers a tight 4-step analogous arc around the 3D Euclidean RGB anchor
        along the sorted 360-degree hue wheel, plus the exact 180-degree opposite
        complementary pair.
        """
        pos = self.HUE_SORTED_INDICES.index(euc_anchor_idx)
        start_pos = (pos - 2) % 16
        analogous_arc = [self.HUE_SORTED_INDICES[(start_pos + offset) % 16] for offset in range(4)]

        opp_deg_1 = (self.PURE_HUE_16_PALETTE[analogous_arc[1]][1] + 180.0) % 360.0
        opp_deg_2 = (self.PURE_HUE_16_PALETTE[analogous_arc[2]][1] + 180.0) % 360.0
        comp_1, _ = self.map_hue_to_16_palette(opp_deg_1)
        comp_2, _ = self.map_hue_to_16_palette(opp_deg_2)
        comp_pair = [comp_1] if comp_1 == comp_2 else [comp_1, comp_2]

        return analogous_arc, comp_pair

    def select_best_single_tint(self, euc_anchor_idx, analogous_arc, outlier_count):
        """
        Selects the single best analogous tint driven by the Euclidean RGB anchor:
          - If outlier_count == 0 : uses the Euclidean RGB anchor hue directly
            (e.g., Safety Orange or Fuchsia / Pink) to reinforce existing harmony.
          - If outlier_count > 0 : evaluates the two changed boundary hues
            (analogous_arc[0] vs. analogous_arc[-1]), rejecting acidic yellow-greens
            (60-130 deg) and favoring the boundary closest to the Euclidean anchor.
        """
        if outlier_count == 0:
            return (
                euc_anchor_idx,
                self.PURE_HUE_16_PALETTE[euc_anchor_idx],
                "Euclidean Anchor (Already Harmonic)",
            )

        euc_deg = self.PURE_HUE_16_PALETTE[euc_anchor_idx][1]
        candidates = [analogous_arc[0], analogous_arc[-1]]
        best_idx = candidates[0]
        best_score = float("inf")

        for idx in candidates:
            _, deg, _ = self.PURE_HUE_16_PALETTE[idx]
            anchor_dist = self.circular_distance(deg, euc_deg)
            acidic_penalty = 90.0 if 60.0 <= deg <= 130.0 else 0.0
            score = anchor_dist + acidic_penalty

            if score < best_score:
                best_score = score
                best_idx = idx

        return best_idx, self.PURE_HUE_16_PALETTE[best_idx], "Euclidean-Anchored Boundary Correction"

    def select_best_complementary_tint(self, euc_anchor_idx):
        """
        Selects the exact 180-degree complementary hue opposite the Euclidean RGB
        anchor (e.g., Cerulean Blue opposite Safety Orange, or Mint Green opposite
        Fuchsia / Pink).
        """
        opp_deg = (self.PURE_HUE_16_PALETTE[euc_anchor_idx][1] + 180.0) % 360.0
        return self.map_hue_to_16_palette(opp_deg)
    def harmonize_24bit_truecolor(self, rgb_img, center_deg, half_arc_deg=33.75, blend_strength=0.85):
        """
        Harmonizes the original photo directly in 24-bit Truecolor (16,777,216 colors)
        centered on the Euclidean RGB anchor hue (center_deg), clamping out-of-arc
        pixels smoothly while preserving exact pixel saturation (S) and luminance (V).
        """
        width, height = rgb_img.size
        src_data = list(rgb_img.getdata())

        low_bound = (center_deg - half_arc_deg) % 360.0
        high_bound = (center_deg + half_arc_deg) % 360.0

        out_data = []
        for r, g, b in src_data:
            h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            h_deg = (h * 360.0) % 360.0
            offset = self.signed_circular_diff(h_deg, center_deg)

            if abs(offset) <= half_arc_deg:
                new_h_deg = h_deg
            else:
                target_deg = high_bound if offset > 0.0 else low_bound
                delta = self.signed_circular_diff(target_deg, h_deg)
                new_h_deg = (h_deg + delta * blend_strength) % 360.0

            nr, ng, nb = colorsys.hsv_to_rgb(new_h_deg / 360.0, s, v)
            out_data.append((int(nr * 255), int(ng * 255), int(nb * 255)))

        harmonized_24bit = Image.new("RGB", (width, height))
        harmonized_24bit.putdata(out_data)
        return harmonized_24bit

    def apply_single_hue_tint(self, rgb_img, target_hue_deg, tint_strength=0.40):
        """
        Applies a unified single-color harmonic tint across an image while
        preserving natural luminance (V) and highlight balance.
        """
        width, height = rgb_img.size
        src_data = list(rgb_img.getdata())
        out_data = []

        for r, g, b in src_data:
            h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            h_deg = (h * 360.0) % 360.0

            delta = self.signed_circular_diff(target_hue_deg, h_deg)
            new_h_deg = (h_deg + delta * tint_strength) % 360.0

            highlight_taper = max(0.15, (1.0 - v) / 0.25) if v > 0.75 else 1.0
            new_s = min(1.0, s * (1.0 - 0.25 * tint_strength) + (0.24 * tint_strength * highlight_taper))

            nr, ng, nb = colorsys.hsv_to_rgb(new_h_deg / 360.0, new_s, v)
            out_data.append((int(nr * 255), int(ng * 255), int(nb * 255)))

        tinted_img = Image.new("RGB", (width, height))
        tinted_img.putdata(out_data)
        return tinted_img
    def measure_harmony(self, index_matrix, allowed_indices):
        """Computes mean circular angular error (in degrees) against allowed harmonic indices."""
        allowed_angles = [self.PURE_HUE_16_PALETTE[i][1] for i in allowed_indices]
        total_error = 0.0
        outlier_count = 0

        for row in index_matrix:
            for idx in row:
                angle = self.PURE_HUE_16_PALETTE[idx][1]
                err = min(self.circular_distance(angle, a) for a in allowed_angles)
                total_error += err
                if err > 0.0:
                    outlier_count += 1

        total_cells = self.grid_size * self.grid_size
        mean_error = total_error / total_cells
        harmony_pct = ((total_cells - outlier_count) / total_cells) * 100.0
        return round(mean_error, 2), round(harmony_pct, 2), outlier_count

    def _draw_grid_overlay(self, img):
        """Draws 2-pixel grid lines separating the 8x8 cells across any image dimensions."""
        w, h = img.size
        draw = ImageDraw.Draw(img)
        for i in range(1, self.grid_size):
            x_pos = int(round(i * w / self.grid_size))
            y_pos = int(round(i * h / self.grid_size))
            draw.line([(x_pos, 0), (x_pos, h)], fill=self.line_color, width=self.line_width)
            draw.line([(0, y_pos), (w, y_pos)], fill=self.line_color, width=self.line_width)
        draw.rectangle(
            [(0, 0), (w - 1, h - 1)],
            outline=self.line_color,
            width=self.line_width,
        )
        return img

    def _build_raw_grid(self, index_matrix):
        """Builds the raw 8x8 RGB grid image from an 8x8 index matrix."""
        raw_grid = Image.new("RGB", (self.grid_size, self.grid_size))
        raw_pixels = raw_grid.load()
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                idx = index_matrix[r][c]
                raw_pixels[c, r] = self.PURE_HUE_16_PALETTE[idx][2]
        return raw_grid

    def _render_512_grid(self, index_matrix):
        """Builds a 512x512 grid preview with 2-pixel grid lines from an 8x8 index matrix."""
        raw_grid = self._build_raw_grid(index_matrix)
        preview_img = raw_grid.resize(
            (self.preview_size, self.preview_size),
            resample=Image.Resampling.NEAREST,
        )
        return self._draw_grid_overlay(preview_img)

    def _render_photo_grid_overlay(self, rgb_img, index_matrix, tint_strength=0.40):
        """
        Resizes the 8x8 grid to the exact (width, height) of the original image,
        blends it over the original image using tint_strength as alpha opacity,
        and draws the 2-pixel grid lines on top.
        """
        raw_grid = self._build_raw_grid(index_matrix)
        resized_grid = raw_grid.resize(rgb_img.size, resample=Image.Resampling.NEAREST)
        blended = Image.blend(rgb_img, resized_grid, alpha=max(0.0, min(1.0, tint_strength)))
        return self._draw_grid_overlay(blended)
    def _build_harmonized_matrices(self, index_matrix, analogous_arc, comp_pair):
        """Builds Tight Analogous Clamped and Dynamic 180-deg Complementary matrices."""
        analogous_angles = [(i, self.PURE_HUE_16_PALETTE[i][1]) for i in analogous_arc]
        comp_angles = [(i, self.PURE_HUE_16_PALETTE[i][1]) for i in comp_pair]

        analogous_matrix = []
        complementary_matrix = []

        for row in index_matrix:
            ana_row = []
            comp_row = []
            for idx in row:
                if idx in analogous_arc:
                    ana_row.append(idx)
                    comp_row.append(idx)
                else:
                    angle = self.PURE_HUE_16_PALETTE[idx][1]
                    nearest_ana = min(
                        analogous_angles,
                        key=lambda item: self.circular_distance(angle, item[1])
                    )[0]
                    nearest_comp = min(
                        comp_angles,
                        key=lambda item: self.circular_distance(angle, item[1])
                    )[0]
                    ana_row.append(nearest_ana)
                    comp_row.append(nearest_comp)

            analogous_matrix.append(ana_row)
            complementary_matrix.append(comp_row)

        return analogous_matrix, complementary_matrix

    def _apply_harmony_to_original(self, rgb_img, orig_matrix, target_matrix, blend_strength=0.85):
        """Carries the 8x8 harmonic hue changes back onto a copy of the original image."""
        width, height = rgb_img.size
        harmonized_img = rgb_img.copy()
        out_pixels = harmonized_img.load()
        src_pixels = rgb_img.load()

        for row in range(self.grid_size):
            y0 = int(row * height / self.grid_size)
            y1 = max(int((row + 1) * height / self.grid_size), y0 + 1)

            for col in range(self.grid_size):
                x0 = int(col * width / self.grid_size)
                x1 = max(int((col + 1) * width / self.grid_size), x0 + 1)

                orig_idx = orig_matrix[row][col]
                targ_idx = target_matrix[row][col]

                if orig_idx == targ_idx:
                    continue

                target_h = self.PURE_HUE_16_PALETTE[targ_idx][1] / 360.0

                for py in range(y0, y1):
                    for px in range(x0, x1):
                        r, g, b = src_pixels[px, py]
                        h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)

                        delta = (target_h - h + 0.5) % 1.0 - 0.5
                        new_h = (h + delta * blend_strength) % 1.0

                        if v > 0.82:
                            highlight_scale = max(0.0, (1.0 - v) / 0.18)
                        else:
                            highlight_scale = 1.0

                        min_sat = 0.26 * blend_strength * highlight_scale
                        new_s = max(s, min_sat)

                        nr, ng, nb = colorsys.hsv_to_rgb(new_h, new_s, v)
                        out_pixels[px, py] = (int(nr * 255), int(ng * 255), int(nb * 255))

        return harmonized_img

    def process_image(self, image_path, output_dir=None, blend_strength=0.85, tint_strength=0.40):
        """
        Processes any image using the exact 16-color Pure Blue-start palette and
        unscaled 3D Euclidean RGB distance, including full-size before/after
        8x8 grid overlays blended at tint_strength.
        """
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(image_path))

        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size

            # Primary Anchor : Exact 3D Euclidean RGB Match (Safety Orange, Fuchsia / Pink, etc.)
            euc_idx, (euc_tint_name, euc_tint_deg, _), whole_avg_rgb = self.get_whole_image_euclidean_hue(rgb_img)
            analogous_arc, comp_pair = self.build_euclidean_driven_harmony_sets(euc_idx)

            # Algorithm 1 : Seamless 24-bit Truecolor (16,777,216 colors) harmonization
            truecolor_harmonized = self.harmonize_24bit_truecolor(
                rgb_img, center_deg=euc_tint_deg, half_arc_deg=33.75, blend_strength=blend_strength
            )

            # Algorithm 2 : 8x8 Pure-Hue Grid mapping
            index_matrix = []
            hex_matrix = []

            for row in range(self.grid_size):
                y0 = int(row * height / self.grid_size)
                y1 = max(int((row + 1) * height / self.grid_size), y0 + 1)

                row_indices = []
                row_hex = []

                for col in range(self.grid_size):
                    x0 = int(col * width / self.grid_size)
                    x1 = max(int((col + 1) * width / self.grid_size), x0 + 1)

                    block = rgb_img.crop((x0, y0, x1, y1))
                    block_data = list(block.getdata())
                    count = len(block_data)

                    avg_r = sum(p[0] for p in block_data) / count
                    avg_g = sum(p[1] for p in block_data) / count
                    avg_b = sum(p[2] for p in block_data) / count

                    hue_deg = self.rgb_to_hue_degrees(avg_r, avg_g, avg_b)
                    idx, _ = self.map_hue_to_16_palette(hue_deg)

                    row_indices.append(idx)
                    row_hex.append(f"{idx:X}")

                index_matrix.append(row_indices)
                hex_matrix.append("".join(row_hex))
            orig_err, orig_pct, outliers = self.measure_harmony(index_matrix, analogous_arc)

            ana_matrix, comp_matrix = self._build_harmonized_matrices(
                index_matrix, analogous_arc, comp_pair
            )
            ana_err, ana_pct, _ = self.measure_harmony(ana_matrix, analogous_arc)

            orig_grid_512 = self._render_512_grid(index_matrix)
            ana_grid_512 = self._render_512_grid(ana_matrix)
            comp_grid_512 = self._render_512_grid(comp_matrix)

            # Two additional full-resolution 8x8 grid overlay images (before & after)
            orig_grid_overlay = self._render_photo_grid_overlay(
                rgb_img, index_matrix, tint_strength=tint_strength
            )
            ana_grid_overlay = self._render_photo_grid_overlay(
                rgb_img, ana_matrix, tint_strength=tint_strength
            )

            ana_photo = self._apply_harmony_to_original(
                rgb_img, index_matrix, ana_matrix, blend_strength=blend_strength
            )
            comp_photo = self._apply_harmony_to_original(
                rgb_img, index_matrix, comp_matrix, blend_strength=blend_strength
            )

            _, (best_tint_name, best_tint_deg, _), tint_reason = self.select_best_single_tint(
                euc_idx, analogous_arc, outliers
            )
            _, (comp_tint_name, comp_tint_deg, _) = self.select_best_complementary_tint(euc_idx)

            # Paired Analogous Single Tints
            truecolor_best_tint_photo = self.apply_single_hue_tint(
                truecolor_harmonized, target_hue_deg=best_tint_deg, tint_strength=tint_strength
            )
            grid_8x8_best_tint_photo = self.apply_single_hue_tint(
                ana_photo, target_hue_deg=best_tint_deg, tint_strength=tint_strength
            )

            # Paired Complementary Single Tints
            truecolor_comp_tint_photo = self.apply_single_hue_tint(
                truecolor_harmonized, target_hue_deg=comp_tint_deg, tint_strength=tint_strength
            )
            grid_8x8_comp_tint_photo = self.apply_single_hue_tint(
                comp_photo, target_hue_deg=comp_tint_deg, tint_strength=tint_strength
            )

            # Paired Whole-Image Euclidean RGB Anchor Tints (Safety Orange, Fuchsia / Pink, etc.)
            truecolor_euc_tint_photo = self.apply_single_hue_tint(
                truecolor_harmonized, target_hue_deg=euc_tint_deg, tint_strength=tint_strength
            )
            grid_8x8_euc_tint_photo = self.apply_single_hue_tint(
                ana_photo, target_hue_deg=euc_tint_deg, tint_strength=tint_strength
            )

            base_name = os.path.splitext(os.path.basename(image_path))[0]
            tint_slug = best_tint_name.lower().replace(" ", "_").replace("/", "_")
            comp_slug = comp_tint_name.lower().replace(" ", "_").replace("/", "_")
            euc_slug = euc_tint_name.lower().replace(" ", "_").replace("/", "_")

            paths = {
                "truecolor_24bit_photo"     : os.path.join(output_dir, f"{base_name}_24bit_truecolor_harmonized.png"),
                "truecolor_best_tint"       : os.path.join(output_dir, f"{base_name}_24bit_best_tint_{tint_slug}.png"),
                "truecolor_comp_tint"       : os.path.join(output_dir, f"{base_name}_24bit_comp_tint_{comp_slug}.png"),
                "truecolor_euc_avg_tint"    : os.path.join(output_dir, f"{base_name}_24bit_euclidean_avg_tint_{euc_slug}.png"),
                "orig_grid"                 : os.path.join(output_dir, f"{base_name}_8x8_512px_grid.png"),
                "analogous_grid"            : os.path.join(output_dir, f"{base_name}_8x8_analogous_grid.png"),
                "complementary_grid"        : os.path.join(output_dir, f"{base_name}_8x8_complementary_grid.png"),
                "orig_grid_photo_overlay"   : os.path.join(output_dir, f"{base_name}_8x8_before_grid_overlay.png"),
                "ana_grid_photo_overlay"    : os.path.join(output_dir, f"{base_name}_8x8_after_grid_overlay.png"),
                "analogous_photo"           : os.path.join(output_dir, f"{base_name}_8x8_analogous_photo.png"),
                "grid_8x8_best_tint"        : os.path.join(output_dir, f"{base_name}_8x8_best_tint_{tint_slug}.png"),
                "complementary_photo"       : os.path.join(output_dir, f"{base_name}_8x8_complementary_photo.png"),
                "grid_8x8_comp_tint"        : os.path.join(output_dir, f"{base_name}_8x8_comp_tint_{comp_slug}.png"),
                "grid_8x8_euc_avg_tint"     : os.path.join(output_dir, f"{base_name}_8x8_euclidean_avg_tint_{euc_slug}.png"),
            }

            truecolor_harmonized.save(paths["truecolor_24bit_photo"])
            truecolor_best_tint_photo.save(paths["truecolor_best_tint"])
            truecolor_comp_tint_photo.save(paths["truecolor_comp_tint"])
            truecolor_euc_tint_photo.save(paths["truecolor_euc_avg_tint"])
            orig_grid_512.save(paths["orig_grid"])
            ana_grid_512.save(paths["analogous_grid"])
            comp_grid_512.save(paths["complementary_grid"])
            orig_grid_overlay.save(paths["orig_grid_photo_overlay"])
            ana_grid_overlay.save(paths["ana_grid_photo_overlay"])
            ana_photo.save(paths["analogous_photo"])
            grid_8x8_best_tint_photo.save(paths["grid_8x8_best_tint"])
            comp_photo.save(paths["complementary_photo"])
            grid_8x8_comp_tint_photo.save(paths["grid_8x8_comp_tint"])
            grid_8x8_euc_tint_photo.save(paths["grid_8x8_euc_avg_tint"])

            arc_names = [self.PURE_HUE_16_PALETTE[i][0] for i in analogous_arc]
            comp_names = [self.PURE_HUE_16_PALETTE[i][0] for i in comp_pair]

            return {
                "paths"    : paths,
                "orig_hex" : "".join(hex_matrix),
                "metrics"  : {
                    "whole_frame_avg_rgb"         : whole_avg_rgb,
                    "primary_euclidean_anchor"    : f"{euc_tint_name} ({euc_tint_deg} deg)",
                    "analogous_arc_names"         : arc_names,
                    "complementary_pair_names"    : comp_names,
                    "selected_best_tint"          : f"{best_tint_name} ({best_tint_deg} deg) - {tint_reason}",
                    "selected_comp_tint"          : f"{comp_tint_name} ({comp_tint_deg} deg)",
                    "orig_mean_error_deg"         : orig_err,
                    "orig_analogous_pct"          : orig_pct,
                    "outlier_cells"               : outliers,
                    "analogous_mean_error_deg"    : ana_err,
                    "analogous_pct"               : ana_pct,
                },
            }

def run_cli():
    search_dir = os.getcwd()
    valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    files = sorted(
        f for f in os.listdir(search_dir) if f.lower().endswith(valid_exts)
    )

    if not files:
        print(f"No image files found in : {search_dir}")
        sys.exit(1)

    print(f"Images in : {search_dir}\n")
    for idx, fname in enumerate(files):
        print(f"  [{idx}] {fname}")

    choice = input("\nEnter image number : ").strip()
    if not choice.isdigit() or not (0 <= int(choice) < len(files)):
        print("Invalid selection.")
        sys.exit(1)

    selected_path = os.path.join(search_dir, files[int(choice)])
    mapper = PureHue8x8GridMapper(grid_size=8, preview_size=512, line_width=2)
    result = mapper.process_image(selected_path, blend_strength=0.85, tint_strength=0.44)

    m = result["metrics"]
    print("\nUniversal Euclidean Harmony Analysis :")
    print(f"  Whole-Image Avg RGB      : {m['whole_frame_avg_rgb']}")
    print(f"  Primary Euclidean Anchor : {m['primary_euclidean_anchor']}")
    print(f"  Tight Analogous Arc      : {', '.join(m['analogous_arc_names'])}")
    print(f"  180-deg Complement Pair  : {', '.join(m['complementary_pair_names'])}")
    print(f"  Auto-Selected Best Tint  : {m['selected_best_tint']}")
    print(f"  Auto-Selected Comp Tint  : {m['selected_comp_tint']}")
    print(f"  Original Tight Fit       : {m['orig_analogous_pct']}% (Mean Error : {m['orig_mean_error_deg']} deg, Outliers : {m['outlier_cells']})")
    print(f"  Harmonized Tight Fit     : {m['analogous_pct']}% (Mean Error : {m['analogous_mean_error_deg']} deg)")

    print("\nSaved Output Files :")
    for label, path in result["paths"].items():
        print(f"  {label:<25} : {path}")

if __name__ == "__main__":
    run_cli()
