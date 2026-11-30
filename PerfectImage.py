import os
import time
import numpy as np
from PIL import Image, ImageDraw


class IsiWarePowerOfTwoGridWin11:
    """
    Windows 11 Python class that scans only the current working directory via text input,
    converts any image into a power-of-two square grid (1x1 up to 2048x2048), quantizes
    pixels to a power-of-two palette (1 up to 16,777,216) derived from the 16 anchor
    colors, and saves both the raw grid image and a preview with 1-pixel thin grid lines.
    """

    BASE_16_COLORS = np.array((
        (0, 0, 255),      # 1. Pure Blue (Start)
        (0, 95, 255),     # 2. Cerulean Blue
        (0, 191, 255),    # 3. Sky Blue
        (0, 255, 223),    # 4. Aquamarine / Cyan
        (0, 255, 127),    # 5. Mint Green
        (0, 255, 31),     # 6. Kelly Green
        (63, 255, 0),     # 7. Lime Green
        (159, 255, 0),    # 8. Chartreuse
        (255, 255, 0),    # 9. Pure Yellow
        (255, 159, 0),    # 10. Safety Orange
        (255, 63, 0),     # 11. Red-Orange
        (255, 0, 31),     # 12. Pure Red
        (255, 0, 127),    # 13. Fuchsia / Pink
        (255, 0, 223),    # 14. Magenta
        (191, 0, 255),    # 15. Deep Purple
        (95, 0, 255),     # 16. Indigo / Violet
    ), dtype=np.float32)

    VALID_GRID_SIZES = tuple(2**i for i in range(0, 12))       # 1 to 2048
    VALID_COLOR_COUNTS = tuple(2**i for i in range(0, 25))     # 1 to 16,777,216

    def __init__(self):
        self.cwd = os.getcwd()
        self.supported_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.gif', '.tiff')

    def select_image_from_cwd(self):
        """Lists images only in the current working directory and takes text input."""
        files = sorted(
            f for f in os.listdir(self.cwd)
            if os.path.isfile(os.path.join(self.cwd, f)) and f.lower().endswith(self.supported_exts)
        )

        print(f"\n=== Current Working Directory: {self.cwd} ===")
        if files:
            print("Available images:")
            for idx, fname in enumerate(files, start=1):
                print(f"({idx}) {fname}")
        else:
            print("No supported image files found in the current working directory.")

        while True:
            entry = input("\nEnter image number or filename in current folder: ").strip().strip('"').strip("'")
            if entry.isdigit() and 1 <= int(entry) <= len(files):
                return os.path.join(self.cwd, files.__getitem__(int(entry) - 1))
            candidate = os.path.join(self.cwd, entry)
            if os.path.isfile(candidate):
                return candidate
            print("File not found in current working directory. Try again.")

    def prompt_power_of_two(self, label, valid_values):
        """Prompts via text input until an exact power of two is entered."""
        print(f"\n=== Select {label} ===")
        print(f"Valid powers of 2: {', '.join(str(v) for v in valid_values)}")
        while True:
            raw = input(f"Enter {label}: ").strip().replace(",", "")
            if raw.isdigit():
                val = int(raw)
                if val in valid_values:
                    return val
            print(f"Invalid input. Must be an exact power of 2 between {min(valid_values)} and {max(valid_values)}.")

    def generate_derived_palette(self, num_colors):
        """Derives an exact power-of-two palette (1 to 16,777,216) from the 16 base colors."""
        if num_colors == 1:
            return np.take(self.BASE_16_COLORS, (0,), axis=0).astype(np.uint8)

        if num_colors <= 16:
            indices = np.linspace(0, 16, num_colors, endpoint=False).astype(int)
            return np.take(self.BASE_16_COLORS, indices, axis=0).astype(np.uint8)

        first_color = np.take(self.BASE_16_COLORS, (0,), axis=0)
        closed_ring = np.vstack((self.BASE_16_COLORS, first_color))
        ring_positions = np.arange(17, dtype=np.float32)
        ring_r, ring_g, ring_b = closed_ring.T

        if num_colors <= 65536:
            sample_positions = np.linspace(0, 16, num_colors, endpoint=False, dtype=np.float32)
            r = np.interp(sample_positions, ring_positions, ring_r)
            g = np.interp(sample_positions, ring_positions, ring_g)
            b = np.interp(sample_positions, ring_positions, ring_b)
            palette = np.stack((r, g, b), axis=-1)
            return np.clip(np.rint(palette), 0, 255).astype(np.uint8)

        hue_steps = 4096
        tone_steps = num_colors // hue_steps

        sample_positions = np.linspace(0, 16, hue_steps, endpoint=False, dtype=np.float32)
        base_r = np.interp(sample_positions, ring_positions, ring_r)
        base_g = np.interp(sample_positions, ring_positions, ring_g)
        base_b = np.interp(sample_positions, ring_positions, ring_b)
        base_hues = np.stack((base_r, base_g, base_b), axis=-1)

        half_tones = tone_steps // 2
        shades = np.linspace(0.05, 1.0, half_tones, endpoint=True, dtype=np.float32)
        raw_tints = np.linspace(0.0, 0.95, tone_steps - half_tones + 1, endpoint=True, dtype=np.float32)
        tints = np.delete(raw_tints, 0)

        hues_3d = np.expand_dims(base_hues, 1)
        shade_colors = hues_3d * np.expand_dims(shades, (0, 2))
        tint_colors = hues_3d + (255.0 - hues_3d) * np.expand_dims(tints, (0, 2))

        full_palette = np.concatenate((shade_colors, tint_colors), axis=1).reshape(-1, 3)
        return np.clip(np.rint(full_palette), 0, 255).astype(np.uint8)
    def map_pixels_to_palette(self, img_array, palette):
        """Maps every pixel to the nearest RGB color in the derived palette within RAM limits."""
        h, w, _ = img_array.shape
        flat_pixels = img_array.reshape(-1, 3).astype(np.float32)
        total_pixels = len(flat_pixels)
        mapped_chunks = []

        palette_float = palette.astype(np.float32)
        num_palette = len(palette_float)

        if num_palette <= 4096:
            pixel_chunk = 8192
            for start in range(0, total_pixels, pixel_chunk):
                end = min(start + pixel_chunk, total_pixels)
                chunk = np.take(flat_pixels, range(start, end), axis=0)
                diff = np.expand_dims(chunk, 1) - np.expand_dims(palette_float, 0)
                dist_sq = np.sum(diff * diff, axis=-1)
                nearest_idx = np.argmin(dist_sq, axis=1)
                mapped_chunks.append(np.take(palette, nearest_idx, axis=0))
        else:
            pixel_chunk = 2048
            palette_chunk = 4096
            for p_start in range(0, total_pixels, pixel_chunk):
                p_end = min(p_start + pixel_chunk, total_pixels)
                block_len = p_end - p_start
                p_block = np.take(flat_pixels, range(p_start, p_end), axis=0)

                best_dist = np.full((block_len,), np.inf, dtype=np.float32)
                best_idx = np.zeros((block_len,), dtype=np.int64)

                for c_start in range(0, num_palette, palette_chunk):
                    c_end = min(c_start + palette_chunk, num_palette)
                    c_block = np.take(palette_float, range(c_start, c_end), axis=0)

                    diff = np.expand_dims(p_block, 1) - np.expand_dims(c_block, 0)
                    dist_sq = np.sum(diff * diff, axis=-1)
                    local_min_idx = np.argmin(dist_sq, axis=1)
                    local_min_dist = np.min(dist_sq, axis=1)

                    improve = local_min_dist < best_dist
                    best_dist = np.where(improve, local_min_dist, best_dist)
                    best_idx = np.where(improve, local_min_idx + c_start, best_idx)

                mapped_chunks.append(np.take(palette, best_idx, axis=0))

        mapped_flat = np.vstack(mapped_chunks)
        return mapped_flat.reshape(h, w, 3)

    def render_with_thin_grid_lines(self, grid_img, grid_size):
        """
        Upscales the NxN grid image so each cell is clearly visible (at least 1024px wide,
        or 2px per cell at 2048x2048) and draws 1-pixel thin grid lines around every cell.
        """
        target_canvas = max(1024, grid_size * 2)
        cell_size = max(2, target_canvas // grid_size)
        canvas_size = grid_size * cell_size

        preview = grid_img.resize((canvas_size, canvas_size), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(preview)
        line_color = (40, 40, 40)

        for i in range(0, canvas_size, cell_size):
            draw.line(((i, 0), (i, canvas_size - 1)), fill=line_color, width=1)
            draw.line(((0, i), (canvas_size - 1, i)), fill=line_color, width=1)

        draw.rectangle((0, 0, canvas_size - 1, canvas_size - 1), outline=line_color, width=1)
        return preview

    def get_save_directory(self):
        """Saves to current working directory, falling back to Windows User Pictures if read-only."""
        try:
            test_file = os.path.join(self.cwd, ".write_test.tmp")
            with open(test_file, "w") as f:
                f.write("ok")
            os.remove(test_file)
            return self.cwd
        except OSError:
            fallback_dir = os.path.join(os.path.expanduser("~"), "Pictures")
            os.makedirs(fallback_dir, exist_ok=True)
            return fallback_dir

    def run(self):
        """Runs the text-only Windows 11 workflow."""
        image_path = self.select_image_from_cwd()
        num_colors = self.prompt_power_of_two(
            "number of colors (1 to 16,777,216)", self.VALID_COLOR_COUNTS
        )
        grid_size = self.prompt_power_of_two(
            "grid dimension N for NxN grid (1 to 2048)", self.VALID_GRID_SIZES
        )

        print(f"\nLoading {os.path.basename(image_path)}...")
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            grid_img = rgb_img.resize((grid_size, grid_size), Image.Resampling.BILINEAR)
            grid_array = np.array(grid_img, dtype=np.uint8)

        print(f"Deriving {num_colors:,}-color palette from the 16 base colors...")
        palette = self.generate_derived_palette(num_colors)

        print("Mapping pixels to nearest derived palette colors...")
        quantized_array = self.map_pixels_to_palette(grid_array, palette)

        raw_grid_img = Image.fromarray(quantized_array, mode="RGB")
        gridded_preview_img = self.render_with_thin_grid_lines(raw_grid_img, grid_size)

        save_dir = self.get_save_directory()
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        base_name, _ = os.path.splitext(os.path.basename(image_path))

        raw_path = os.path.join(
            save_dir, f"{base_name}_IsiWare_{grid_size}x{grid_size}_{num_colors}c_raw_{timestamp}.png"
        )
        grid_path = os.path.join(
            save_dir, f"{base_name}_IsiWare_{grid_size}x{grid_size}_{num_colors}c_gridlines_{timestamp}.png"
        )

        raw_grid_img.save(raw_path, format="PNG")
        gridded_preview_img.save(grid_path, format="PNG")

        unique_used = len(np.unique(quantized_array.reshape(-1, 3), axis=0))
        print("\n=== Complete ===")
        print(f"Grid Size      : {grid_size}x{grid_size} ({grid_size * grid_size:,} cells)")
        print(f"Palette Size   : {num_colors:,} colors")
        print(f"Colors Used    : {unique_used:,} unique colors")
        print(f"Raw Grid Saved : {raw_path}")
        print(f"Gridlines Saved: {grid_path}")


if __name__ == "__main__":
    app = IsiWarePowerOfTwoGridWin11()
    app.run()

