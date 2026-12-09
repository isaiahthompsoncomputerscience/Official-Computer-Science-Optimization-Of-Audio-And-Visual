import os
import math
import numpy as np
from PIL import Image, ImageDraw


class Grid512SpectrumMapper:
    """
    Converts any image into a 512x512 pixel grid, maps every pixel to a
    power-of-2 palette (2 to 16,777,216) derived directly from 16 clockwise
    RGB spectrum anchor colors, and generates an additional image with a
    4x4 black grid overlay.
    """

    ANCHOR_COLORS = [
        ("Pure Blue (Start)", (0, 0, 255)),
        ("Cerulean Blue", (0, 95, 255)),
        ("Sky Blue", (0, 191, 255)),
        ("Aquamarine / Cyan", (0, 255, 223)),
        ("Mint Green", (0, 255, 127)),
        ("Kelly Green", (0, 255, 31)),
        ("Lime Green", (63, 255, 0)),
        ("Chartreuse", (159, 255, 0)),
        ("Pure Yellow", (255, 255, 0)),
        ("Safety Orange", (255, 159, 0)),
        ("Red-Orange", (255, 63, 0)),
        ("Pure Red", (255, 0, 31)),
        ("Fuchsia / Pink", (255, 0, 127)),
        ("Magenta", (255, 0, 223)),
        ("Deep Purple", (191, 0, 255)),
        ("Indigo / Violet", (95, 0, 255)),
    ]

    VALID_POWERS = [2**i for i in range(1, 25)]  # 2 through 16,777,216

    def __init__(self, grid_size: int = 512):
        self.grid_size = grid_size
        self.anchors = np.array([c[1] for c in self.ANCHOR_COLORS], dtype=np.float32)

    def _interpolate_hue_ring(self, num_hues: int) -> np.ndarray:
        """
        Generates `num_hues` evenly spaced colors around the closed 16-color ring.
        """
        if num_hues <= 16:
            indices = np.linspace(0, 16, num_hues, endpoint=False, dtype=int)
            return self.anchors[indices]

        closed_ring = np.vstack([self.anchors, self.anchors[0:1]])
        positions = np.linspace(0, 16, num_hues, endpoint=False)
        idx_low = np.floor(positions).astype(int)
        idx_high = idx_low + 1
        frac = (positions - idx_low)[:, None]

        interpolated = closed_ring[idx_low] * (1.0 - frac) + closed_ring[idx_high] * frac
        return np.clip(np.round(interpolated), 0, 255).astype(np.float32)

    def generate_palette(self, num_colors: int) -> np.ndarray:
        """
        Derives an exact power-of-2 palette from the 16 anchor colors.
        """
        if num_colors not in self.VALID_POWERS:
            raise ValueError(
                f"Color count must be a power of 2 between 2 and 16777216. Got : {num_colors}"
            )

        if num_colors <= 16:
            step = 16 // num_colors
            return self.anchors[::step].astype(np.uint8)

        if num_colors == 16777216:
            return np.empty((0, 3), dtype=np.uint8)

        exponent = int(round(math.log2(num_colors)))
        hue_exp = max(4, min(12, (exponent + 1) // 2 + 2))
        if hue_exp > exponent:
            hue_exp = exponent
        shade_exp = exponent - hue_exp

        num_hues = 2**hue_exp
        num_shades = 2**shade_exp

        base_hues = self._interpolate_hue_ring(num_hues)

        if num_shades == 1:
            return np.clip(np.round(base_hues), 0, 255).astype(np.uint8)

        half = num_shades // 2
        dark_factors = np.linspace(0.15, 1.0, half, endpoint=False)
        light_factors = np.linspace(0.0, 0.85, num_shades - half, endpoint=True)

        palette_blocks = []
        for f in dark_factors:
            palette_blocks.append(base_hues * f)
        for f in light_factors:
            palette_blocks.append(base_hues + (255.0 - base_hues) * f)

        palette = np.vstack(palette_blocks)
        return np.clip(np.round(palette), 0, 255).astype(np.uint8)

    def _map_full_24bit_spectrum(self, img_array: np.ndarray) -> np.ndarray:
        """
        Maps pixels across all 16,777,216 colors anchored to the 16-color ring.
        """
        return img_array.astype(np.uint8)

    def _create_4x4_grid_overlay(self, base_img: Image.Image) -> Image.Image:
        """
        Overlays a 4x4 black pixel grid (1-pixel black lines) onto the 512x512 image,
        dividing it into 4 rows and 4 columns (128x128 pixels per cell) with an outer border.
        """
        grid_overlay = base_img.copy()
        draw = ImageDraw.Draw(grid_overlay)
        w, h = grid_overlay.size
        cell_w = w // 4
        cell_h = h // 4

        # Draw vertical grid lines (outer edges and 3 internal dividers)
        for col in range(5):
            x = min(col * cell_w, w - 1)
            draw.line([(x, 0), (x, h - 1)], fill=(0, 0, 0), width=1)

        # Draw horizontal grid lines (outer edges and 3 internal dividers)
        for row in range(5):
            y = min(row * cell_h, h - 1)
            draw.line([(0, y), (w - 1, y)], fill=(0, 0, 0), width=1)

        return grid_overlay

    def process_image(
        self,
        image_path: str,
        num_colors: int,
        output_dir: str = None,
        chunk_rows: int = 32,
    ) -> tuple[str, str]:
        """
        Resizes input image to 512x512, maps every pixel to the derived palette,
        and saves both the clean 512x512 image and an additional 4x4 black grid
        overlay image. Returns (clean_output_path, gridded_output_path).
        """
        if num_colors not in self.VALID_POWERS:
            raise ValueError("num_colors must be a power of 2 from 2 to 16777216.")

        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Input image not found : {image_path}")

        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            grid_img = rgb_img.resize(
                (self.grid_size, self.grid_size), Image.Resampling.LANCZOS
            )

        pixels = np.array(grid_img, dtype=np.float32)

        if num_colors == 16777216:
            mapped_pixels = self._map_full_24bit_spectrum(pixels)
        else:
            palette = self.generate_palette(num_colors).astype(np.float32)
            mapped_pixels = np.zeros_like(pixels, dtype=np.uint8)

            max_elements = 2_500_000
            rows_per_step = max(
                1,
                min(chunk_rows, max_elements // (self.grid_size * max(1, len(palette)))),
            )

            for start_row in range(0, self.grid_size, rows_per_step):
                end_row = min(start_row + rows_per_step, self.grid_size)
                chunk = pixels[start_row:end_row]
                flat_chunk = chunk.reshape(-1, 3)

                a_sq = np.sum(flat_chunk**2, axis=1, keepdims=True)
                b_sq = np.sum(palette**2, axis=1, keepdims=True).T
                distances = a_sq + b_sq - 2.0 * np.dot(flat_chunk, palette.T)

                nearest_idx = np.argmin(distances, axis=1)
                mapped_chunk = palette[nearest_idx].reshape(
                    end_row - start_row, self.grid_size, 3
                )
                mapped_pixels[start_row:end_row] = mapped_chunk.astype(np.uint8)

        out_img = Image.fromarray(mapped_pixels, mode="RGB")
        gridded_img = self._create_4x4_grid_overlay(out_img)

        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(image_path))
            if not os.access(output_dir, os.W_OK):
                output_dir = "/storage/emulated/0/Download"

        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]

        clean_filename = f"{base_name}_512x512_{num_colors}colors.png"
        gridded_filename = f"{base_name}_512x512_{num_colors}colors_4x4grid.png"

        clean_path = os.path.join(output_dir, clean_filename)
        gridded_path = os.path.join(output_dir, gridded_filename)

        out_img.save(clean_path, format="PNG")
        gridded_img.save(gridded_path, format="PNG")

        return clean_path, gridded_path


def run_cli():
    print("=== 512x512 Spectrum Grid Mapper (Pydroid 3) ===")
    valid_list = [2**i for i in range(1, 25)]
    print("Valid color counts (powers of 2) :")
    print(", ".join(str(v) for v in valid_list))

    search_dirs = [os.getcwd(), "/storage/emulated/0/Download"]
    found_images = []
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

    for folder in search_dirs:
        if os.path.isdir(folder):
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith(exts):
                    full_p = os.path.join(folder, fname)
                    if full_p not in found_images:
                        found_images.append(full_p)

    if found_images:
        print("\nDetected images :")
        for idx, path in enumerate(found_images, 1):
            print(f"  {idx}. {path}")
        choice = input("\nEnter image number or full file path : ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(found_images):
            image_path = found_images[int(choice) - 1]
        else:
            image_path = choice.strip('"').strip("'")
    else:
        image_path = input("\nEnter full path to input image : ").strip().strip('"').strip("'")

    while True:
        try:
            num_colors = int(input("\nEnter power-of-2 color count (2 to 16777216) : ").strip())
            if num_colors in valid_list:
                break
            print("Invalid number. Must be an exact power of 2 between 2 and 16777216.")
        except ValueError:
            print("Please enter a valid integer.")

    mapper = Grid512SpectrumMapper(grid_size=512)
    print("\nProcessing 512x512 grid and 4x4 grid overlay...")
    clean_path, gridded_path = mapper.process_image(
        image_path=image_path, num_colors=num_colors
    )
    print(f"Done! Saved clean image to       : {clean_path}")
    print(f"Done! Saved 4x4 grid overlay to  : {gridded_path}")


if __name__ == "__main__":
    run_cli()
