import os
import sys
import colorsys
from PIL import Image, ImageDraw


class PureHue8x8GridMapper:
    """
    Maps any input image to an 8x8 grid using block-averaged RGB values
    converted to HSV hue angles across the 16 pure-hue spectrum colors.
    Compatible with Pydroid 3 (Android) and Windows 11.
    """

    # 16 Pure-Hue Anchor Colors (22.5-degree steps around the 360-degree wheel)
    PURE_HUE_16_PALETTE = [
        ("Pure Red",          0.0,   (255,   0,   0)),
        ("Red-Orange",       22.5,   (255,  95,   0)),
        ("Safety Orange",    45.0,   (255, 191,   0)),
        ("Yellow-Chartreuse",67.5,   (223, 255,   0)),
        ("Chartreuse",       90.0,   (127, 255,   0)),
        ("Kelly Green",     112.5,   ( 31, 255,   0)),
        ("Pure Green",      135.0,   (  0, 255,  63)),
        ("Spring Green",    157.5,   (  0, 255, 159)),
        ("Pure Cyan",       180.0,   (  0, 255, 255)),
        ("Azure Blue",      202.5,   (  0, 159, 255)),
        ("Cobalt Blue",     225.0,   (  0,  63, 255)),
        ("Pure Blue",       247.5,   ( 31,   0, 255)),
        ("Indigo / Violet", 270.0,   (127,   0, 255)),
        ("Electric Purple", 292.5,   (223,   0, 255)),
        ("Pure Magenta",    315.0,   (255,   0, 191)),
        ("Fuchsia / Rose",  337.5,   (255,   0,  95)),
    ]

    def __init__(self, grid_size=8, preview_size=512, line_color=(20, 20, 20)):
        self.grid_size = grid_size
        self.preview_size = preview_size
        self.line_color = line_color

    @staticmethod
    def rgb_to_hue_degrees(r, g, b):
        """Converts an 8-bit RGB triple to an HSV hue angle in [0, 360)."""
        h, _, _ = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        return (h * 360.0) % 360.0

    def map_hue_to_16_palette(self, hue_deg):
        """Snaps a 0-360 hue angle to the nearest 22.5-degree pure-hue entry."""
        bin_index = int((hue_deg + 11.25) // 22.5) % 16
        return bin_index, self.PURE_HUE_16_PALETTE[bin_index]

    def _draw_grid_overlay(self, preview_img):
        """Draws 1-pixel grid lines separating the 8x8 squares."""
        draw = ImageDraw.Draw(preview_img)
        cell_px = self.preview_size // self.grid_size
        for i in range(1, self.grid_size):
            pos = i * cell_px
            draw.line([(pos, 0), (pos, self.preview_size)], fill=self.line_color, width=1)
            draw.line([(0, pos), (self.preview_size, pos)], fill=self.line_color, width=1)
        draw.rectangle(
            [(0, 0), (self.preview_size - 1, self.preview_size - 1)],
            outline=self.line_color,
            width=1,
        )
        return preview_img

    def process_image(self, image_path, output_dir=None):
        """Averages each block of the 8x8 grid and maps to the 16 pure hues."""
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(image_path))

        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size

            raw_grid = Image.new("RGB", (self.grid_size, self.grid_size))
            raw_pixels = raw_grid.load()

            hex_matrix = []
            index_matrix = []

            for row in range(self.grid_size):
                y0 = int(row * height / self.grid_size)
                y1 = int((row + 1) * height / self.grid_size)
                y1 = max(y1, y0 + 1)

                row_indices = []
                row_hex = []

                for col in range(self.grid_size):
                    x0 = int(col * width / self.grid_size)
                    x1 = int((col + 1) * width / self.grid_size)
                    x1 = max(x1, x0 + 1)

                    block = rgb_img.crop((x0, y0, x1, y1))
                    block_data = list(block.getdata())
                    count = len(block_data)

                    avg_r = sum(p[0] for p in block_data) / count
                    avg_g = sum(p[1] for p in block_data) / count
                    avg_b = sum(p[2] for p in block_data) / count

                    hue_deg = self.rgb_to_hue_degrees(avg_r, avg_g, avg_b)
                    idx, (name, anchor_deg, pure_rgb) = self.map_hue_to_16_palette(hue_deg)

                    raw_pixels[col, row] = pure_rgb
                    row_indices.append(idx)
                    row_hex.append(f"{idx:X}")

                index_matrix.append(row_indices)
                hex_matrix.append("".join(row_hex))

            preview_img = raw_grid.resize(
                (self.preview_size, self.preview_size),
                resample=Image.Resampling.NEAREST,
            )
            preview_img = self._draw_grid_overlay(preview_img)

            base_name = os.path.splitext(os.path.basename(image_path))[0]
            raw_out = os.path.join(output_dir, f"{base_name}_8x8_raw.png")
            preview_out = os.path.join(output_dir, f"{base_name}_8x8_preview.png")

            raw_grid.save(raw_out)
            preview_img.save(preview_out)

            signature_64_hex = "".join(hex_matrix)

            return {
                "raw_path": raw_out,
                "preview_path": preview_out,
                "index_matrix": index_matrix,
                "signature_64_hex": signature_64_hex,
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
    mapper = PureHue8x8GridMapper(grid_size=8, preview_size=512)
    result = mapper.process_image(selected_path)

    print("\n8x8 Hex Signature (256-bit / 64 hex chars) :")
    print(f"  {result['signature_64_hex']}")
    print(f"\nSaved raw 8x8 grid      : {result['raw_path']}")
    print(f"Saved 512x512 preview   : {result['preview_path']}")


if __name__ == "__main__":
    run_cli()
