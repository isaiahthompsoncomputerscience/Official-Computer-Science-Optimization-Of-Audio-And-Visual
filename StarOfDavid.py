import os
import numpy as np
from PIL import Image, ImageDraw

class SpectrumStarOfDavidGenerator:
    """Natively rasterizes a single Star of David and a 4x4 black-gridded version across all scales."""

    def __init__(self, output_dir: str = "spectrum_star_of_david_native"):
        self.output_dir = output_dir
        self.target_sizes = (32, 64, 128, 256, 512, 1024)
        self.grid_divisions = 4
        self.palette = np.array([
            (0, 0, 255),      # 0  : Pure Blue
            (0, 95, 255),     # 1  : Cerulean Blue
            (0, 191, 255),    # 2  : Sky Blue
            (0, 255, 223),    # 3  : Aquamarine / Cyan
            (0, 255, 127),    # 4  : Mint Green
            (0, 255, 31),     # 5  : Kelly Green
            (63, 255, 0),     # 6  : Lime Green
            (159, 255, 0),    # 7  : Chartreuse
            (255, 255, 0),    # 8  : Pure Yellow
            (255, 159, 0),    # 9  : Safety Orange
            (255, 63, 0),     # 10 : Red-Orange
            (255, 0, 31),     # 11 : Pure Red
            (255, 0, 127),    # 12 : Fuchsia / Pink
            (255, 0, 223),    # 13 : Magenta
            (191, 0, 255),    # 14 : Deep Purple
            (95, 0, 255),     # 15 : Indigo / Violet
        ], dtype=np.uint8)
        os.makedirs(self.output_dir, exist_ok=True)

    def _draw_native_triangle_outline(
        self,
        grid: np.ndarray,
        y_apex: int,
        y_base: int,
        max_half_width: float,
        stroke: int,
        color_idx: int,
    ):
        """Rasterizes a symmetrical outlined triangle directly onto an N x N pixel grid."""
        size = grid.shape[0]
        center_x = size // 2
        step_dir = 1 if y_base >= y_apex else -1
        height = abs(y_base - y_apex)

        if height == 0:
            return

        for i in range(height + 1):
            y = y_apex + i * step_dir
            hw = max(1, int(round(1 + (max_half_width - 1) * (i / height))))
            x0 = max(0, center_x - hw)
            x1 = min(size, center_x + hw)

            if i < stroke or i > height - stroke:
                grid[y, x0:x1] = color_idx
            else:
                grid[y, x0:min(center_x, x0 + stroke)] = color_idx
                grid[y, max(center_x, x1 - stroke):x1] = color_idx
    def build_native_star_of_david(
        self,
        grid_size: int,
        stroke: int = None,
        star_idx: int = 8,
        bg_idx: int = 0,
    ) -> np.ndarray:
        """Builds a single centered Pure Yellow outlined Star of David natively at grid_size x grid_size."""
        g = np.full((grid_size, grid_size), bg_idx, dtype=np.int32)
        scale = grid_size / 32.0

        active_stroke = stroke if stroke is not None else max(1, int(round(2 * scale)))

        margin_top = max(1, int(round(4 * scale)))
        margin_bot = grid_size - 1 - margin_top
        base_lower = max(margin_top + 2, int(round(22 * scale)) - 1)
        base_upper = grid_size - 1 - base_lower
        max_hw = max(2.0, 11.0 * scale)

        self._draw_native_triangle_outline(
            grid=g,
            y_apex=margin_top,
            y_base=base_lower,
            max_half_width=max_hw,
            stroke=active_stroke,
            color_idx=star_idx,
        )

        self._draw_native_triangle_outline(
            grid=g,
            y_apex=margin_bot,
            y_base=base_upper,
            max_half_width=max_hw,
            stroke=active_stroke,
            color_idx=star_idx,
        )
        return g

    def apply_black_4x4_grid(self, rgb_array: np.ndarray, line_width: int = 1) -> Image.Image:
        """Overlays a 4x4 grid of black lines (4 squares across, 4 squares down) over the image."""
        img = Image.fromarray(rgb_array, mode="RGB")
        draw = ImageDraw.Draw(img)
        size = img.width
        step = size // self.grid_divisions

        # Draw outer border and 3 internal vertical/horizontal lines (creating 4x4 squares)
        for k in range(self.grid_divisions + 1):
            pos = min(size - 1, k * step)
            draw.line([(pos, 0), (pos, size - 1)], fill=(0, 0, 0), width=line_width)
            draw.line([(0, pos), (size - 1, pos)], fill=(0, 0, 0), width=line_width)

        return img

    def generate_all_native_scales(self, fixed_stroke: int = None):
        """Generates 6 clean Star of David PNGs and 6 versions overlaid with 4x4 black grid lines."""
        for size in self.target_sizes:
            matrix = self.build_native_star_of_david(
                grid_size=size,
                stroke=fixed_stroke,
                star_idx=8,
                bg_idx=0,
            )
            rgb = self.palette[matrix]

            # 1. Clean single Star of David
            clean_path = os.path.join(self.output_dir, f"star_of_david_native_{size}x{size}.png")
            Image.fromarray(rgb, mode="RGB").save(clean_path, format="PNG")

            # 2. Single Star of David with 4x4 black grid lines overlaid
            gridded_img = self.apply_black_4x4_grid(rgb, line_width=1)
            grid_path = os.path.join(self.output_dir, f"star_of_david_4x4_black_grid_{size}x{size}.png")
            gridded_img.save(grid_path, format="PNG")

            print(f"Generated : {clean_path}")
            print(f"Generated : {grid_path}")

        print(f"\nAll 12 native PNGs saved to : {os.path.abspath(self.output_dir)}")

if __name__ == "__main__":
    SpectrumStarOfDavidGenerator().generate_all_native_scales()
