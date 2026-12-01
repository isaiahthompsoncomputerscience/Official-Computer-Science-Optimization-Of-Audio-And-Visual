import os
import time
import sys
import math
import textwrap
from collections import deque
from PIL import Image, ImageDraw

sys.set_int_max_str_digits(0)

class CrossPlatform32x32PureHueEncoder:
    def __init__(self):
        self.grid_size = 32
        self.total_pixels = self.grid_size * self.grid_size  # 1,024 pixels
        self.cell_size = 2                                   # 97x97 gridded image
        self.alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+$"
        self.color_names = [
            "Pure Blue", "Cerulean Blue", "Sky Blue", "Aquamarine",
            "Mint Green", "Kelly Green", "Lime Green", "Chartreuse",
            "Pure Yellow", "Safety Orange", "Red-Orange", "Pure Red",
            "Fuchsia / Pink", "Magenta", "Deep Purple", "Indigo / Violet"
        ]
        self.palette = [
            (0, 0, 255),     # 0: Pure Blue (Start)
            (0, 95, 255),    # 1: Cerulean Blue
            (0, 191, 255),   # 2: Sky Blue
            (0, 255, 223),   # 3: Aquamarine / Cyan
            (0, 255, 127),   # 4: Mint Green
            (0, 255, 31),    # 5: Kelly Green
            (63, 255, 0),    # 6: Lime Green
            (159, 255, 0),   # 7: Chartreuse
            (255, 255, 0),   # 8: Pure Yellow
            (255, 159, 0),   # 9: Safety Orange
            (255, 63, 0),    # 10: Red-Orange
            (255, 0, 31),    # 11: Pure Red
            (255, 0, 127),   # 12: Fuchsia / Pink
            (255, 0, 223),   # 13: Magenta
            (191, 0, 255),   # 14: Deep Purple
            (95, 0, 255),    # 15: Indigo / Violet
        ]

    def find_closest_color_idx(self, r, g, b):
        best_idx = 0
        min_dist = float("inf")
        for idx, (pr, pg, pb) in enumerate(self.palette):
            dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            if dist < min_dist:
                min_dist = dist
                best_idx = idx
        return best_idx

    def to_exact_scientific(self, num):
        s = str(num)
        if len(s) == 1:
            return f"{s}e+0"
        return f"{s}.{s[1:]}e+{len(s) - 1}"

    def analyze_grid(self, index_grid):
        """Computes Color Frequency Histogram, Shannon Entropy, and Connected Components."""
        counts = [0 for _ in range(16)]
        for row in index_grid:
            for c_idx in row:
                counts[c_idx] += 1

        # Shannon Entropy (0.00 = single solid color, 4.00 = uniform random noise)
        entropy = 0.0
        for count in counts:
            if count > 0:
                p = count / self.total_pixels
                entropy -= p * math.log2(p)

        # 4-way Connected Components (Regions)
        visited = [[False for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        components = []

        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if not visited[y][x]:
                    target_color = index_grid[y][x]
                    queue = deque([(x, y)])
                    visited[y][x] = True

                    area = 0
                    min_x, max_x = x, x
                    min_y, max_y = y, y
                    sum_x, sum_y = 0, 0

                    while queue:
                        cx, cy = queue.popleft()
                        area += 1
                        sum_x += cx
                        sum_y += cy
                        if cx < min_x: min_x = cx
                        if cx > max_x: max_x = cx
                        if cy < min_y: min_y = cy
                        if cy > max_y: max_y = cy

                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nx, ny = cx + dx, cy + dy
                            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                                if not visited[ny][nx] and index_grid[ny][nx] == target_color:
                                    visited[ny][nx] = True
                                    queue.append((nx, ny))

                    components.append({
                        "color_idx": target_color,
                        "area": area,
                        "bbox": (min_x, min_y, max_x, max_y),
                        "centroid": (round(sum_x / area, 1), round(sum_y / area, 1))
                    })

        components.sort(key=lambda c: c["area"], reverse=True)
        return counts, entropy, components

    def create_32x32_gridded_image(self, base_img):
        step = self.cell_size + 1
        out_dim = self.grid_size * step + 1
        gridded = Image.new("RGB", (out_dim, out_dim), (25, 25, 25))
        draw = ImageDraw.Draw(gridded)
        src_pixels = base_img.load()

        for y in range(self.grid_size):
            for x in range(self.grid_size):
                x0 = x * step + 1
                y0 = y * step + 1
                draw.rectangle([x0, y0, x0 + self.cell_size - 1, y0 + self.cell_size - 1], fill=src_pixels[x, y])
        return gridded

    def encode_image(self, image_path):
        try:
            with Image.open(image_path) as img:
                rgb_img = img.convert("RGB").resize(
                    (self.grid_size, self.grid_size), Image.Resampling.LANCZOS
                )
                pixels = rgb_img.load()

            before_int = int.from_bytes(rgb_img.tobytes(), byteorder="big")
            before_exact_sci = self.to_exact_scientific(before_int)

            quantized_img = Image.new("RGB", (self.grid_size, self.grid_size))
            q_pixels = quantized_img.load()
            index_grid = [[0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]

            bitstream = 0
            for y in range(self.grid_size):
                for x in range(self.grid_size):
                    r, g, b = pixels[x, y]
                    color_idx = self.find_closest_color_idx(r, g, b)
                    index_grid[y][x] = color_idx
                    q_pixels[x, y] = self.palette[color_idx]
                    bitstream = (bitstream << 4) | color_idx

            after_exact_sci = self.to_exact_scientific(bitstream)

            # Base-64 683-character encoding
            padded_stream = bitstream << 2
            chars = [self.alphabet[(padded_stream >> shift) & 0x3F] for shift in range(4092, -1, -6)]
            code_str = "".join(chars)

            # Analyze Histogram & Connected Components
            counts, entropy, components = self.analyze_grid(index_grid)
            avg_region_size = self.total_pixels / len(components)

            out_dir = os.path.dirname(os.path.abspath(image_path))
            raw_name, _ = os.path.splitext(os.path.basename(image_path))
            ts = int(time.time())

            out_png = os.path.join(out_dir, f"{raw_name}_32x32_Raw_{ts}.png")
            out_gridded = os.path.join(out_dir, f"{raw_name}_32x32_WithGridLines_{ts}.png")
            out_txt = os.path.join(out_dir, f"{raw_name}_32x32_FullAnalysis_{ts}.txt")

            quantized_img.save(out_png)
            self.create_32x32_gridded_image(quantized_img).save(out_gridded)

            with open(out_txt, "w", encoding="utf-8") as f:
                f.write("32x32 16-Pure-Hue Full Analysis & Permutation Report\n")
                f.write(f"Source Image     : {os.path.basename(image_path)}\n")
                f.write(f"Shannon Entropy  : {entropy:.3f} / 4.000 bits/pixel\n")
                f.write(f"Total Regions    : {len(components)} connected components (avg {avg_region_size:.1f} px/region)\n")
                f.write("=" * 80 + "\n\n")

                f.write("COLOR FREQUENCY HISTOGRAM:\n")
                for idx in range(16):
                    pct = (counts[idx] / self.total_pixels) * 100
                    bar = "#" * int(round(pct / 2))
                    f.write(f"  [{idx:2d}] {self.color_names[idx]:<15} : {counts[idx]:4d} px ({pct:5.1f}%) | {bar}\n")

                f.write("\nTOP 10 LARGEST CONNECTED COMPONENTS (OBJECTS/REGIONS):\n")
                for rank, comp in enumerate(components[:10], 1):
                    c_name = self.color_names[comp["color_idx"]]
                    x1, y1, x2, y2 = comp["bbox"]
                    cx, cy = comp["centroid"]
                    f.write(f"  #{rank:2d} | {c_name:<15} | Size: {comp['area']:4d} px | Box: ({x1},{y1})->({x2},{y2}) | Center: ({cx},{cy})\n")

                f.write("\n" + "=" * 80 + "\n")
                f.write(f"BEFORE_EXACT_SCIENTIFIC:\n{textwrap.fill(before_exact_sci, width=80)}\n\n")
                f.write(f"AFTER_EXACT_SCIENTIFIC:\n{textwrap.fill(after_exact_sci, width=80)}\n\n")
                f.write(f"BASE64_CODE:\n{code_str}\n")

            print("\n" + "=" * 64)
            print(f"Saved Raw 32x32     : {out_png}")
            print(f"Saved 32x32 Gridded : {out_gridded}")
            print(f"Saved Report File   : {out_txt}")
            print(f"Shannon Entropy     : {entropy:.3f} / 4.000 bits/px")
            print(f"Connected Regions   : {len(components)} distinct blobs")
            print("=" * 64 + "\n")

        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)
def get_workspace_dir():
    android_path = "/storage/emulated/0/Documents/Pydroid3"
    if os.path.exists(android_path):
        return android_path
    return os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

def run_encoder():
    t_dir = get_workspace_dir()
    valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
    files = [f for f in os.listdir(t_dir) if f.lower().endswith(valid_ext)]

    if not files:
        print(f"No supported images found in: {t_dir}")
        sys.exit(1)

    print(f"Workspace: {t_dir}\n")
    for idx, f in enumerate(files):
        print(f"[{idx}] {f}")

    choice = input("\nSelect image number: ").strip()
    if choice.isdigit() and 0 <= int(choice) < len(files):
        CrossPlatform32x32PureHueEncoder().encode_image(os.path.join(t_dir, files[int(choice)]))
    else:
        print("Invalid selection.")

if __name__ == "__main__":
    run_encoder()

