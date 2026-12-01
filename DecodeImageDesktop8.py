import os
import time
import sys
import math
import textwrap
from collections import deque
from PIL import Image, ImageDraw

sys.set_int_max_str_digits(0)

class CrossPlatform32x32PureHueDecoder:
    def __init__(self):
        self.grid_size = 32
        self.total_pixels = self.grid_size * self.grid_size  # 1,024 pixels
        self.cell_size = 2                                   # 97x97 gridded image
        self.expected_chars = 683
        self.max_16color = (1 << 4096) - 1
        self.max_24bit = (1 << 24576) - 1
        self.alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+$"
        self.char_map = {ch: idx for idx, ch in enumerate(self.alphabet)}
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

    def parse_exact_scientific(self, sci_str):
        cleaned = "".join(sci_str.split()).lower()
        if "e" not in cleaned:
            return int(cleaned)
        mantissa, exp_part = cleaned.split("e", 1)
        exponent = int(exp_part)
        if "." in mantissa:
            int_part, frac_part = mantissa.split(".", 1)
        else:
            int_part, frac_part = mantissa, ""
        digits = int_part + frac_part
        shift = exponent - len(frac_part)
        if shift >= 0:
            return int(digits + ("0" * shift))
        cut = len(digits) + shift
        return int(digits[:cut]) if cut > 0 else 0

    def parse_base64_to_int(self, b64_str, show_preview=False):
        cleaned = "".join(b64_str.split())
        if len(cleaned) == 0:
            raise ValueError("Input Base-64 string cannot be empty.")
        if len(cleaned) > self.expected_chars:
            raise ValueError(f"Maximum {self.expected_chars} Base-64 chars allowed, got {len(cleaned)}.")
        for ch in cleaned:
            if ch not in self.char_map:
                raise ValueError(f"Invalid character '{ch}'.")

        # Right-pad shorter strings with 'A' (index 0) up to 683 characters
        padded_str = cleaned.ljust(self.expected_chars, self.alphabet[0])
        padded_stream = 0
        for ch in padded_str:
            padded_stream = (padded_stream << 6) | self.char_map[ch]
        result_int = padded_stream >> 2

        if show_preview:
            total_bits_entered = len(cleaned) * 6
            affected_pixels = min(self.total_pixels, math.ceil(total_bits_entered / 4))
            print("\n" + "-" * 64)
            print(f"LIVE BIT & PIXEL PREVIEW ({len(cleaned)} chars = {total_bits_entered} bits -> {affected_pixels} pixels set)")
            for idx, ch in enumerate(cleaned[:12]):
                val = self.char_map[ch]
                print(f"  Char [{idx}] '{ch}' -> {val:2d} (binary: {val:06b})")
            if len(cleaned) > 12:
                print(f"  ... ({len(cleaned) - 12} more characters)")

            print("\n  Resulting Leading Pixels:")
            preview_limit = min(affected_pixels, 18)
            for p_idx in range(preview_limit):
                shift = (self.total_pixels - 1 - p_idx) * 4
                c_idx = (result_int >> shift) & 0xF
                px, py = p_idx % self.grid_size, p_idx // self.grid_size
                print(f"    Pixel ({px:2d}, {py:2d}) -> [{c_idx:2d}] {self.color_names[c_idx]} {self.palette[c_idx]}")
            if affected_pixels > preview_limit:
                print(f"    ... ({affected_pixels - preview_limit} more non-padded pixels)")
            print("-" * 64)

        return result_int

    def analyze_grid(self, index_grid):
        counts = [0 for _ in range(16)]
        for row in index_grid:
            for c_idx in row:
                counts[c_idx] += 1

        entropy = 0.0
        for count in counts:
            if count > 0:
                p = count / self.total_pixels
                entropy -= p * math.log2(p)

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
    def decode_to_image(self, target_int, output_dir="."):
        try:
            if target_int < 0 or target_int > self.max_24bit:
                print("Error: Value exceeds valid 32x32 24-bit bounds.")
                sys.exit(1)

            ts = int(time.time())
            img = Image.new("RGB", (self.grid_size, self.grid_size))
            pixels = img.load()

            if target_int <= self.max_16color:
                index_grid = [[0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
                temp_num = target_int
                for i in range(self.total_pixels - 1, -1, -1):
                    c_idx = temp_num & 0xF
                    temp_num >>= 4
                    y = i // self.grid_size
                    x = i % self.grid_size
                    index_grid[y][x] = c_idx
                    pixels[x, y] = self.palette[c_idx]

                counts, entropy, components = self.analyze_grid(index_grid)
                mode_label = "PureHue16"

                out_txt = os.path.join(output_dir, f"Decoded_{mode_label}_Analysis_{ts}.txt")
                with open(out_txt, "w", encoding="utf-8") as f:
                    f.write("Decoded 32x32 16-Pure-Hue Analysis Report\n")
                    f.write(f"Shannon Entropy  : {entropy:.3f} / 4.000 bits/pixel\n")
                    f.write(f"Total Regions    : {len(components)} connected components\n")
                    f.write("=" * 80 + "\n\n")
                    f.write("COLOR FREQUENCY HISTOGRAM:\n")
                    for idx in range(16):
                        pct = (counts[idx] / self.total_pixels) * 100
                        f.write(f"  [{idx:2d}] {self.color_names[idx]:<15} : {counts[idx]:4d} px ({pct:5.1f}%)\n")
                    f.write("\nTOP 10 LARGEST CONNECTED COMPONENTS:\n")
                    for rank, comp in enumerate(components[:10], 1):
                        c_name = self.color_names[comp["color_idx"]]
                        x1, y1, x2, y2 = comp["bbox"]
                        cx, cy = comp["centroid"]
                        f.write(f"  #{rank:2d} | {c_name:<15} | Size: {comp['area']:4d} px | Box: ({x1},{y1})->({x2},{y2}) | Center: ({cx},{cy})\n")
            else:
                raw_bytes = target_int.to_bytes(self.total_pixels * 3, byteorder="big")
                img = Image.frombytes("RGB", (self.grid_size, self.grid_size), raw_bytes)
                mode_label = "TrueColor24Bit"
                out_txt = None

            out_png = os.path.join(output_dir, f"Decoded_{mode_label}_32x32_Raw_{ts}.png")
            out_gridded = os.path.join(output_dir, f"Decoded_{mode_label}_32x32_Gridded_{ts}.png")

            img.save(out_png)
            self.create_32x32_gridded_image(img).save(out_gridded)

            print("\n" + "=" * 64)
            print(f"Reconstructed Mode  : {mode_label}")
            print(f"Saved Raw 32x32     : {out_png}")
            print(f"Saved 32x32 Gridded : {out_gridded}")
            if out_txt:
                print(f"Saved Analysis File : {out_txt}")
                print(f"Shannon Entropy     : {entropy:.3f} / 4.000 bits/px | Regions: {len(components)}")
            print("=" * 64 + "\n")

        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)

def get_workspace_dir():
    android_path = "/storage/emulated/0/Documents/Pydroid3"
    if os.path.exists(android_path):
        return android_path
    return os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

def run_decoder():
    t_dir = get_workspace_dir()
    print(f"Workspace: {t_dir}\n")
    print("1. Enter scientific notation manually (full or shortened)")
    print("2. Enter Base-64 code manually (1 up to 683 characters + live bit preview)")
    print("3. Load from a generated .txt analysis report")
    mode = input("\nSelect mode (1, 2, or 3): ").strip()

    decoder = CrossPlatform32x32PureHueDecoder()

    if mode == "1":
        raw_sci = input("Enter scientific notation: ").strip()
        decoder.decode_to_image(decoder.parse_exact_scientific(raw_sci), t_dir)

    elif mode == "2":
        raw_b64 = input("Enter Base-64 code (up to 683 chars): ").strip()
        decoder.decode_to_image(decoder.parse_base64_to_int(raw_b64, show_preview=True), t_dir)

    elif mode == "3":
        txt_files = [f for f in os.listdir(t_dir) if f.lower().endswith('.txt')]
        if not txt_files:
            print("No .txt files found in workspace.")
            sys.exit(1)
        for idx, f in enumerate(txt_files):
            print(f"[{idx}] {f}")
        choice = input("\nSelect .txt file number: ").strip()
        if choice.isdigit() and 0 <= int(choice) < len(txt_files):
            file_path = os.path.join(t_dir, txt_files[int(choice)])
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            if "AFTER_EXACT_SCIENTIFIC:" in content:
                print("\nWhich value from the report?")
                print(" 1. AFTER_EXACT_SCIENTIFIC (16-Color Pure-Hue Image)")
                print(" 2. BEFORE_EXACT_SCIENTIFIC (Original 24-Bit 32x32 Image)")
                sub = input("Select 1 or 2: ").strip()
                if sub == "2":
                    sci_block = content.split("BEFORE_EXACT_SCIENTIFIC:")[1].split("AFTER_EXACT_SCIENTIFIC:")[0]
                else:
                    sci_block = content.split("AFTER_EXACT_SCIENTIFIC:")[1].split("BASE64_CODE:")[0]
                decoder.decode_to_image(decoder.parse_exact_scientific(sci_block), t_dir)
            elif "BASE64_CODE:" in content:
                b64_block = content.partition("BASE64_CODE:")[2]
                decoder.decode_to_image(decoder.parse_base64_to_int(b64_block, show_preview=False), t_dir)
            else:
                decoder.decode_to_image(decoder.parse_exact_scientific(content), t_dir)
        else:
            print("Invalid selection.")
            sys.exit(1)
    else:
        print("Invalid mode.")
        sys.exit(1)

if __name__ == "__main__":
    run_decoder()
