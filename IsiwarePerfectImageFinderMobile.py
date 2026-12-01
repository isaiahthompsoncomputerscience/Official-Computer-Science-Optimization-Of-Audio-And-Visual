import os
import time
import sys
from decimal import Decimal, getcontext
from PIL import Image, ImageDraw

sys.set_int_max_str_digits(0)
getcontext().prec = 50

class ImageTo32x32PureHue16Encoder:
    def __init__(self):
        self.grid_size = 32
        self.total_pixels = self.grid_size * self.grid_size  # 1,024 pixels
        self.cell_size = 2                                   # 2x2 pixel block + 1px line = 97x97 compact grid
        self.alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+$"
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

    def create_32x32_gridded_image(self, base_img):
        step = self.cell_size + 1
        out_dim = self.grid_size * step + 1  # 97x97 with 1px thin lines around all 32x32 cells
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

            # Scientific notation BEFORE palette quantization (32x32 24-bit input)
            before_int = int.from_bytes(rgb_img.tobytes(), byteorder="big")
            before_sci = f"{Decimal(before_int):.15e}"

            quantized_img = Image.new("RGB", (self.grid_size, self.grid_size))
            q_pixels = quantized_img.load()

            bitstream = 0
            for y in range(self.grid_size):
                for x in range(self.grid_size):
                    r, g, b = pixels[x, y]
                    color_idx = self.find_closest_color_idx(r, g, b)
                    q_pixels[x, y] = self.palette[color_idx]

                    bitstream = (bitstream << 4) | color_idx

            # Scientific notation AFTER palette quantization (32x32 16-color output)
            after_sci = f"{Decimal(bitstream):.15e}"

            padded_stream = bitstream << 2
            chars = []
            for shift in range(4092, -1, -6):
                chunk_6bit = (padded_stream >> shift) & 0x3F
                chars.append(self.alphabet[chunk_6bit])

            code_str = "".join(chars)

            out_dir = os.path.dirname(image_path)
            raw_name, _ = os.path.splitext(os.path.basename(image_path))
            ts = int(time.time())

            out_png = os.path.join(out_dir, f"{raw_name}_32x32_Raw_{ts}.png")
            out_gridded = os.path.join(out_dir, f"{raw_name}_32x32_WithGridLines_{ts}.png")
            out_txt = os.path.join(out_dir, f"{raw_name}_32x32_PureHueReport_{ts}.txt")

            quantized_img.save(out_png)
            self.create_32x32_gridded_image(quantized_img).save(out_gridded)

            with open(out_txt, "w", encoding="utf-8") as f:
                f.write("32x32 16-Pure-Hue Permutation Report\n")
                f.write(f"Source Image : {os.path.basename(image_path)}\n")
                f.write("=" * 64 + "\n")
                f.write(f"BEFORE_PROCESSING_SCIENTIFIC:\n{before_sci}\n\n")
                f.write(f"AFTER_PROCESSING_SCIENTIFIC:\n{after_sci}\n\n")
                f.write(f"BASE64_CODE:\n{code_str}\n")

            print("\n" + "=" * 64)
            print(f"Saved Raw 32x32     : {out_png}")
            print(f"Saved 32x32 Gridded : {out_gridded}")
            print(f"Saved Report File   : {out_txt}")
            print(f"Before (Scientific) : {before_sci}")
            print(f"After  (Scientific) : {after_sci}")
            print(f"683-Char Code       :\n{code_str}")
            print("=" * 64 + "\n")

        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)

def run_encoder():
    p_path = "/storage/emulated/0/Documents/Pydroid3"
    t_dir = p_path if os.path.exists(p_path) else "."
    valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
    files = [f for f in os.listdir(t_dir) if f.lower().endswith(valid_ext)]

    if not files:
        print("No supported images found in workspace.")
        sys.exit(1)

    for idx, f in enumerate(files):
        print(f"[{idx}] {f}")

    choice = input("\nSelect image number: ").strip()
    if choice.isdigit() and 0 <= int(choice) < len(files):
        ImageTo32x32PureHue16Encoder().encode_image(os.path.join(t_dir, files[int(choice)]))
    else:
        print("Invalid selection.")

if __name__ == "__main__":
    run_encoder()
()
