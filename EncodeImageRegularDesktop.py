import os
import time
import sys
import textwrap
from PIL import Image, ImageDraw

sys.set_int_max_str_digits(0)

class Win11ExactScientificEncoder:
    def __init__(self):
        self.grid_size = 32
        self.total_pixels = self.grid_size * self.grid_size  # 1,024 pixels
        self.cell_size = 2                                   # 97x97 gridded image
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
        return f"{s[0]}.{s[1:]}e+{len(s) - 1}"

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

            # Complete unrounded scientific notation BEFORE processing (e+7397 / e+7398)
            before_int = int.from_bytes(rgb_img.tobytes(), byteorder="big")
            before_exact_sci = self.to_exact_scientific(before_int)

            quantized_img = Image.new("RGB", (self.grid_size, self.grid_size))
            q_pixels = quantized_img.load()

            bitstream = 0
            for y in range(self.grid_size):
                for x in range(self.grid_size):
                    r, g, b = pixels[x, y]
                    color_idx = self.find_closest_color_idx(r, g, b)
                    q_pixels[x, y] = self.palette[color_idx]

                    bitstream = (bitstream << 4) | color_idx

            # Complete unrounded scientific notation AFTER processing (e+1232 / e+1233)
            after_exact_sci = self.to_exact_scientific(bitstream)

            # Wrap at 80 chars so Windows Notepad displays every single digit without clipping
            wrapped_before = textwrap.fill(before_exact_sci, width=80)
            wrapped_after = textwrap.fill(after_exact_sci, width=80)

            out_dir = os.path.dirname(os.path.abspath(image_path))
            raw_name, _ = os.path.splitext(os.path.basename(image_path))
            ts = int(time.time())

            out_png = os.path.join(out_dir, f"{raw_name}_32x32_Raw_{ts}.png")
            out_gridded = os.path.join(out_dir, f"{raw_name}_32x32_WithGridLines_{ts}.png")
            out_txt = os.path.join(out_dir, f"{raw_name}_32x32_ExactScientific_{ts}.txt")

            quantized_img.save(out_png)
            self.create_32x32_gridded_image(quantized_img).save(out_gridded)

            with open(out_txt, "w", encoding="utf-8") as f:
                f.write("32x32 16-Pure-Hue Full-Precision Scientific Notation Report (Windows 11)\n")
                f.write(f"Source Image : {os.path.basename(image_path)}\n")
                f.write("=" * 80 + "\n")
                f.write(f"BEFORE_EXACT_SCIENTIFIC:\n{wrapped_before}\n\n")
                f.write(f"AFTER_EXACT_SCIENTIFIC:\n{wrapped_after}\n")

            print("\n" + "=" * 64)
            print(f"Saved Raw 32x32     : {out_png}")
            print(f"Saved 32x32 Gridded : {out_gridded}")
            print(f"Saved Report File   : {out_txt}")
            print(f"Before Digits       : {len(str(before_int))} digits (e+{len(str(before_int)) - 1})")
            print(f"After Digits        : {len(str(bitstream))} digits (e+{len(str(bitstream)) - 1})")
            print("=" * 64 + "\n")

        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)

def run_encoder():
    t_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
    files = [f for f in os.listdir(t_dir) if f.lower().endswith(valid_ext)]

    if not files:
        print(f"No supported images found in: {t_dir}")
        sys.exit(1)

    print(f"Workspace Folder: {t_dir}\n")
    for idx, f in enumerate(files):
        print(f"[{idx}] {f}")

    choice = input("\nSelect image number: ").strip()
    if choice.isdigit() and 0 <= int(choice) < len(files):
        Win11ExactScientificEncoder().encode_image(os.path.join(t_dir, files[int(choice)]))
    else:
        print("Invalid selection.")

if __name__ == "__main__":
    run_encoder()
