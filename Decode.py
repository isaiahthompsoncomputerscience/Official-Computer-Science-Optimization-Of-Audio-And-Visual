import os
import time
import sys
import textwrap
from PIL import Image, ImageDraw

sys.set_int_max_str_digits(0)

class Win11ExactScientificDecoder:
    def __init__(self):
        self.grid_size = 32
        self.total_pixels = self.grid_size * self.grid_size  # 1,024 pixels
        self.cell_size = 2                                   # 97x97 gridded image
        self.max_16color = (1 << 4096) - 1                   # ~1.044e+1233
        self.max_24bit = (1 << 24576) - 1                    # ~1.298e+7398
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

    def to_exact_scientific(self, num):
        s = str(num)
        if len(s) == 1:
            return f"{s}e+0"
        return f"{s[0]}.{s[1:]}e+{len(s) - 1}"

    def parse_exact_scientific(self, sci_str):
        """Exact string-based scientific parser: zero floating-point rounding."""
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
            full_int_str = digits + ("0" * shift)
        else:
            # Truncate fractional digits below 1 if shift is negative
            cut = len(digits) + shift
            full_int_str = digits[:cut] if cut > 0 else "0"

        return int(full_int_str)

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

    def decode_scientific(self, sci_str, output_dir=".", export_full_txt=False):
        try:
            target_int = self.parse_exact_scientific(sci_str)

            if target_int < 0 or target_int > self.max_24bit:
                print("Error: Scientific value exceeds 32x32 24-bit maximum (~1.298e+7398).")
                sys.exit(1)

            img = Image.new("RGB", (self.grid_size, self.grid_size))
            pixels = img.load()

            if target_int <= self.max_16color:
                temp_num = target_int
                for i in range(self.total_pixels - 1, -1, -1):
                    c_idx = temp_num & 0xF
                    temp_num >>= 4
                    pixels[i % self.grid_size, i // self.grid_size] = self.palette[c_idx]
                mode_label = "PureHue16"
            else:
                raw_bytes = target_int.to_bytes(self.total_pixels * 3, byteorder="big")
                img = Image.frombytes("RGB", (self.grid_size, self.grid_size), raw_bytes)
                mode_label = "TrueColor24Bit"

            ts = int(time.time())
            out_png = os.path.join(output_dir, f"Complete_{mode_label}_32x32_Raw_{ts}.png")
            out_gridded = os.path.join(output_dir, f"Complete_{mode_label}_32x32_Gridded_{ts}.png")

            img.save(out_png)
            self.create_32x32_gridded_image(img).save(out_gridded)

            print("\n" + "=" * 64)
            print(f"Detected Mode       : {mode_label}")
            print(f"Total Digits Parsed : {len(str(target_int))} digits")
            print(f"Saved Raw 32x32     : {out_png}")
            print(f"Saved 32x32 Gridded : {out_gridded}")

            if export_full_txt:
                full_sci = self.to_exact_scientific(target_int)
                wrapped_sci = textwrap.fill(full_sci, width=80)
                out_txt = os.path.join(output_dir, f"ExpandedFullSci_{mode_label}_{ts}.txt")
                with open(out_txt, "w", encoding="utf-8") as f:
                    f.write("Scientific Notation Expansion Report (Windows 11)\n")
                    f.write(f"Detected Space  : {mode_label}\n")
                    f.write("=" * 80 + "\n")
                    f.write(f"FULL_EXACT_SCIENTIFIC:\n{wrapped_sci}\n")
                print(f"Saved Full Sci Text : {out_txt}")

            print("=" * 64 + "\n")

        except Exception as e:
            print(f"Error: {e}")
            sys.exit(1)

def run_decoder():
    t_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

    print(f"Workspace Folder: {t_dir}\n")
    print("1. Enter scientific notation manually")
    print("2. Load full scientific notation from a generated .txt report")
    print("3. Enter scientific notation and export wrapped full notation to .txt")
    mode = input("\nSelect mode (1, 2, or 3): ").strip()

    decoder = Win11ExactScientificDecoder()

    if mode == "1":
        raw_input = input("Enter scientific notation: ").strip()
        decoder.decode_scientific(raw_input, t_dir, export_full_txt=False)

    elif mode == "2":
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

            if "AFTER_EXACT_SCIENTIFIC:" in content and "BEFORE_EXACT_SCIENTIFIC:" in content:
                print("\nWhich scientific value from the report?")
                print(" 1. AFTER_EXACT_SCIENTIFIC (16-Color Pure-Hue Image)")
                print(" 2. BEFORE_EXACT_SCIENTIFIC (Original 24-Bit 32x32 Image)")
                sub = input("Select 1 or 2: ").strip()
                if sub == "2":
                    between = content.split("BEFORE_EXACT_SCIENTIFIC:")[1].split("AFTER_EXACT_SCIENTIFIC:")[0]
                    decoder.decode_scientific(between, t_dir, export_full_txt=False)
                else:
                    _, _, after_block = content.partition("AFTER_EXACT_SCIENTIFIC:")
                    decoder.decode_scientific(after_block, t_dir, export_full_txt=False)
            elif "FULL_EXACT_SCIENTIFIC:" in content:
                _, _, full_block = content.partition("FULL_EXACT_SCIENTIFIC:")
                decoder.decode_scientific(full_block, t_dir, export_full_txt=False)
            else:
                decoder.decode_scientific(content, t_dir, export_full_txt=False)
        else:
            print("Invalid selection.")
            sys.exit(1)

    elif mode == "3":
        short_input = input("Enter scientific notation (e.g. 5.2e+1232 or 1.15e+7398): ").strip()
        decoder.decode_scientific(short_input, t_dir, export_full_txt=True)

    else:
        print("Invalid mode.")
        sys.exit(1)

if __name__ == "__main__":
    run_decoder()
