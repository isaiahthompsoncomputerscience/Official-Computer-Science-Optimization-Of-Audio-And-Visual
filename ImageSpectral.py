import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class ImageColorAnalyzerHUD:
    """
    Analyzes an image's color distribution, maps pixels to a custom 16-color
    anchor scale, and renders both histograms and color metrics directly onto
    a copy of the image. Optimized for Pydroid 3 on Android.
    """

    PALETTE_16 = [
        ("Pure Blue", (0, 0, 255)),
        ("Cerulean Blue", (0, 95, 255)),
        ("Sky Blue", (0, 191, 255)),
        ("Aquamarine", (0, 255, 223)),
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

    def __init__(self, top_n_colors: int = 5):
        self.top_n_colors = top_n_colors
        self.palette_names = [item[0] for item in self.PALETTE_16]
        self.palette_rgb = np.array([item[1] for item in self.PALETTE_16], dtype=np.float32)

    @staticmethod
    def rgb_to_hex(rgb: tuple) -> str:
        return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))

    def _get_font(self, size: int):
        """Loads a scalable TrueType font on Android/Linux or falls back cleanly."""
        font_paths = [
            "/system/fonts/Roboto-Regular.ttf",
            "/system/fonts/DroidSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for path in font_paths:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    def analyze(self, img: Image.Image) -> dict:
        """Computes pixel statistics, top colors, RGB histograms, and 16-color mapping."""
        rgb_img = img.convert("RGB")
        width, height = rgb_img.size
        total_pixels = width * height

        arr = np.asarray(rgb_img, dtype=np.uint8)
        flat_pixels = arr.reshape(-1, 3)

        # 1. Average Color
        avg_rgb_float = flat_pixels.mean(axis=0)
        avg_rgb = tuple(int(round(c)) for c in avg_rgb_float)
        avg_hex = self.rgb_to_hex(avg_rgb)

        # 2. Exact Top Colors & Most Dominant Color
        unique_colors, counts = np.unique(flat_pixels, axis=0, return_counts=True)
        sorted_indices = np.argsort(-counts)
        top_indices = sorted_indices[: self.top_n_colors]

        top_colors = []
        for idx in top_indices:
            c_tuple = tuple(int(v) for v in unique_colors[idx])
            c_count = int(counts[idx])
            top_colors.append({
                "rgb": c_tuple,
                "hex": self.rgb_to_hex(c_tuple),
                "count": c_count,
                "pct": (c_count / total_pixels) * 100.0,
            })

        dominant_color = top_colors[0] if top_colors else {
            "rgb": avg_rgb,
            "hex": avg_hex,
            "count": 0,
            "pct": 0.0,
        }

        # 3. Standard RGB Channel Histograms (256 bins each)
        r_hist, _ = np.histogram(flat_pixels[:, 0], bins=256, range=(0, 256))
        g_hist, _ = np.histogram(flat_pixels[:, 1], bins=256, range=(0, 256))
        b_hist, _ = np.histogram(flat_pixels[:, 2], bins=256, range=(0, 256))

        # 4. Map Pixels to the 16 Anchor Colors (Chunked to keep RAM low on mobile)
        mapped_counts = np.zeros(len(self.PALETTE_16), dtype=np.int64)
        chunk_size = 250_000
        for start in range(0, total_pixels, chunk_size):
            chunk = flat_pixels[start : start + chunk_size].astype(np.float32)
            # Squared Euclidean distance to each of the 16 anchor colors
            diff = chunk[:, None, :] - self.palette_rgb[None, :, :]
            dist_sq = np.sum(diff * diff, axis=2)
            nearest_idx = np.argmin(dist_sq, axis=1)
            mapped_counts += np.bincount(nearest_idx, minlength=len(self.PALETTE_16))

        palette_stats = []
        for i, (name, rgb) in enumerate(self.PALETTE_16):
            cnt = int(mapped_counts[i])
            palette_stats.append({
                "index": i + 1,
                "name": name,
                "rgb": rgb,
                "hex": self.rgb_to_hex(rgb),
                "count": cnt,
                "pct": (cnt / total_pixels) * 100.0,
            })

        # Additional useful metrics: Brightness (Rec. 709) and Unique Color Count
        luminance = (
            0.2126 * flat_pixels[:, 0]
            + 0.7152 * flat_pixels[:, 1]
            + 0.0722 * flat_pixels[:, 2]
        )
        avg_brightness = float(np.mean(luminance))
        unique_count = len(unique_colors)

        return {
            "width": width,
            "height": height,
            "total_pixels": total_pixels,
            "unique_colors": unique_count,
            "avg_brightness": avg_brightness,
            "avg_rgb": avg_rgb,
            "avg_hex": avg_hex,
            "dominant": dominant_color,
            "top_colors": top_colors,
            "rgb_hist": (r_hist, g_hist, b_hist),
            "palette_stats": palette_stats,
        }

    def render_on_image(self, img: Image.Image) -> Image.Image:
        """Draws the HUD overlay with histograms and metrics directly onto a copy of the image."""
        stats = self.analyze(img)

        # Ensure canvas is large enough so small images still have crisp, readable text
        base = img.convert("RGBA")
        min_canvas_w = 1000
        if base.width < min_canvas_w:
            scale = min_canvas_w / base.width
            new_size = (min_canvas_w, int(round(base.height * scale)))
            base = base.resize(new_size, Image.Resampling.NEAREST)

        W, H = base.size

        # Scale typography and layout proportionally to image width
        pad = max(16, int(W * 0.018))
        font_title = self._get_font(max(18, int(W * 0.020)))
        font_body = self._get_font(max(14, int(W * 0.014)))
        font_small = self._get_font(max(11, int(W * 0.011)))

        line_h = int(font_body.size * 1.45)
        title_h = int(font_title.size * 1.55)

        # Calculate HUD panel height dynamically
        top_section_h = title_h + (line_h * (4 + len(stats["top_colors"]))) + pad
        rgb_hist_h = max(120, int(W * 0.13))
        pal_hist_h = max(160, int(W * 0.17))
        panel_h = top_section_h + rgb_hist_h + pal_hist_h + (pad * 4)

        # If HUD is taller than the image, expand canvas vertically so nothing clips
        if panel_h + (pad * 2) > H:
            new_H = panel_h + (pad * 2)
            expanded = Image.new("RGBA", (W, new_H), (15, 15, 20, 255))
            expanded.paste(base, (0, (new_H - H) // 2))
            base = expanded
            W, H = base.size

        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Semi-transparent dark HUD card anchored at bottom-left
        card_x1 = pad
        card_y2 = H - pad
        card_y1 = card_y2 - panel_h
        card_x2 = W - pad

        draw.rounded_rectangle(
            [card_x1, card_y1, card_x2, card_y2],
            radius=max(10, int(W * 0.012)),
            fill=(12, 14, 20, 210),
            outline=(90, 100, 120, 230),
            width=2,
        )

        # Split upper area into Left Column (Stats & Swatches) and Right Column (RGB Histogram)
        inner_x1 = card_x1 + pad
        inner_x2 = card_x2 - pad
        inner_w = inner_x2 - inner_x1
        col_split = inner_x1 + int(inner_w * 0.48)

        # --- LEFT COLUMN: SUMMARY, AVERAGE COLOR, DOMINANT & TOP COLORS ---
        cur_y = card_y1 + pad
        draw.text((inner_x1, cur_y), "IMAGE COLOR & PIXEL ANALYSIS", fill=(255, 255, 255, 255), font=font_title)
        cur_y += title_h

        # Total Pixels & Dimensions
        dim_text = (
            f"Total Pixels : {stats['total_pixels']:,}  ({stats['width']}x{stats['height']})  |  "
            f"Unique : {stats['unique_colors']:,}  |  Luma : {stats['avg_brightness']:.1f}"
        )
        draw.text((inner_x1, cur_y), dim_text, fill=(210, 220, 235, 255), font=font_body)
        cur_y += line_h

        # Average Color Swatch + Hex + RGB
        swatch_size = int(line_h * 0.85)
        avg_rgb = stats["avg_rgb"]
        draw.rectangle(
            [inner_x1, cur_y + 2, inner_x1 + swatch_size, cur_y + 2 + swatch_size],
            fill=(*avg_rgb, 255),
            outline=(255, 255, 255, 255),
            width=2,
        )
        avg_label = f"Average Color : {stats['avg_hex']}  RGB{avg_rgb}"
        draw.text((inner_x1 + swatch_size + 10, cur_y), avg_label, fill=(255, 255, 255, 255), font=font_body)
        cur_y += line_h

        # Most Dominant Exact Color Swatch
        dom = stats["dominant"]
        draw.rectangle(
            [inner_x1, cur_y + 2, inner_x1 + swatch_size, cur_y + 2 + swatch_size],
            fill=(*dom["rgb"], 255),
            outline=(255, 255, 255, 255),
            width=2,
        )
        dom_label = f"Most Dominant : {dom['hex']}  RGB{dom['rgb']}  ({dom['count']:,} px | {dom['pct']:.2f}%)"
        draw.text((inner_x1 + swatch_size + 10, cur_y), dom_label, fill=(255, 235, 160, 255), font=font_body)
        cur_y += int(line_h * 1.15)

        # Top N Exact Colors List
        draw.text((inner_x1, cur_y), f"Top {len(stats['top_colors'])} Exact Pixel Colors :", fill=(170, 190, 215, 255), font=font_body)
        cur_y += line_h

        for rank, item in enumerate(stats["top_colors"], start=1):
            draw.rectangle(
                [inner_x1 + 8, cur_y + 2, inner_x1 + 8 + swatch_size, cur_y + 2 + swatch_size],
                fill=(*item["rgb"], 255),
                outline=(220, 220, 220, 255),
                width=1,
            )
            t_str = f"#{rank}  {item['hex']}  RGB{item['rgb']} — {item['count']:,} px ({item['pct']:.2f}%)"
            draw.text((inner_x1 + swatch_size + 18, cur_y), t_str, fill=(235, 240, 245, 255), font=font_body)
            cur_y += line_h

        # --- RIGHT COLUMN: STANDARD 256-BIN RGB HISTOGRAM ---
        rgb_box_x1 = col_split + pad
        rgb_box_x2 = inner_x2
        rgb_box_y1 = card_y1 + pad + title_h
        rgb_box_y2 = cur_y - int(line_h * 0.2)

        draw.text(
            (rgb_box_x1, card_y1 + pad),
            "RGB CHANNEL HISTOGRAM (0–255)",
            fill=(255, 255, 255, 255),
            font=font_title,
        )
        draw.rectangle(
            [rgb_box_x1, rgb_box_y1, rgb_box_x2, rgb_box_y2],
            fill=(22, 26, 36, 220),
            outline=(80, 90, 110, 220),
            width=1,
        )

        r_hist, g_hist, b_hist = stats["rgb_hist"]
        max_bin = max(int(r_hist.max()), int(g_hist.max()), int(b_hist.max()), 1)
        plot_w = rgb_box_x2 - rgb_box_x1 - 8
        plot_h = rgb_box_y2 - rgb_box_y1 - 8

        channels = [
            (r_hist, (255, 70, 70, 230), (255, 50, 50, 55)),
            (g_hist, (70, 255, 100, 230), (50, 255, 80, 55)),
            (b_hist, (70, 160, 255, 230), (50, 140, 255, 55)),
        ]

        for hist_data, line_col, fill_col in channels:
            pts = []
            for b_idx in range(256):
                px = rgb_box_x1 + 4 + (b_idx / 255.0) * plot_w
                norm_val = hist_data[b_idx] / max_bin
                py = rgb_box_y2 - 4 - (norm_val * plot_h)
                pts.append((px, py))

            poly_pts = [(rgb_box_x1 + 4, rgb_box_y2 - 4)] + pts + [(rgb_box_x2 - 4, rgb_box_y2 - 4)]
            draw.polygon(poly_pts, fill=fill_col)
            draw.line(pts, fill=line_col, width=2)

        # --- BOTTOM SECTION: 16-COLOR ANCHOR SCALE HISTOGRAM ---
        pal_section_y1 = max(cur_y, rgb_box_y2) + pad
        draw.text(
            (inner_x1, pal_section_y1),
            "16-COLOR SPECTRUM SCALE MAPPING (EUCLIDEAN NEAREST PIXELS)",
            fill=(255, 255, 255, 255),
            font=font_title,
        )

        chart_x1 = inner_x1
        chart_x2 = inner_x2
        chart_y1 = pal_section_y1 + title_h
        chart_y2 = card_y2 - pad - int(font_small.size * 2.8)

        draw.rectangle(
            [chart_x1, chart_y1, chart_x2, chart_y2],
            fill=(22, 26, 36, 220),
            outline=(80, 90, 110, 220),
            width=1,
        )

        palette_stats = stats["palette_stats"]
        max_pal_count = max((p["count"] for p in palette_stats), default=1)
        max_pal_count = max(max_pal_count, 1)

        num_bars = len(palette_stats)
        slot_w = (chart_x2 - chart_x1 - 16) / num_bars
        bar_w = max(8, slot_w * 0.72)
        bar_area_h = chart_y2 - chart_y1 - int(font_small.size * 1.8)

        for i, p_item in enumerate(palette_stats):
            cx = chart_x1 + 8 + (i + 0.5) * slot_w
            bx1 = cx - (bar_w / 2)
            bx2 = cx + (bar_w / 2)

            ratio = p_item["count"] / max_pal_count
            bh = ratio * bar_area_h
            by1 = chart_y2 - 4 - bh
            by2 = chart_y2 - 4

            # Draw Bar
            draw.rectangle(
                [bx1, by1, bx2, by2],
                fill=(*p_item["rgb"], 245),
                outline=(255, 255, 255, 180),
                width=1,
            )

            # Percentage above bar
            pct_text = f"{p_item['pct']:.1f}%"
            draw.text(
                (bx1, max(chart_y1 + 2, by1 - font_small.size - 3)),
                pct_text,
                fill=(230, 235, 245, 255),
                font=font_small,
            )

            # Index # and short label below chart
            idx_text = f"#{p_item['index']}"
            short_name = p_item["name"].split("/")[0].strip().split(" ")[0]
            draw.text((bx1, chart_y2 + 3), idx_text, fill=(255, 255, 255, 255), font=font_small)
            draw.text((bx1, chart_y2 + 4 + font_small.size), short_name, fill=(185, 195, 210, 255), font=font_small)

        # Composite overlay onto copy of the image
        result = Image.alpha_composite(base, overlay).convert("RGB")
        return result


def select_image_console() -> str:
    """Console file picker for Pydroid 3 with Android storage fallback."""
    search_dirs = [os.getcwd(), "/storage/emulated/0/Download", "/storage/emulated/0/Pictures"]
    valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    found_files = []

    for d in search_dirs:
        if os.path.isdir(d):
            try:
                for fname in sorted(os.listdir(d)):
                    if fname.lower().endswith(valid_exts):
                        found_files.append(os.path.join(d, fname))
            except PermissionError:
                pass
        if found_files:
            break

    if found_files:
        print("\nAvailable images found :")
        for idx, path in enumerate(found_files[:20], start=1):
            print(f"  [{idx}] {os.path.basename(path)}  ({os.path.dirname(path)})")
        choice = input("\nEnter image number or full file path : ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(found_files[:20]):
            return found_files[int(choice) - 1]
        return choice

    return input("Enter full path to image file : ").strip()


if __name__ == "__main__":
    img_path = select_image_console()

    if not os.path.isfile(img_path):
        print(f"File not found : {img_path}")
    else:
        with Image.open(img_path) as source_img:
            analyzer = ImageColorAnalyzerHUD(top_n_colors=5)
            output_img = analyzer.render_on_image(source_img)

        base_name, _ = os.path.splitext(os.path.basename(img_path))
        out_dir = os.path.dirname(img_path) or "/storage/emulated/0/Download"
        out_path = os.path.join(out_dir, f"{base_name}_color_hud.png")

        try:
            output_img.save(out_path, format="PNG")
        except PermissionError:
            out_path = os.path.join("/storage/emulated/0/Download", f"{base_name}_color_hud.png")
            output_img.save(out_path, format="PNG")

        print(f"\nSaved annotated copy to : {out_path}")
        output_img.show()
