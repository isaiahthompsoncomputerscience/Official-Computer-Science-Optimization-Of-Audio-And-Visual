import os
from PIL import Image, ImageDraw, ImageFont


class PaletteSwatchGenerator:
    """
    Generates high-resolution, single-column vertical strip PNGs for the
    16-color, 32-color, 10-shade Monk Skin Tone palettes, and a 16-color
    quantized version of the 10-shade Monk Skin Tone palette.
    """

    def __init__(self, output_dir: str = "."):
        self.output_dir = output_dir

        self.palette_16 = [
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

        self.palette_32 = [
            ("Pure Blue (Start)", (0, 0, 255)),
            ("Cobalt Blue", (0, 47, 255)),
            ("Cerulean Blue", (0, 95, 255)),
            ("Azure Blue", (0, 143, 255)),
            ("Sky Blue", (0, 191, 255)),
            ("Electric Cyan", (0, 239, 255)),
            ("Aquamarine / Cyan", (0, 255, 223)),
            ("Seafoam Green", (0, 255, 175)),
            ("Mint Green", (0, 255, 127)),
            ("Spring Green", (0, 255, 79)),
            ("Kelly Green", (0, 255, 31)),
            ("Emerald Neon", (16, 255, 0)),
            ("Lime Green", (63, 255, 0)),
            ("Bright Lawn Green", (111, 255, 0)),
            ("Chartreuse", (159, 255, 0)),
            ("Electric Yellow-Green", (207, 255, 0)),
            ("Pure Yellow", (255, 255, 0)),
            ("Amber Gold", (255, 207, 0)),
            ("Safety Orange", (255, 159, 0)),
            ("Tangerine Orange", (255, 111, 0)),
            ("Red-Orange", (255, 63, 0)),
            ("Scarlet Vermilion", (255, 16, 0)),
            ("Pure Red", (255, 0, 31)),
            ("Crimson Rose", (255, 0, 79)),
            ("Fuchsia / Pink", (255, 0, 127)),
            ("Hot Pink", (255, 0, 175)),
            ("Magenta", (255, 0, 223)),
            ("Electric Orchid", (239, 0, 255)),
            ("Deep Purple", (191, 0, 255)),
            ("Royal Violet", (143, 0, 255)),
            ("Indigo / Violet", (95, 0, 255)),
            ("Ultramarine Blue", (48, 0, 255)),
        ]

        self.palette_monk_10 = [
            ("Monk 01 — Alabaster / Fair Ivory", (246, 237, 228)),
            ("Monk 02 — Porcelain / Pale Ivory", (243, 231, 219)),
            ("Monk 03 — Warm Cream / Light Sand", (247, 234, 208)),
            ("Monk 04 — Light Beige / Warm Sand", (234, 218, 186)),
            ("Monk 05 — Golden Honey / Medium", (215, 189, 150)),
            ("Monk 06 — Tawny / Warm Caramel", (160, 126, 86)),
            ("Monk 07 — Bronze / Rich Almond", (130, 92, 67)),
            ("Monk 08 — Chestnut / Deep Copper", (96, 65, 52)),
            ("Monk 09 — Rich Mocha / Mahogany", (58, 49, 42)),
            ("Monk 10 — Deep Espresso / Ebony", (41, 36, 32)),
        ]
    def _load_fonts(self):
        """Loads jumbo scalable TrueType fonts across Windows 11, Linux, and Pydroid 3."""
        bold_candidates = [
            "arialbd.ttf",
            "arial.ttf",
            "DejaVuSans-Bold.ttf",
            "/system/fonts/Roboto-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        regular_candidates = [
            "arial.ttf",
            "DejaVuSans.ttf",
            "/system/fonts/Roboto-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]

        header_font = None
        name_font = None
        meta_font = None

        for path in bold_candidates:
            try:
                header_font = ImageFont.truetype(path, 76)
                name_font = ImageFont.truetype(path, 56)
                break
            except OSError:
                continue

        for path in regular_candidates:
            try:
                meta_font = ImageFont.truetype(path, 42)
                break
            except OSError:
                continue

        if header_font is None:
            header_font = ImageFont.load_default(size=76)
        if name_font is None:
            name_font = ImageFont.load_default(size=56)
        if meta_font is None:
            meta_font = ImageFont.load_default(size=42)

        return header_font, name_font, meta_font

    def _get_save_path(self, filename: str) -> str:
        """Resolves a writable output path across Windows 11 and Android Pydroid 3."""
        primary_path = os.path.join(self.output_dir, filename)
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            with open(primary_path, "wb") as test_file:
                pass
            os.remove(primary_path)
            return primary_path
        except OSError:
            android_download = "/storage/emulated/0/Download"
            if os.path.isdir(android_download):
                return os.path.join(android_download, filename)
            return filename

    def _closest_16_color(self, rgb: tuple[int, int, int]) -> tuple[str, tuple[int, int, int]]:
        """Finds the closest color in self.palette_16 using squared Euclidean RGB distance."""
        r, g, b = rgb
        best_name = self.palette_16[0][0]
        best_rgb = self.palette_16[0][1]
        best_dist = float("inf")

        for target_name, target_rgb in self.palette_16:
            tr, tg, tb = target_rgb
            dist = (r - tr) ** 2 + (g - tg) ** 2 + (b - tb) ** 2
            if dist < best_dist:
                best_dist = dist
                best_name = target_name
                best_rgb = target_rgb

        return best_name, best_rgb

    def _build_mapped_monk_10(self) -> list[tuple[str, tuple[int, int, int], str]]:
        """Maps each Monk Skin Tone shade to its closest color in self.palette_16."""
        mapped = []
        for monk_name, orig_rgb in self.palette_monk_10:
            matched_name, matched_rgb = self._closest_16_color(orig_rgb)
            mapped.append((monk_name, matched_rgb, matched_name))
        return mapped

    def render_palette_image(self, palette: list, title: str, filename: str) -> str:
        """Renders a single-column vertical strip of oversized color swatches and labels."""
        total_items = len(palette)

        card_width = 1800
        card_height = 260
        swatch_width = 620
        padding = 44
        header_height = 170

        img_width = padding + card_width + padding
        img_height = header_height + padding + total_items * (card_height + padding)

        img = Image.new("RGB", (img_width, img_height), (242, 244, 248))
        draw = ImageDraw.Draw(img)
        header_font, name_font, meta_font = self._load_fonts()

        # Draw Main Title
        draw.text((padding, 48), title, fill=(15, 17, 22), font=header_font)

        for idx, entry in enumerate(palette):
            name = entry[0]
            rgb = entry[1]
            mapped_label = entry[2] if len(entry) > 2 else None

            x0 = padding
            y0 = header_height + padding + idx * (card_height + padding)
            x1 = x0 + card_width
            y1 = y0 + card_height

            # Card background & border
            draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(190, 196, 206), width=5)

            # Extra-wide Color Swatch Block
            sx0 = x0 + 18
            sy0 = y0 + 18
            sx1 = x0 + swatch_width
            sy1 = y1 - 18
            draw.rectangle([sx0, sy0, sx1, sy1], fill=rgb, outline=(130, 136, 148), width=3)

            # Jumbo Attached Text Labels
            tx = sx1 + 48
            hex_code = "#{:02X}{:02X}{:02X}".format(*rgb)
            rgb_text = f"RGB : ({rgb[0]}, {rgb[1]}, {rgb[2]})"
            hex_text = f"HEX : {hex_code}"
            if mapped_label:
                hex_text = f"HEX : {hex_code}  |  {mapped_label}"

            draw.text((tx, y0 + 28), f"{idx + 1}. {name}", fill=(12, 14, 18), font=name_font)
            draw.text((tx, y0 + 114), rgb_text, fill=(60, 66, 76), font=meta_font)
            draw.text((tx, y0 + 176), hex_text, fill=(60, 66, 76), font=meta_font)

        save_path = self._get_save_path(filename)
        img.save(save_path, format="PNG")
        return os.path.abspath(save_path)

    def generate_both(self) -> tuple[str, str]:
        """Generates both the 16-color and 32-color single-column vertical PNGs."""
        path_16 = self.render_palette_image(
            palette=self.palette_16,
            title="16-Color Pure-Hue Perimeter Palette",
            filename="palette_16_colors_vertical.png",
        )
        path_32 = self.render_palette_image(
            palette=self.palette_32,
            title="32-Color Pure-Hue Perimeter Palette",
            filename="palette_32_colors_vertical.png",
        )
        return path_16, path_32

    def generate_all(self) -> tuple[str, str, str, str]:
        """Generates the 16-color, 32-color, Monk 10, and Monk 10 Mapped-to-16 PNGs."""
        path_16, path_32 = self.generate_both()
        path_monk = self.render_palette_image(
            palette=self.palette_monk_10,
            title="10-Shade Monk Skin Tone (MST) Palette",
            filename="palette_monk_10_vertical.png",
        )
        path_monk_mapped = self.render_palette_image(
            palette=self._build_mapped_monk_10(),
            title="10-Shade Monk Skin Tone (Mapped to 16-Color Palette)",
            filename="palette_monk_10_mapped_to_16_vertical.png",
        )
        return path_16, path_32, path_monk, path_monk_mapped


if __name__ == "__main__":
    generator = PaletteSwatchGenerator()
    file_16, file_32, file_monk, file_monk_mapped = generator.generate_all()
    print(f"Saved 16-color vertical image           : {file_16}")
    print(f"Saved 32-color vertical image           : {file_32}")
    print(f"Saved Monk 10 vertical image            : {file_monk}")
    print(f"Saved Monk 10 mapped-to-16 vertical img : {file_monk_mapped}")
