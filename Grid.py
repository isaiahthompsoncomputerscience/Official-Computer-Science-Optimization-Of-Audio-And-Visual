import os
import numpy as np
from PIL import Image


class SquareGridOverlay:
    """
    Applies a solid black i x i grid overlay (i rows x i columns) with custom
    pixel thickness onto any image using pure console text input. Compatible
    with Pydroid 3 (Android) and Windows 11.
    """

    def __init__(
        self,
        grid_size: int = 4,
        line_thickness: int = 1,
        line_color: tuple = (0, 0, 0),
    ):
        if not isinstance(grid_size, int) or grid_size < 1:
            raise ValueError("Grid size i must be a positive integer (e.g., 4 for 4x4).")
        if not isinstance(line_thickness, int) or line_thickness < 1:
            raise ValueError("Line thickness must be a positive integer (e.g., 1).")

        self.grid_size = grid_size
        self.line_thickness = line_thickness
        self.line_color = line_color

    def apply_grid(self, image_path: str, output_path: str = None) -> str:
        clean_path = os.path.expanduser(image_path.strip().strip('"').strip("'"))

        if not os.path.isfile(clean_path):
            raise FileNotFoundError(f"Input image not found : {clean_path}")

        with Image.open(clean_path) as img:
            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )
            working_mode = "RGBA" if has_alpha else "RGB"
            converted = img.convert(working_mode)
            arr = np.array(converted, dtype=np.uint8)

        height, width = arr.shape[:2]

        if height < self.grid_size or width < self.grid_size:
            raise ValueError(
                f"Image dimensions ({width}x{height}) are too small for a "
                f"{self.grid_size}x{self.grid_size} grid."
            )

        fill_value = (
            (*self.line_color, 255) if working_mode == "RGBA" else self.line_color
        )

        half_before = self.line_thickness // 2
        half_after = self.line_thickness - half_before

        # Calculate evenly spaced internal divider coordinates + outer borders
        x_coords = np.linspace(0, width - 1, self.grid_size + 1, dtype=int)
        y_coords = np.linspace(0, height - 1, self.grid_size + 1, dtype=int)

        # Draw vertical grid lines centered on each coordinate (clamped at outer edges)
        for x in x_coords:
            start_x = max(0, min(x - half_before, width - self.line_thickness))
            end_x = min(width, start_x + self.line_thickness)
            arr[:, start_x:end_x] = fill_value

        # Draw horizontal grid lines centered on each coordinate (clamped at outer edges)
        for y in y_coords:
            start_y = max(0, min(y - half_before, height - self.line_thickness))
            end_y = min(height, start_y + self.line_thickness)
            arr[start_y:end_y, :] = fill_value

        if output_path is None:
            directory, filename = os.path.split(clean_path)
            name, _ = os.path.splitext(filename)
            output_path = os.path.join(
                directory,
                f"{name}_{self.grid_size}x{self.grid_size}_{self.line_thickness}px_grid.png",
            )

        result_img = Image.fromarray(arr, mode=working_mode)

        try:
            result_img.save(output_path, format="PNG")
        except PermissionError:
            # Fallback to Android public Download folder if directory is read-only
            android_download = "/storage/emulated/0/Download"
            if os.path.isdir(android_download):
                output_path = os.path.join(
                    android_download, os.path.basename(output_path)
                )
                result_img.save(output_path, format="PNG")
            else:
                raise

        return output_path


def prompt_for_image() -> str:
    """Prompts the user via console text input or lists local directory images."""
    valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".gif")
    local_images = sorted(
        [f for f in os.listdir(".") if f.lower().endswith(valid_exts)]
    )

    if local_images:
        print("Images found in current folder :")
        for idx, fname in enumerate(local_images, start=1):
            print(f"  [{idx}] {fname}")
        print()

    user_entry = input(
        "Enter image number from list above, filename, or full file path : "
    ).strip()

    if user_entry.isdigit() and local_images:
        choice_idx = int(user_entry) - 1
        if 0 <= choice_idx < len(local_images):
            return os.path.abspath(local_images[choice_idx])

    return user_entry


def prompt_for_positive_int(prompt_text: str, default: int) -> int:
    """Prompts the user for a positive integer with a default fallback."""
    raw_value = input(f"{prompt_text} (press Enter for {default}) : ").strip()

    if not raw_value:
        return default

    if not raw_value.isdigit() or int(raw_value) < 1:
        raise ValueError("Input must be a positive integer greater than 0.")

    return int(raw_value)


if __name__ == "__main__":
    input_file = prompt_for_image()

    if input_file:
        try:
            i = prompt_for_positive_int(
                "Enter grid size i for an i x i grid", default=4
            )
            thickness = prompt_for_positive_int(
                "Enter grid line thickness in pixels", default=1
            )
            processor = SquareGridOverlay(
                grid_size=i, line_thickness=thickness, line_color=(0, 0, 0)
            )
            saved_file = processor.apply_grid(input_file)
            print(
                f"Success! Saved {i}x{i} ({thickness}px thick) gridded image to : {saved_file}"
            )
        except Exception as err:
            print(f"Error : {err}")
    else:
        print("No input provided. Exiting.")
