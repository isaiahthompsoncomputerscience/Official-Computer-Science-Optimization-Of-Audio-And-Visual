import os
import numpy as np
from PIL import Image


class ExactRowPixelWeaver:
    """
    Reorders each row of an image so that every original pixel is preserved
    (an exact permutation) while weaving all distinct colors as evenly as
    mathematically possible across the row width using error-diffusion spacing.
    """

    def __init__(self, image_path: str):
        self.image_path = image_path
        self.original_image = Image.open(image_path).convert("RGB")
        self.width, self.height = self.original_image.size

    @staticmethod
    def _weave_single_row(row_pixels: np.ndarray) -> np.ndarray:
        """
        Interleaves all pixels in a single row (shape: [width, 3]) evenly
        by color frequency without dropping or duplicating any pixel.
        """
        width = row_pixels.shape[0]
        if width <= 1:
            return row_pixels.copy()

        # Identify unique RGB colors and their exact counts in this row
        unique_colors, inverse_indices, counts = np.unique(
            row_pixels, axis=0, return_inverse=True, return_counts=True
        )

        num_colors = len(unique_colors)
        if num_colors == 1:
            return row_pixels.copy()

        # Sort colors by frequency (descending) so dominant colors form the base weave
        order = np.argsort(-counts)
        sorted_colors = unique_colors[order]
        sorted_counts = counts[order].astype(np.float64)

        # Bresenham / error-accumulator weaving across exact row slots
        # Each color accumulates weight proportional to its count at every step
        accumulators = np.zeros(num_colors, dtype=np.float64)
        remaining = sorted_counts.copy()
        woven_row = np.empty_like(row_pixels)

        for x in range(width):
            # Only add weight to colors that still have pixels left to place
            active_mask = remaining > 0
            accumulators[active_mask] += sorted_counts[active_mask]

            # Mask out exhausted colors so they are never selected again
            masked_acc = np.where(active_mask, accumulators, -np.inf)
            chosen_idx = int(np.argmax(masked_acc))

            woven_row[x] = sorted_colors[chosen_idx]
            accumulators[chosen_idx] -= width
            remaining[chosen_idx] -= 1

        return woven_row

    def process(self) -> Image.Image:
        """Applies exact pixel weaving independently to every row in the image."""
        img_array = np.array(self.original_image, dtype=np.uint8)
        woven_array = np.empty_like(img_array)

        for y in range(self.height):
            woven_array[y] = self._weave_single_row(img_array[y])

        return Image.fromarray(woven_array, mode="RGB")

    def save_output(self, output_image: Image.Image, suffix: str = "_woven") -> str:
        """Saves the processed image to the current directory or Android Download fallback."""
        base_name = os.path.splitext(os.path.basename(self.image_path))[0]
        out_filename = f"{base_name}{suffix}.png"

        primary_path = os.path.join(os.getcwd(), out_filename)
        try:
            output_image.save(primary_path, format="PNG")
            return primary_path
        except OSError:
            android_download = "/storage/emulated/0/Download"
            if os.path.isdir(android_download):
                fallback_path = os.path.join(android_download, out_filename)
                output_image.save(fallback_path, format="PNG")
                return fallback_path
            raise


def select_image_from_cwd() -> str:
    """Scans the current working directory and prompts for a numbered image choice."""
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff")
    cwd = os.getcwd()
    files = sorted(
        f for f in os.listdir(cwd)
        if os.path.isfile(os.path.join(cwd, f)) and f.lower().endswith(valid_exts)
    )

    if not files:
        raise FileNotFoundError(f"No supported image files found in: {cwd}")

    print(f"\nImages found in {cwd}:")
    for idx, filename in enumerate(files, start=1):
        print(f"  [{idx}] {filename}")

    while True:
        choice = input("\nEnter the number of the image to weave: ").strip()
        if choice.isdigit():
            selected_idx = int(choice)
            if 1 <= selected_idx <= len(files):
                return os.path.join(cwd, files[selected_idx - 1])
        print(f"Invalid selection. Please enter a number between 1 and {len(files)}.")


def main():
    try:
        selected_path = select_image_from_cwd()
        print(f"\nProcessing: {os.path.basename(selected_path)}...")

        weaver = ExactRowPixelWeaver(selected_path)
        result_img = weaver.process()
        saved_path = weaver.save_output(result_img)

        print(f"Done! Woven image saved to:\n{saved_path}")
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    main()
