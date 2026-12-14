import os
import sys
import glob
import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

class SpectrumSignatureMatcher:
    """
    Extracts a 16-Color Spectrum Scale Mapping directly from an existing
    analysis dashboard image and finds the closest matching images or
    video frames inside a directory.
    Compatible with Pydroid 3 (Android) and Windows 11.
    """

    # Exact 16-Color Saturated RGB Spectrum Palette (#1 Pure Blue -> #16 Indigo/Violet)
    PALETTE_16 = np.array((
        (0, 0, 255),      # #1 Pure Blue
        (0, 127, 255),    # #2 Cerulean Blue
        (0, 191, 255),    # #3 Sky Blue
        (0, 255, 255),    # #4 Aquamarine / Cyan
        (0, 255, 127),    # #5 Mint
        (0, 191, 0),      # #6 Kelly Green
        (0, 255, 0),      # #7 Lime / Pure Green
        (191, 255, 0),    # #8 Chartreuse
        (255, 255, 0),    # #9 Pure Yellow
        (255, 159, 0),    # #10 Safety Orange / Amber
        (255, 79, 0),     # #11 Red-Orange
        (255, 0, 0),      # #12 Pure Red
        (255, 0, 127),    # #13 Fuchsia
        (255, 0, 255),    # #14 Magenta
        (159, 0, 255),    # #15 Deep Purple
        (95, 0, 255),     # #16 Indigo / Violet
    ), dtype=np.float32)

    COLOR_NAMES = [
        "#1 Pure Blue", "#2 Cerulean", "#3 Sky", "#4 Aquamarine",
        "#5 Mint", "#6 Kelly", "#7 Lime", "#8 Chartreuse",
        "#9 Pure Yellow", "#10 Safety", "#11 Red-Orange", "#12 Pure Red",
        "#13 Fuchsia", "#14 Magenta", "#15 Deep Purple", "#16 Indigo"
    ]

    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")

    def __init__(self, resize_dim=(160, 160), frame_stride=15):
        """
        :param resize_dim: Downsample size (W, H) for fast Euclidean pixel mapping.
        :param frame_stride: Analyze every Nth frame in videos for speed (1 = every frame).
        """
        self.resize_dim = resize_dim
        self.frame_stride = max(1, int(frame_stride))

    def _has_bottom_overlay(self, rgb_arr: np.ndarray) -> bool:
        """
        Detects if an image contains the dark analysis dashboard at the bottom
        by checking for the dark slate background band in the lower 30%.
        """
        h, w, _ = rgb_arr.shape
        if h < 200:
            return False
        band = rgb_arr[int(h * 0.78):int(h * 0.96), :, :]
        # Background of the overlay panel is very dark neutral gray (~20-35 RGB)
        dark_mask = (np.max(band, axis=2) < 48) & (np.ptp(band, axis=2) < 15)
        return float(np.mean(dark_mask)) > 0.45
    def extract_spectrum_from_overlay(self, dashboard_image_path: str) -> np.ndarray:
        """
        Reads the 16-Color Spectrum Scale Mapping directly from the bar chart
        at the bottom of an overlay image by measuring the vertical pixel height
        of each of the 16 colored columns.
        """
        img = Image.open(dashboard_image_path).convert("RGB")
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape

        # Locate the bottom spectrum chart region (roughly bottom 22% of the frame)
        y_start = int(h * 0.76)
        y_end = int(h * 0.965)
        chart_region = arr[y_start:y_end, :, :]

        # Identify saturated bar pixels (bars are vivid; background & text are gray/white)
        saturation = np.max(chart_region, axis=2) - np.min(chart_region, axis=2)
        bar_mask = saturation > 75.0

        # Find horizontal X bounds of the 16-bar group
        col_activity = np.sum(bar_mask, axis=0)
        active_xs = np.where(col_activity > 0)[0]

        # Fallback: if all bars are tiny, use standard chart margins (3% to 97% width)
        if len(active_xs) < 16:
            x_min, x_max = int(w * 0.03), int(w * 0.97)
        else:
            # Divide full chart width into 16 equal slots aligned with the layout
            x_min, x_max = int(w * 0.025), int(w * 0.975)

        # Find baseline Y (bottom of the tallest bar)
        row_activity = np.sum(bar_mask, axis=1)
        active_ys = np.where(row_activity > 0)[0]
        if len(active_ys) == 0:
            raise ValueError("Could not detect colored spectrum bars in the overlay.")

        baseline_y = int(np.max(active_ys))
        slot_width = (x_max - x_min) / 16.0

        raw_heights = np.zeros(16, dtype=np.float32)

        for i in range(16):
            sx0 = int(x_min + i * slot_width + slot_width * 0.15)
            sx1 = int(x_min + (i + 1) * slot_width - slot_width * 0.15)
            sx1 = max(sx0 + 1, sx1)

            slot_patch = chart_region[:baseline_y + 1, sx0:sx1, :]
            slot_sat = saturation[:baseline_y + 1, sx0:sx1]

            # Match pixels in this column slot to the expected palette color #i
            target_rgb = self.PALETTE_16[i]
            color_dist = np.linalg.norm(slot_patch - target_rgb, axis=2)

            # A pixel belongs to bar #i if it is saturated and close to palette color #i
            valid_bar_pixels = (slot_sat > 70.0) & (color_dist < 110.0)
            bar_rows = np.where(np.mean(valid_bar_pixels, axis=1) > 0.35)[0]

            if len(bar_rows) > 0:
                top_y = int(np.min(bar_rows))
                raw_heights[i] = float(baseline_y - top_y + 1)
            else:
                raw_heights[i] = 0.0

        total = float(np.sum(raw_heights))
        if total <= 0:
            raise ValueError("Extracted zero total bar height from overlay image.")

        # Normalize to percentage distribution summing to 100.0%
        spectrum_pct = (raw_heights / total) * 100.0
        return spectrum_pct

    def compute_image_spectrum(self, rgb_arr: np.ndarray) -> np.ndarray:
        """
        Computes the 16-Color Spectrum Scale Mapping (Euclidean Nearest Pixels)
        for any raw RGB image or video frame. Automatically crops out the bottom
        dashboard if the candidate image also has an overlay.
        """
        if self._has_bottom_overlay(rgb_arr):
            h = rgb_arr.shape[0]
            rgb_arr = rgb_arr[:int(h * 0.65), :, :]

        pil_img = Image.fromarray(rgb_arr.astype(np.uint8)).resize(
            self.resize_dim, Image.Resampling.BILINEAR
        )
        pixels = np.array(pil_img, dtype=np.float32).reshape(-1, 3)

        # Compute squared Euclidean distance from every pixel to all 16 palette colors
        # Shape: (num_pixels, 16)
        diff = pixels[:, None, :] - self.PALETTE_16[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        nearest_idx = np.argmin(dist_sq, axis=1)

        counts = np.bincount(nearest_idx, minlength=16).astype(np.float32)
        spectrum_pct = (counts / float(len(pixels))) * 100.0
        return spectrum_pct

    @staticmethod
    def compare_spectra(vec_a: np.ndarray, vec_b: np.ndarray) -> dict:
        """
        Compares two 16-element percentage vectors and returns similarity metrics.
        """
        # L1 Manhattan distance (0 = identical, 200 = completely disjoint)
        l1_dist = float(np.sum(np.abs(vec_a - vec_b)))
        # Histogram intersection similarity (100% = exact match)
        overlap_pct = float(np.sum(np.minimum(vec_a, vec_b)))
        # Cosine similarity (1.0 = identical direction)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        cosine_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b + 1e-8))

        return {
            "overlap_pct": overlap_pct,
            "cosine_sim": cosine_sim,
            "l1_dist": l1_dist
        }
    @staticmethod
    def _print_progress(prefix: str, current: int, total: int, extra: str = ""):
        """
        Prints single-line updating progress compatible with Pydroid 3 and Windows 11.
        """
        if total > 0:
            pct = (current / float(total)) * 100.0
            msg = f"\r{prefix} [{current}/{total} | {pct:5.1f}%] {extra}"
        else:
            msg = f"\r{prefix} [{current} frames] {extra}"
        sys.stdout.write(msg.ljust(78))
        sys.stdout.flush()

    @staticmethod
    def _select_spaced_video_frames(
        sorted_frames: list,
        max_frames: int = None,
        min_gap_sec: float = None,
        video_duration_sec: float = 0.0
    ) -> list:
        """
        Picks top-ranked frames from a single video while enforcing a minimum
        time gap (in seconds). If min_gap_sec is None, automatically scales the
        gap proportionally to the video's duration.
        """
        if not sorted_frames:
            return []

        if min_gap_sec is None:
            slots = max_frames if (max_frames is not None and max_frames > 0) else 8
            effective_gap = max(0.25, video_duration_sec / (slots * 1.5))
        else:
            effective_gap = max(0.0, float(min_gap_sec))

        if effective_gap <= 0.0:
            return sorted_frames[:max_frames] if (max_frames is not None and max_frames > 0) else sorted_frames

        selected = []
        for candidate in sorted_frames:
            cand_time = candidate["timestamp_sec"]
            if all(abs(cand_time - kept["timestamp_sec"]) >= effective_gap for kept in selected):
                selected.append(candidate)
                if max_frames is not None and max_frames > 0 and len(selected) >= max_frames:
                    break
        return selected

    def search_directory(
        self,
        target_spectrum: np.ndarray,
        search_dir: str,
        top_k: int = 5,
        max_frames_per_video: int = None,
        min_gap_sec: float = None
    ) -> list:
        """
        Scans all images and videos in search_dir, keeps up to max_frames_per_video
        closest frames spaced by min_gap_sec (or auto-scaled gap) from each video,
        and returns the top_k overall matches.
        """
        results = []
        supported_exts = self.IMAGE_EXTS + self.VIDEO_EXTS
        media_files = sorted([
            f for f in glob.glob(os.path.join(search_dir, "*"))
            if os.path.isfile(f) and os.path.splitext(f)[1].lower() in supported_exts
        ])

        total_files = len(media_files)
        if total_files == 0:
            return results

        print(f"Found {total_files} supported media file(s) to scan.\n")

        for file_num, filepath in enumerate(media_files, start=1):
            fname = os.path.basename(filepath)
            ext = os.path.splitext(filepath)[1].lower()
            file_tag = f"File {file_num}/{total_files}"

            # 1. Process standalone images
            if ext in self.IMAGE_EXTS:
                self._print_progress(file_tag, file_num, total_files, f"Image : {fname[:32]}")
                try:
                    with Image.open(filepath) as im:
                        rgb = np.array(im.convert("RGB"))
                    spec = self.compute_image_spectrum(rgb)
                    metrics = self.compare_spectra(target_spectrum, spec)
                    results.append({
                        "source_path": filepath,
                        "type": "image",
                        "frame_idx": None,
                        "timestamp_sec": None,
                        "spectrum": spec,
                        **metrics
                    })
                except Exception as exc:
                    print(f"\n[Skip Image] {fname} : {exc}")

            # 2. Process videos frame-by-frame
            elif ext in self.VIDEO_EXTS:
                if not HAS_CV2:
                    print(f"\n[Warning] OpenCV (cv2) not installed; skipping video : {fname}")
                    continue

                cap = cv2.VideoCapture(filepath)
                if not cap.isOpened():
                    print(f"\n[Skip Video] Cannot open : {fname}")
                    continue

                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                frame_idx = 0
                best_vid_overlap = 0.0
                video_results = []

                while True:
                    ret, bgr_frame = cap.read()
                    if not ret:
                        break

                    if frame_idx % self.frame_stride == 0:
                        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                        spec = self.compute_image_spectrum(rgb_frame)
                        metrics = self.compare_spectra(target_spectrum, spec)
                        if metrics["overlap_pct"] > best_vid_overlap:
                            best_vid_overlap = metrics["overlap_pct"]

                        video_results.append({
                            "source_path": filepath,
                            "type": "video_frame",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(frame_idx / fps, 3),
                            "spectrum": spec,
                            **metrics
                        })

                        self._print_progress(
                            f"{file_tag} ({fname[:16]})",
                            frame_idx + 1,
                            total_frames,
                            f"Best : {best_vid_overlap:4.1f}%"
                        )

                    frame_idx += 1

                if total_frames > 0:
                    self._print_progress(
                        f"{file_tag} ({fname[:16]})",
                        total_frames,
                        total_frames,
                        f"Best : {best_vid_overlap:4.1f}%"
                    )
                print()
                cap.release()

                video_duration_sec = (frame_idx / fps) if fps > 0 else 0.0

                # Rank this video's frames and enforce auto-scaled or fixed time gap
                video_results.sort(key=lambda r: (r["overlap_pct"], r["cosine_sim"]), reverse=True)
                video_results = self._select_spaced_video_frames(
                    video_results,
                    max_frames=max_frames_per_video,
                    min_gap_sec=min_gap_sec,
                    video_duration_sec=video_duration_sec
                )

                results.extend(video_results)

        print("\nScan complete.")
        # Sort all kept results by highest histogram overlap first, then cosine similarity
        results.sort(key=lambda r: (r["overlap_pct"], r["cosine_sim"]), reverse=True)
        return results[:top_k] if (top_k is not None and top_k > 0) else results
    def export_matches(self, matches: list, out_dir: str):
        """
        Saves the top matching images or extracted video frames to out_dir.
        """
        os.makedirs(out_dir, exist_ok=True)
        total_export = len(matches)

        for rank, item in enumerate(matches, start=1):
            self._print_progress("Exporting matches", rank, total_export, f"Rank #{rank}")
            base = os.path.splitext(os.path.basename(item["source_path"]))[0]
            score_tag = f"overlap_{item['overlap_pct']:.1f}pct"

            if item["type"] == "image":
                out_name = f"rank_{rank:02d}_{score_tag}_{base}.png"
                with Image.open(item["source_path"]) as im:
                    im.convert("RGB").save(os.path.join(out_dir, out_name))

            elif item["type"] == "video_frame" and HAS_CV2:
                cap = cv2.VideoCapture(item["source_path"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, item["frame_idx"])
                ret, bgr = cap.read()
                cap.release()
                if ret:
                    out_name = f"rank_{rank:02d}_{score_tag}_{base}_frame_{item['frame_idx']}.png"
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    Image.fromarray(rgb).save(os.path.join(out_dir, out_name))

        print()

def main():
    print("=== 16-Color Spectrum Scale Matcher ===")
    ref_path = input("Enter path to reference overlay image : ").strip().strip('"')
    if not os.path.isfile(ref_path):
        print("Error : Reference image file not found.")
        sys.exit(1)

    search_dir = input("Enter directory path of images/videos to search : ").strip().strip('"')
    if not os.path.isdir(search_dir):
        print("Error : Search directory not found.")
        sys.exit(1)

    stride_in = input("Video frame step (default 15, enter 1 for every frame) : ").strip()
    stride = int(stride_in) if stride_in.isdigit() and int(stride_in) > 0 else 15

    top_k_in = input("Number of top matches to output (default 5) : ").strip()
    top_k = int(top_k_in) if top_k_in.isdigit() and int(top_k_in) > 0 else 5

    max_vid_in = input("Max frames per video (default unlimited, press Enter to skip) : ").strip()
    max_per_video = int(max_vid_in) if max_vid_in.isdigit() and int(max_vid_in) > 0 else None

    gap_in = input("Min seconds gap per video (press Enter for Auto-Scale, or enter seconds) : ").strip()
    if not gap_in:
        min_gap_sec = None
    else:
        try:
            min_gap_sec = max(0.0, float(gap_in))
        except ValueError:
            min_gap_sec = None

    matcher = SpectrumSignatureMatcher(resize_dim=(160, 160), frame_stride=stride)

    print("\nReading 16-Color Spectrum Scale Mapping from reference overlay...")
    target_vec = matcher.extract_spectrum_from_overlay(ref_path)

    print("\nExtracted Reference Spectrum Distribution :")
    for name, pct in zip(matcher.COLOR_NAMES, target_vec):
        print(f"  {name:<16} : {pct:5.1f}%")

    print(f"\nScanning directory : {search_dir} ...")
    top_matches = matcher.search_directory(
        target_vec,
        search_dir,
        top_k=top_k,
        max_frames_per_video=max_per_video,
        min_gap_sec=min_gap_sec
    )

    if not top_matches:
        print("No supported images or video frames found in directory.")
        sys.exit(0)

    print("\n=== Top Closest Matches ===")
    for idx, m in enumerate(top_matches, start=1):
        loc = f"Frame {m['frame_idx']} ({m['timestamp_sec']}s)" if m["type"] == "video_frame" else "Full Image"
        print(
            f"#{idx} | Overlap : {m['overlap_pct']:5.1f}% | "
            f"Cosine : {m['cosine_sim']:.4f} | "
            f"File : {os.path.basename(m['source_path'])} [{loc}]"
        )

    out_dir = os.path.join(search_dir, "spectrum_matches_out")
    matcher.export_matches(top_matches, out_dir)
    print(f"\nSaved top matching frames/images to : {out_dir}")

if __name__ == "__main__":
    main()

