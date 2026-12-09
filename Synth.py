import os
import wave
import numpy as np
from PIL import Image

class BlueSpectrumSonifier:
    """
    Maps an image's horizontal pixel lines to the audio spectrum,
    anchoring the color-to-frequency mapping at Pure Blue (240 deg).
    Includes 50% Overlap-Add smoothing and 12-tone semitone quantization
    for smooth, in-tune musical playback.
    Designed for Pydroid 3 on Android.
    """

    def __init__(
        self,
        sample_rate=44100,
        spectral_root_freq=261.63,  # C4 (Pure Blue anchor in Spectral mode)
        min_freq=110.00,            # A2 (Pure Blue anchor in Raster mode)
        max_freq=1760.00,           # A6 (Full spectrum wrap in Raster mode)
        row_duration_ms=45,
        quantize_semitones=True,    # Snaps hues to exact 12-EDO musical notes
        mode="spectral"             # "spectral" (color = chord) or "raster" (pixel = FM scan)
    ):
        self.sample_rate = sample_rate
        self.spectral_root_freq = spectral_root_freq
        self.min_freq = min_freq
        self.max_freq = max_freq
        self.row_duration_ms = row_duration_ms
        self.quantize_semitones = quantize_semitones
        self.mode = mode.lower()

    def _rgb_to_blue_shifted_hsv(self, rgb_array):
        """
        Converts an (H, W, 3) uint8 RGB array to HSV where:
        - Hue 0.0   = Pure Blue (240 deg)  -> Root (0 semitones)
        - Hue ~0.17 = Cyan (180 deg)       -> Major Second (+2 semitones)
        - Hue ~0.33 = Green (120 deg)      -> Major Third (+4 semitones)
        - Hue ~0.50 = Yellow (60 deg)      -> Tritone (+6 semitones)
        - Hue ~0.58 = Orange (30 deg)      -> Perfect Fifth (+7 semitones)
        - Hue ~0.67 = Red (0 deg)          -> Minor Sixth (+8 semitones)
        - Hue ~0.83 = Magenta (300 deg)    -> Minor Seventh (+10 semitones)
        """
        rgb = rgb_array.astype(np.float32) / 255.0
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

        cmax = np.max(rgb, axis=2)
        cmin = np.min(rgb, axis=2)
        delta = cmax - cmin

        hue = np.zeros_like(cmax)
        mask = delta > 1e-6

        r_mask = mask & (cmax == r)
        g_mask = mask & (cmax == g)
        b_mask = mask & (cmax == b)

        hue[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0
        hue[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
        hue[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
        hue = (hue / 6.0) % 1.0

        blue_anchor = 4.0 / 6.0
        blue_shifted_hue = (blue_anchor - hue) % 1.0

        sat = np.where(cmax > 1e-6, delta / cmax, 0.0)
        val = cmax

        return blue_shifted_hue, sat, val

    def _synthesize_spectral_rows(self, blue_hue, sat, val):
        """
        Synthesizes each horizontal row using 50% Overlap-Add Hann windowing
        and continuous global phase so notes sustain smoothly without choppy pulses.
        """
        height, width = blue_hue.shape
        hop_samples = int(self.sample_rate * (self.row_duration_ms / 1000.0))
        frame_samples = hop_samples * 2
        window = np.hanning(frame_samples).astype(np.float32)

        # Stereo equal-power panning weights across horizontal width
        x_norm = np.linspace(0.0, 1.0, width, dtype=np.float32)
        left_gain = np.cos(x_norm * (np.pi / 2.0))
        right_gain = np.sin(x_norm * (np.pi / 2.0))

        total_samples = (height + 1) * hop_samples
        output_stereo = np.zeros((total_samples, 2), dtype=np.float32)

        for y in range(height):
            row_hue = blue_hue[y]
            row_sat = sat[y]
            row_val = val[y]

            if np.max(row_val) < 0.01:
                continue

            # Quantize to 12-tone equal temperament semitones if enabled
            if self.quantize_semitones:
                semitones = np.round(row_hue * 12.0) % 12.0
                pixel_freqs = self.spectral_root_freq * (2.0 ** (semitones / 12.0))
            else:
                pixel_freqs = self.spectral_root_freq * (2.0 ** row_hue)

            # Use global timeline indices so overlapping frames remain phase-locked
            start_idx = y * hop_samples
            end_idx = start_idx + frame_samples
            t_global = np.arange(start_idx, end_idx, dtype=np.float32) / self.sample_rate

            phases = 2.0 * np.pi * pixel_freqs[:, None] * t_global[None, :]
            fundamental = np.sin(phases)
            harmonic_2 = 0.25 * row_sat[:, None] * np.sin(2.0 * phases)

            pixel_waves = (fundamental + harmonic_2) * row_val[:, None]

            row_left = np.sum(pixel_waves * left_gain[:, None], axis=0)
            row_right = np.sum(pixel_waves * right_gain[:, None], axis=0)
            row_stereo = np.stack([row_left, row_right], axis=-1)

            peak = np.max(np.abs(row_stereo))
            if peak > 1e-6:
                row_stereo = (row_stereo / peak) * np.mean(row_val)

            # Overlap-add with 50% Hann window (sums to constant 1.0 energy)
            output_stereo[start_idx:end_idx] += row_stereo * window[:, None]

        return output_stereo
    def _synthesize_raster_scan(self, blue_hue, sat, val):
        """
        Reads every horizontal line left-to-right as a continuous phase-locked
        FM waveform where Blue = min_freq and full spectrum = max_freq.
        """
        height, width = blue_hue.shape
        samples_per_row = int(self.sample_rate * (self.row_duration_ms / 1000.0))

        x_orig = np.linspace(0.0, 1.0, width)
        x_target = np.linspace(0.0, 1.0, samples_per_row)

        full_hue = np.zeros((height, samples_per_row), dtype=np.float32)
        full_sat = np.zeros((height, samples_per_row), dtype=np.float32)
        full_val = np.zeros((height, samples_per_row), dtype=np.float32)

        for y in range(height):
            full_hue[y] = np.interp(x_target, x_orig, blue_hue[y])
            full_sat[y] = np.interp(x_target, x_orig, sat[y])
            full_val[y] = np.interp(x_target, x_orig, val[y])

        flat_hue = full_hue.ravel()
        flat_sat = full_sat.ravel()
        flat_val = full_val.ravel()

        if self.quantize_semitones:
            total_semitones = 12.0 * np.log2(self.max_freq / self.min_freq)
            snapped_steps = np.round(flat_hue * total_semitones)
            inst_freqs = self.min_freq * (2.0 ** (snapped_steps / 12.0))
        else:
            inst_freqs = self.min_freq * ((self.max_freq / self.min_freq) ** flat_hue)

        phase = 2.0 * np.pi * np.cumsum(inst_freqs) / self.sample_rate

        waveform = np.sin(phase) + (0.4 * flat_sat * np.sin(2.0 * phase))
        waveform *= flat_val

        return waveform.astype(np.float32)

    def _get_output_path(self, base_filename):
        """
        Saves in the current directory if writable, otherwise falls back
        to Android's public Download folder for easy access in Pydroid 3.
        """
        local_path = os.path.abspath(base_filename)
        try:
            with open(local_path, "wb") as f:
                f.write(b"")
            os.remove(local_path)
            return local_path
        except OSError:
            android_dl = "/storage/emulated/0/Download"
            if os.path.exists(android_dl):
                return os.path.join(android_dl, base_filename)
            return local_path

    def generate_lossless_major_third_grid(self, filename="major_third_blue_green_grid.png", size=256, cells=8):
        """
        Generates a pure, zero-compression PNG checkerboard of Pure Blue (0, 0, 255)
        and Pure Green (0, 255, 0) for exact Major Third testing.
        """
        cell_px = size // cells
        grid = np.zeros((size, size, 3), dtype=np.uint8)

        for row in range(cells):
            for col in range(cells):
                y0, y1 = row * cell_px, (row + 1) * cell_px
                x0, x1 = col * cell_px, (col + 1) * cell_px
                if (row + col) % 2 == 0:
                    grid[y0:y1, x0:x1] = [0, 0, 255]   # Pure Blue (Root C4)
                else:
                    grid[y0:y1, x0:x1] = [0, 255, 0]   # Pure Green (Major Third E4)

        out_path = self._get_output_path(filename)
        Image.fromarray(grid, mode="RGB").save(out_path, format="PNG")
        return out_path

    def convert_image_to_audio(self, image_path, output_wav_name=None, max_width=256, max_height=256):
        """
        Loads an image, maps horizontal rows from Blue start across the spectrum,
        and exports a 16-bit PCM WAV file.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found : {image_path}")

        img = Image.open(image_path).convert("RGB")

        # Nearest-neighbor preserves sharp color edges without creating false border hues
        if img.width > max_width or img.height > max_height:
            img.thumbnail((max_width, max_height), Image.Resampling.NEAREST)

        rgb_data = np.array(img)
        blue_hue, sat, val = self._rgb_to_blue_shifted_hsv(rgb_data)

        if self.mode == "raster":
            audio = self._synthesize_raster_scan(blue_hue, sat, val)
            n_channels = 1
        else:
            audio = self._synthesize_spectral_rows(blue_hue, sat, val)
            n_channels = 2

        max_amp = np.max(np.abs(audio))
        if max_amp > 1e-6:
            audio = (audio / max_amp) * 0.89

        pcm_data = (audio * 32767.0).astype(np.int16)

        if output_wav_name is None:
            stem = os.path.splitext(os.path.basename(image_path))[0]
            output_wav_name = f"{stem}_blue_spectrum_{self.mode}.wav"

        out_path = self._get_output_path(output_wav_name)

        with wave.open(out_path, "wb") as wav_file:
            wav_file.setnchannels(n_channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(pcm_data.tobytes())

        total_frames = len(pcm_data)
        duration_sec = total_frames / self.sample_rate
        return {
            "output_path"   : out_path,
            "dimensions"    : f"{img.width}x{img.height}",
            "mode"          : self.mode,
            "channels"      : n_channels,
            "duration_sec"  : round(duration_sec, 2),
            "sample_rate"   : self.sample_rate
        }

def select_and_process_image():
    """
    Displays a numbered list of image files in the current directory,
    plus option [0] to generate a pure lossless Major Third test grid.
    """
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    images = sorted([f for f in os.listdir(".") if f.lower().endswith(valid_exts)])

    print("Available Options :")
    print("-" * 48)
    print("  [0] Generate & Convert Pure Major Third PNG")
    for idx, filename in enumerate(images, start=1):
        print(f"  [{idx}] {filename}")
    print("-" * 48)

    while True:
        choice = input(f"Enter option (0-{len(images)}) or 'q' to quit : ").strip()
        if choice.lower() == "q":
            print("Cancelled.")
            return
        if choice == "0":
            helper = BlueSpectrumSonifier()
            target_image = helper.generate_lossless_major_third_grid()
            print(f"\nGenerated lossless grid : {target_image}")
            break
        if choice.isdigit():
            selected_idx = int(choice)
            if 1 <= selected_idx <= len(images):
                target_image = images[selected_idx - 1]
                break
        print(f"Invalid selection. Please enter a number between 0 and {len(images)}.")

    print(f"Processing image        : {target_image}")

    # 1. Generate Smooth Color-Locked Spectral Chord WAV (C4 root = Pure Blue)
    spectral_engine = BlueSpectrumSonifier(
        spectral_root_freq=261.63,  # C4
        row_duration_ms=45,
        quantize_semitones=True,
        mode="spectral"
    )
    res_spec = spectral_engine.convert_image_to_audio(target_image)
    print(f"Saved Spectral WAV      : {res_spec['output_path']} ({res_spec['duration_sec']}s)")

    # 2. Generate Raster Continuous-Scan WAV (A2 root = Pure Blue)
    raster_engine = BlueSpectrumSonifier(
        min_freq=110.00,            # A2
        max_freq=1760.00,           # A6
        row_duration_ms=35,
        quantize_semitones=True,
        mode="raster"
    )
    res_rast = raster_engine.convert_image_to_audio(target_image)
    print(f"Saved Raster WAV        : {res_rast['output_path']} ({res_rast['duration_sec']}s)")

if __name__ == "__main__":
    select_and_process_image()
