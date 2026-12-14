import cmath
import math
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import wave
from PIL import Image, ImageDraw, ImageFont


class UltraHDVideoAudioVisualizer:
    """
    4K Ultra-HD (3840x2160) Acoustic Telemetry & Spectral Visualizer with 2x
    Supersampled Anti-Aliasing (SSAA), 8192-point Blackman-Harris FFT,
    logarithmic dBFS frequency scaling (20 Hz - 20 kHz), top-5 spectral peak
    callouts, and sub-bin parabolic pitch tracking.
    Compatible with Pydroid 3 (Android) and Windows 11.
    """

    def __init__(self, target_width=3840, target_height=2160, fft_size=8192, ssaa_factor=2):
        self.target_width = target_width
        self.target_height = target_height
        self.ssaa = ssaa_factor
        self.width = target_width * ssaa_factor
        self.height = target_height * ssaa_factor
        self.fft_size = fft_size

        # High-contrast studio palette (Blue / Cyan / Emerald / Gold)
        self.bg_color = (8, 11, 19)
        self.panel_bg = (13, 18, 30)
        self.header_bg = (18, 28, 48)
        self.border_color = (0, 150, 255)
        self.grid_major = (34, 50, 80)
        self.grid_minor = (20, 30, 50)

        self.wave_peak_color = (0, 140, 255)      # Deep Electric Blue
        self.wave_rms_color = (0, 235, 255)       # Bright Cyan RMS core
        self.fft_fill_color = (0, 90, 60)         # Subtle Emerald under-fill
        self.fft_line_color = (0, 255, 145)       # Neon Emerald line
        self.pitch_color = (255, 225, 0)          # Pure Gold F0 & Peak markers
        self.text_primary = (242, 248, 255)
        self.text_secondary = (160, 195, 230)
        self.text_accent = (0, 220, 255)

    def _find_ffmpeg(self):
        """Locates FFmpeg executable on Windows 11 or Android Pydroid 3."""
        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path:
            return ffmpeg_path

        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass

        common_paths = [
            "/data/data/ru.iiec.pydroid3/files/bin/ffmpeg",
            "/data/data/ru.iiec.pydroid3/files/aarch64-linux-android/bin/ffmpeg",
            "C:\\ffmpeg\\bin\\ffmpeg.exe",
        ]
        for path in common_paths:
            if os.path.isfile(path):
                return path

        raise FileNotFoundError(
            "FFmpeg not found. Install 'imageio-ffmpeg' via Pip in Pydroid 3 or Windows."
        )

    def _extract_audio_to_wav(self, mp4_path):
        """Extracts lossless 48 kHz 16-bit PCM WAV audio via FFmpeg."""
        ffmpeg_exe = self._find_ffmpeg()
        temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_wav_path = temp_wav.name
        temp_wav.close()

        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", mp4_path,
            "-vn",
            "-ac", "1",
            "-ar", "48000",
            "-acodec", "pcm_s16le",
            temp_wav_path
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode != 0 or not os.path.exists(temp_wav_path):
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
            raise RuntimeError(f"FFmpeg audio extraction failed:\n{result.stderr}")

        return temp_wav_path

    def _read_wav_samples(self, wav_path):
        """Reads 16-bit PCM WAV samples into normalized floating-point values."""
        with wave.open(wav_path, "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_bytes = wf.readframes(n_frames)

        total_samples = len(raw_bytes) // 2
        ints = struct.unpack(f"<{total_samples}h", raw_bytes)
        samples = [val / 32768.0 for val in ints]
        return samples, sample_rate
    def _fft_radix2(self, x):
        """Iterative in-place Cooley-Tukey Radix-2 FFT for high speed & precision."""
        n = len(x)
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                x[i], x[j] = x[j], x[i]

        length = 2
        while length <= n:
            angle = -2.0 * math.pi / length
            wlen = complex(math.cos(angle), math.sin(angle))
            for i in range(0, n, length):
                w = 1.0 + 0.0j
                half = length >> 1
                for k in range(half):
                    u = x[i + k]
                    v = x[i + k + half] * w
                    x[i + k] = u + v
                    x[i + k + half] = u - v
                    w *= wlen
            length <<= 1
        return x

    def _compute_spectrum_db(self, segment, sample_rate):
        """
        Applies a 4-term Blackman-Harris window (92 dB sidelobe suppression)
        and computes calibrated dBFS magnitude spectrum.
        """
        n = self.fft_size
        if len(segment) < n:
            padded = list(segment) + [0.0] * (n - len(segment))
        else:
            padded = list(segment[:n])

        # 4-term Blackman-Harris coefficients
        a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
        coherent_gain = a0
        denom = n - 1

        complex_buf = [
            complex(
                padded[i] * (
                    a0
                    - a1 * math.cos(2.0 * math.pi * i / denom)
                    + a2 * math.cos(4.0 * math.pi * i / denom)
                    - a3 * math.cos(6.0 * math.pi * i / denom)
                ),
                0.0
            )
            for i in range(n)
        ]

        spectrum = self._fft_radix2(complex_buf)
        half_n = n // 2
        bin_width = sample_rate / n

        freqs = [k * bin_width for k in range(half_n)]
        linear_mags = [
            (2.0 * abs(spectrum[k])) / (n * coherent_gain)
            for k in range(half_n)
        ]
        db_mags = [20.0 * math.log10(max(m, 1e-6)) for m in linear_mags]
        return freqs, linear_mags, db_mags

    def _find_top_spectral_peaks(self, fft_freqs, fft_db, num_peaks=5, min_db_thresh=-80.0):
        """
        Finds the top local maxima in the 20 Hz - 20 kHz spectrum with minimum
        logarithmic spacing so callout labels remain clean and non-overlapping.
        """
        candidates = []
        for i in range(2, len(fft_db) - 2):
            f = fft_freqs[i]
            if f < 20.0 or f > 20000.0:
                continue
            db_val = fft_db[i]
            if db_val < min_db_thresh:
                continue
            if (
                db_val > fft_db[i - 1]
                and db_val >= fft_db[i + 1]
                and db_val > fft_db[i - 2]
                and db_val > fft_db[i + 2]
            ):
                candidates.append((db_val, f))

        candidates.sort(key=lambda item: item[0], reverse=True)

        selected = []
        min_log_sep = 0.16  # Enforces visual separation on logarithmic X-axis
        for db_val, f in candidates:
            log_f = math.log10(f)
            if all(abs(log_f - math.log10(sel_f)) >= min_log_sep for sel_f, _ in selected):
                selected.append((f, db_val))
                if len(selected) >= num_peaks:
                    break

        selected.sort(key=lambda item: item[0])
        return selected

    def _detect_base_frequency_precise(self, segment, sample_rate):
        """
        Sub-bin accurate fundamental frequency (F0) detector using Harmonic
        Product Spectrum (HPS) + quadratic parabolic peak interpolation.
        """
        rms = math.sqrt(sum(s * s for s in segment) / max(1, len(segment)))
        if rms < 0.004:
            return 0.0

        _, mags, _ = self._compute_spectrum_db(segment, sample_rate)
        half_n = len(mags)
        bin_width = sample_rate / self.fft_size

        min_bin = max(2, int(45.0 / bin_width))
        max_bin = min(half_n // 5, int(2200.0 / bin_width))

        hps_arr = [0.0] * max_bin
        best_bin = 0
        max_hps = -1.0

        for k in range(min_bin, max_bin):
            val = mags[k] * mags[2 * k] * mags[3 * k] * mags[4 * k]
            hps_arr[k] = val
            if val > max_hps:
                max_hps = val
                best_bin = k

        if best_bin <= min_bin or best_bin >= max_bin - 1 or max_hps <= 0:
            return best_bin * bin_width

        # Parabolic interpolation around best_bin for sub-Hz resolution
        y0 = math.log(max(hps_arr[best_bin - 1], 1e-30))
        y1 = math.log(max(hps_arr[best_bin], 1e-30))
        y2 = math.log(max(hps_arr[best_bin + 1], 1e-30))
        denom = (y0 - 2.0 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))

        return (best_bin + delta) * bin_width

    def _freq_to_note_cents(self, freq):
        """Converts Hz to musical note name + exact cents deviation."""
        if freq < 20.0:
            return "Silence"
        note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        exact_midi = 69.0 + 12.0 * math.log2(freq / 440.0)
        midi_num = round(exact_midi)
        cents = int(round((exact_midi - midi_num) * 100))
        note = note_names[midi_num % 12]
        octave = (midi_num // 12) - 1
        sign = "+" if cents >= 0 else ""
        return f"{note}{octave} ({sign}{cents}c)"

    def _load_font(self, base_size):
        """Loads crisp fonts scaled by the SSAA multiplier."""
        scaled_size = int(base_size * self.ssaa)
        candidates = [
            "consolab.ttf",
            "consola.ttf",
            "arialbd.ttf",
            "arial.ttf",
            "/system/fonts/DroidSansMono.ttf",
            "/system/fonts/Roboto-Bold.ttf",
            "/system/fonts/Roboto-Regular.ttf",
        ]
        for path in candidates:
            try:
                return ImageFont.truetype(path, scaled_size)
            except IOError:
                continue
        return ImageFont.load_default()

    def _draw_panel(self, draw, x0, y0, x1, y1, title, font_title, v_divs=10, h_divs=6):
        """Draws a high-precision symmetrical panel with major/minor grids."""
        s = self.ssaa
        header_h = 48 * s
        draw.rectangle([x0, y0, x1, y1], fill=self.panel_bg, outline=self.border_color, width=3 * s)

        plot_top = y0 + header_h
        for c in range(1, v_divs):
            gx = x0 + int((x1 - x0) * (c / v_divs))
            color = self.grid_major if c % 2 == 0 else self.grid_minor
            draw.line([(gx, plot_top), (gx, y1)], fill=color, width=1 * s)

        for r in range(1, h_divs):
            gy = plot_top + int((y1 - plot_top) * (r / h_divs))
            color = self.grid_major if r == h_divs // 2 else self.grid_minor
            draw.line([(x0, gy), (x1, gy)], fill=color, width=1 * s)

        draw.rectangle([x0, y0, x1, plot_top], fill=self.header_bg, outline=self.border_color, width=3 * s)
        bbox = draw.textbbox((0, 0), title, font=font_title)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((x0 + x1 - tw) // 2, y0 + (header_h - th) // 2 - 2 * s), title, fill=self.text_primary, font=font_title)
        return plot_top
    def generate_visualization(self, mp4_path, output_image_path=None):
        """Executes high-precision DSP extraction and renders the 4K SSAA PNG."""
        if not os.path.isfile(mp4_path):
            raise FileNotFoundError(f"Video file not found : {mp4_path}")

        if output_image_path is None:
            base_name = os.path.splitext(os.path.basename(mp4_path))[0]
            output_dir = os.path.dirname(os.path.abspath(mp4_path))
            output_image_path = os.path.join(output_dir, f"{base_name}_4K_audio_analysis.png")

        print("Step 1/4 : Extracting 48 kHz lossless PCM stream from MP4...")
        wav_path = self._extract_audio_to_wav(mp4_path)

        try:
            samples, sample_rate = self._read_wav_samples(wav_path)
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        total_samples = len(samples)
        if total_samples == 0:
            raise ValueError("No audio samples were found in the MP4 file.")

        duration_sec = total_samples / sample_rate

        print("Step 2/4 : Computing global acoustic & spectral telemetry...")
        peak_amp = max(abs(s) for s in samples)
        rms_amp = math.sqrt(sum(s * s for s in samples) / total_samples)
        peak_db = 20.0 * math.log10(max(peak_amp, 1e-9))
        rms_db = 20.0 * math.log10(max(rms_amp, 1e-9))
        crest_factor = peak_amp / max(rms_amp, 1e-9)
        crest_db = peak_db - rms_db

        zero_crossings = sum(
            1 for i in range(1, total_samples)
            if (samples[i - 1] >= 0 and samples[i] < 0) or (samples[i - 1] < 0 and samples[i] >= 0)
        )
        zcr_hz = (zero_crossings / 2.0) / max(duration_sec, 1e-9)

        # Peak-energy 8192-point Blackman-Harris FFT
        peak_idx = max(range(total_samples), key=lambda i: abs(samples[i]))
        start_fft = max(0, min(total_samples - self.fft_size, peak_idx - self.fft_size // 2))
        fft_freqs, fft_lin, fft_db = self._compute_spectrum_db(
            samples[start_fft:start_fft + self.fft_size], sample_rate
        )

        # Top 5 Loudest Spectral Peaks
        top_peaks = self._find_top_spectral_peaks(fft_freqs, fft_db, num_peaks=5)

        # Spectral Centroid & 85% Spectral Rolloff
        valid_spec = [(f, m) for f, m in zip(fft_freqs, fft_lin) if 20.0 <= f <= 20000.0]
        mag_sum = sum(m for _, m in valid_spec) + 1e-12
        spectral_centroid = sum(f * m for f, m in valid_spec) / mag_sum

        cumulative_energy = 0.0
        total_energy = sum(m * m for _, m in valid_spec) + 1e-12
        spectral_rolloff = 0.0
        for f, m in valid_spec:
            cumulative_energy += m * m
            if cumulative_energy >= 0.85 * total_energy:
                spectral_rolloff = f
                break

        dom_idx = max(range(2, len(fft_lin)), key=lambda i: fft_lin[i])
        dominant_freq = fft_freqs[dom_idx]
        dominant_db = fft_db[dom_idx]
        dominant_note = self._freq_to_note_cents(dominant_freq)

        print("Step 3/4 : Tracking sub-bin base frequency (F0) across 128 time slices...")
        num_slices = 128
        slice_len = max(self.fft_size, total_samples // num_slices)
        timeline_freqs = []
        for i in range(num_slices):
            s_start = int((i / num_slices) * max(1, total_samples - slice_len))
            seg = samples[s_start:s_start + self.fft_size]
            f0 = self._detect_base_frequency_precise(seg, sample_rate)
            timeline_freqs.append(f0)

        active_f0s = [f for f in timeline_freqs if f > 0]
        avg_base_freq = sum(active_f0s) / len(active_f0s) if active_f0s else 0.0
        min_base_freq = min(active_f0s) if active_f0s else 0.0
        max_base_freq = max(active_f0s) if active_f0s else 0.0

        print("Step 4/4 : Rendering 8K supersampled canvas and downsampling to 4K Ultra-HD...")
        s = self.ssaa
        img = Image.new("RGB", (self.width, self.height), self.bg_color)
        draw = ImageDraw.Draw(img)

        font_banner = self._load_font(34)
        font_title = self._load_font(23)
        font_body = self._load_font(21)
        font_axis = self._load_font(16)
        font_badge = self._load_font(15)

        margin = 60 * s
        inner_w = self.width - (2 * margin)
        pad_x = 30 * s
        plot_w = inner_w - (2 * pad_x)

        # Top Symmetrical Header Banner
        banner_y0, banner_y1 = 35 * s, 105 * s
        draw.rectangle([margin, banner_y0, self.width - margin, banner_y1], fill=self.header_bg, outline=self.border_color, width=3 * s)
        banner_text = f"ULTRA-HD ACOUSTIC TELEMETRY & SPECTRAL DIAGNOSTIC  :  {os.path.basename(mp4_path)}"
        b_box = draw.textbbox((0, 0), banner_text, font=font_banner)
        draw.text(((self.width - (b_box[2] - b_box[0])) // 2, banner_y0 + 16 * s), banner_text, fill=self.text_primary, font=font_banner)

        # =====================================================================
        # PANEL 1 : HIGH-DENSITY DUAL-ENVELOPE SINE WAVEFORM (PEAK + RMS)
        # =====================================================================
        w_y0, w_y1 = 130 * s, 620 * s
        w_plot_top = self._draw_panel(
            draw, margin, w_y0, self.width - margin, w_y1,
            "TIME-DOMAIN SINE WAVEFORM  (PEAK AMPLITUDE ENVELOPE & RMS ENERGY CORE)",
            font_title, v_divs=12, h_divs=6
        )

        wave_mid_y = (w_plot_top + w_y1) // 2
        wave_half_h = ((w_y1 - w_plot_top) // 2) - (22 * s)
        draw.line([(margin, wave_mid_y), (self.width - margin, wave_mid_y)], fill=self.border_color, width=2 * s)

        step = max(1, total_samples // plot_w)
        for px in range(plot_w):
            idx_start = px * step
            idx_end = min(total_samples, idx_start + step)
            if idx_start >= total_samples:
                break
            chunk = samples[idx_start:idx_end]
            c_min = min(chunk)
            c_max = max(chunk)
            c_rms = math.sqrt(sum(v * v for v in chunk) / len(chunk))

            x_pos = margin + pad_x + px
            # Outer Peak Envelope
            y_top = wave_mid_y - int(c_max * wave_half_h)
            y_bot = wave_mid_y - int(c_min * wave_half_h)
            draw.line([(x_pos, y_top), (x_pos, y_bot)], fill=self.wave_peak_color, width=1)

            # Inner Symmetrical RMS Core
            rms_px = int(c_rms * wave_half_h)
            if rms_px > 0:
                draw.line([(x_pos, wave_mid_y - rms_px), (x_pos, wave_mid_y + rms_px)], fill=self.wave_rms_color, width=1)

        # Time axis labels on Waveform
        for t_idx in range(13):
            tx = margin + pad_x + int((t_idx / 12) * plot_w)
            t_val = (t_idx / 12) * duration_sec
            draw.text((tx - 20 * s, w_y1 - 24 * s), f"{t_val:.1f}s", fill=self.text_secondary, font=font_axis)
        # =====================================================================
        # PANEL 2 : LOGARITHMIC 8192-PT BLACKMAN-HARRIS FFT SPECTRUM (dBFS)
        # =====================================================================
        f_y0, f_y1 = 645 * s, 1155 * s
        f_plot_top = self._draw_panel(
            draw, margin, f_y0, self.width - margin, f_y1,
            "LOGARITHMIC FFT MAGNITUDE SPECTRUM  (20 Hz - 20,000 Hz  |  TOP 5 PEAKS LABELED  |  dBFS)",
            font_title, v_divs=10, h_divs=6
        )

        min_hz, max_hz = 20.0, 20000.0
        log_min, log_max = math.log10(min_hz), math.log10(max_hz)
        min_db, max_db = -96.0, 0.0

        fft_base_y = f_y1 - (34 * s)
        fft_avail_h = fft_base_y - (f_plot_top + 48 * s)
        bin_width = sample_rate / self.fft_size

        fft_points = []
        for px in range(plot_w):
            frac = px / max(1, plot_w - 1)
            hz = 10.0 ** (log_min + frac * (log_max - log_min))
            exact_bin = hz / bin_width
            b0 = min(len(fft_db) - 2, max(0, int(exact_bin)))
            alpha = exact_bin - b0
            interp_db = fft_db[b0] * (1.0 - alpha) + fft_db[b0 + 1] * alpha

            clamped_db = max(min_db, min(max_db, interp_db))
            norm_db = (clamped_db - min_db) / (max_db - min_db)
            py = fft_base_y - int(norm_db * fft_avail_h)
            x_pos = margin + pad_x + px
            fft_points.append((x_pos, py))

        # Filled polygon under FFT curve + crisp anti-aliased line
        if len(fft_points) > 1:
            poly_pts = [(fft_points[0][0], fft_base_y)] + fft_points + [(fft_points[-1][0], fft_base_y)]
            draw.polygon(poly_pts, fill=self.fft_fill_color)
            draw.line(fft_points, fill=self.fft_line_color, width=3 * s)

        # Logarithmic Hz grid labels
        freq_ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
        for hz_tick in freq_ticks:
            fx = margin + pad_x + int(((math.log10(hz_tick) - log_min) / (log_max - log_min)) * plot_w)
            draw.line([(fx, f_plot_top), (fx, fft_base_y)], fill=self.grid_major, width=1 * s)
            label = f"{hz_tick // 1000}kHz" if hz_tick >= 1000 else f"{hz_tick}Hz"
            draw.text((fx - 22 * s, f_y1 - 26 * s), label, fill=self.text_secondary, font=font_axis)

        # dBFS Y-axis labels
        for db_tick in [0, -24, -48, -72, -96]:
            dy = fft_base_y - int(((db_tick - min_db) / (max_db - min_db)) * fft_avail_h)
            draw.text((margin + 6 * s, dy - 10 * s), f"{db_tick}dB", fill=self.text_secondary, font=font_axis)

        # Top 5 Peak-Hold Callout Badges
        for p_hz, p_db in top_peaks:
            px = margin + pad_x + int(((math.log10(p_hz) - log_min) / (log_max - log_min)) * plot_w)
            clamped_db = max(min_db, min(max_db, p_db))
            norm_db = (clamped_db - min_db) / (max_db - min_db)
            py = fft_base_y - int(norm_db * fft_avail_h)

            r = 6 * s
            draw.ellipse([px - r, py - r, px + r, py + r], fill=self.pitch_color, outline=self.text_primary, width=2 * s)

            hz_label = f"{p_hz / 1000.0:.2f}kHz" if p_hz >= 1000.0 else f"{p_hz:.1f}Hz"
            badge_txt = f"{hz_label} | {p_db:.1f}dB"
            tb = draw.textbbox((0, 0), badge_txt, font=font_badge)
            bw = (tb[2] - tb[0]) + 14 * s
            bh = (tb[3] - tb[1]) + 8 * s

            bx = max(margin + pad_x, min(self.width - margin - pad_x - bw, px - bw // 2))
            by = max(f_plot_top + 6 * s, py - bh - 12 * s)

            draw.line([(px, py - r), (px, by + bh)], fill=self.pitch_color, width=2 * s)
            draw.rectangle([bx, by, bx + bw, by + bh], fill=(12, 18, 32), outline=self.pitch_color, width=2 * s)
            draw.text((bx + 7 * s, by + 3 * s), badge_txt, fill=self.pitch_color, font=font_badge)

        # =====================================================================
        # PANEL 3 : SUB-BIN BASE FREQUENCY (F0) TIMELINE ACROSS DURATION
        # =====================================================================
        p_y0, p_y1 = 1180 * s, 1690 * s
        p_plot_top = self._draw_panel(
            draw, margin, p_y0, self.width - margin, p_y1,
            "FUNDAMENTAL BASE FREQUENCY (F0) PROGRESSION ACROSS PASSING DURATION",
            font_title, v_divs=12, h_divs=6
        )

        p_base_y = p_y1 - (34 * s)
        p_avail_h = p_base_y - (p_plot_top + 28 * s)
        max_f0_display = max(400.0, max_base_freq * 1.18)

        pitch_points = []
        for i, f0 in enumerate(timeline_freqs):
            px = margin + pad_x + int((i / max(1, num_slices - 1)) * plot_w)
            py = p_base_y - int((min(f0, max_f0_display) / max_f0_display) * p_avail_h)
            pitch_points.append((px, py))

        if len(pitch_points) > 1:
            draw.line(pitch_points, fill=self.pitch_color, width=4 * s)

        # 12 timestamped F0 callout nodes across passing duration
        num_callouts = 12
        for m_idx in range(num_callouts):
            slice_i = int((m_idx / (num_callouts - 1)) * (num_slices - 1))
            t_sec = (slice_i / max(1, num_slices - 1)) * duration_sec
            f_val = timeline_freqs[slice_i]
            mx, my = pitch_points[slice_i]

            r = 6 * s
            draw.ellipse([mx - r, my - r, mx + r, my + r], fill=self.wave_rms_color, outline=self.text_primary, width=2 * s)
            hz_str = f"{f_val:.1f}Hz" if f_val > 0 else "0Hz"
            draw.text((mx - 28 * s, max(p_plot_top + 6 * s, my - 28 * s)), hz_str, fill=self.pitch_color, font=font_axis)
            draw.text((mx - 20 * s, p_y1 - 26 * s), f"{t_sec:.1f}s", fill=self.text_secondary, font=font_axis)

        # =====================================================================
        # PANEL 4 : SYMMETRICAL 3-COLUMN ACOUSTIC TELEMETRY SUMMARY
        # =====================================================================
        s_y0, s_y1 = 1715 * s, 2110 * s
        s_plot_top = self._draw_panel(
            draw, margin, s_y0, self.width - margin, s_y1,
            "MASTER ACOUSTIC SPECIFICATIONS & SPECTRAL TELEMETRY",
            font_title, v_divs=3, h_divs=5
        )

        col_w = inner_w // 3
        for col_idx in (1, 2):
            cx = margin + col_idx * col_w
            draw.line([(cx, s_plot_top), (cx, s_y1)], fill=self.border_color, width=3 * s)

        col_1_metrics = [
            f"Total Duration       : {duration_sec:.3f} sec",
            f"Audio Sample Rate    : {sample_rate:,} Hz (Mono PCM)",
            f"Total PCM Samples    : {total_samples:,}",
            f"FFT Resolution       : {self.fft_size} pts ({bin_width:.2f} Hz/bin)",
            f"Window Function      : 4-Term Blackman-Harris",
        ]

        col_2_metrics = [
            f"Peak Amplitude       : {peak_db:.2f} dBFS ({peak_amp:.4f})",
            f"RMS Energy Level     : {rms_db:.2f} dBFS ({rms_amp:.4f})",
            f"Dynamic Crest Factor : {crest_factor:.2f} ({crest_db:.2f} dB)",
            f"Zero-Crossing Rate   : {zcr_hz:.2f} Hz",
            f"Spectral Rolloff 85% : {spectral_rolloff:.2f} Hz",
        ]

        col_3_metrics = [
            f"Dominant FFT Peak    : {dominant_freq:.2f} Hz ({dominant_db:.1f} dB)",
            f"Dominant Pitch Note  : {dominant_note}",
            f"Mean Base Freq (F0)  : {avg_base_freq:.2f} Hz",
            f"Mean Base Note       : {self._freq_to_note_cents(avg_base_freq)}",
            f"F0 Pitch Range       : {min_base_freq:.1f} Hz - {max_base_freq:.1f} Hz",
        ]

        columns = [col_1_metrics, col_2_metrics, col_3_metrics]
        for c_idx, metrics in enumerate(columns):
            base_x = margin + c_idx * col_w + (28 * s)
            for r_idx, text_line in enumerate(metrics):
                base_y = s_plot_top + (22 * s) + r_idx * (62 * s)
                draw.text((base_x, base_y), text_line, fill=self.text_primary, font=font_body)

        # Downsample 8K canvas -> 4K Ultra-HD using Lanczos resampling
        final_img = img.resize((self.target_width, self.target_height), resample=Image.Resampling.LANCZOS)
        final_img.save(output_image_path, format="PNG", optimize=True)
        print(f"4K Ultra-HD visualization saved successfully : {output_image_path}")
        return output_image_path


if __name__ == "__main__":
    print("=== 4K Ultra-HD MP4 Audio Waveform & Spectral Visualizer ===")
    print(f"Detected OS : {platform.system()}")
    if platform.system() == "Linux":
        print("Android Pydroid 3 Tip : Example path -> /storage/emulated/0/Download/video.mp4")
    else:
        print("Windows 11 Tip : Example path -> C:\\Users\\YourName\\Videos\\video.mp4")

    video_input = input("\nEnter full path to the MP4 file : ").strip().strip('"').strip("'")
    custom_out = input("Enter output PNG path (or press Enter for default) : ").strip().strip('"').strip("'")

    visualizer = UltraHDVideoAudioVisualizer(
        target_width=3840,
        target_height=2160,
        fft_size=8192,
        ssaa_factor=2
    )
    visualizer.generate_visualization(
        mp4_path=video_input,
        output_image_path=custom_out if custom_out else None
    )
