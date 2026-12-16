import csv
import math
import os
import shutil
import struct
import subprocess
import tempfile
import wave

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class AudioWindowExtractor:
    """
    Extracts a 2048-sample (2^11) window at 44,100 Hz from any WAV or MP3 file
    at a specified start/seek timestamp (with optional automatic leading-silence
    skipping), writes the audio slice and sample data to disk, and computes
    comprehensive pitch, harmonic, psychoacoustic, and signal-integrity metrics.
    Compatible with Pydroid 3 and Windows 11.
    """

    TARGET_RATE = 44100
    WINDOW_SIZE = 2048  # 2^11 samples (~46.44 ms at 44,100 Hz)
    NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    INTERVAL_NAMES = {
        0: "Unison / Octave",
        1: "Minor 2nd",
        2: "Major 2nd",
        3: "Minor 3rd",
        4: "Major 3rd",
        5: "Perfect 4th",
        6: "Tritone",
        7: "Perfect 5th",
        8: "Minor 6th",
        9: "Major 6th",
        10: "Minor 7th",
        11: "Major 7th",
    }

    def __init__(self, filepath: str, output_dir: str = None):
        self.filepath = os.path.abspath(filepath)
        if not os.path.isfile(self.filepath):
            raise FileNotFoundError(f"Audio file not found: {self.filepath}")

        base_dir = output_dir if output_dir else os.path.dirname(self.filepath)
        self.output_dir = os.path.abspath(base_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.base_name = os.path.splitext(os.path.basename(self.filepath))[0]

    def _load_normalized_mono_44100(self) -> list:
        """
        Loads WAV natively or decodes MP3/other formats via FFmpeg into a
        mono 44,100 Hz float list in the range [-1.0, 1.0].
        """
        ext = os.path.splitext(self.filepath)[1].lower()
        temp_wav = None

        try:
            if ext == ".wav":
                try:
                    with wave.open(self.filepath, "rb") as wf:
                        if wf.getframerate() == self.TARGET_RATE and wf.getsampwidth() == 2 and wf.getcomptype() == "NONE":
                            return self._read_wav_pcm16(wf)
                except wave.Error:
                    pass

            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise RuntimeError(
                    "FFmpeg is required to decode MP3s or resample non-44.1kHz WAVs.\n"
                    "Windows 11 : run 'winget install Gyan.FFmpeg'\n"
                    "Pydroid 3  : install ffmpeg via Terminal or use a 44.1kHz 16-bit WAV file."
                )

            fd, temp_wav = tempfile.mkstemp(suffix=".wav")
            os.close(fd)

            cmd = [
                ffmpeg_bin,
                "-y",
                "-i", self.filepath,
                "-ar", str(self.TARGET_RATE),
                "-ac", "1",
                "-sample_fmt", "s16",
                temp_wav,
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

            with wave.open(temp_wav, "rb") as wf:
                return self._read_wav_pcm16(wf)

        finally:
            if temp_wav and os.path.exists(temp_wav):
                os.remove(temp_wav)

    def _read_wav_pcm16(self, wf: wave.Wave_read) -> list:
        """Reads 16-bit PCM frames and averages channels to mono float [-1.0, 1.0]."""
        channels = wf.getnchannels()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

        if HAS_NUMPY:
            data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float64) / 32768.0
            if channels > 1:
                data = data.reshape(-1, channels).mean(axis=1)
            return data.tolist()

        total_ints = n_frames * channels
        ints = struct.unpack(f"<{total_ints}h", raw_bytes)
        if channels == 1:
            return [x / 32768.0 for x in ints]

        mono = []
        for i in range(0, total_ints, channels):
            mono.append(sum(ints[i:i + channels]) / (channels * 32768.0))
        return mono
    def _find_first_audible_index(self, samples: list, start_idx: int, threshold_db: float = -50.0) -> int:
        """
        Scans forward from `start_idx` to locate the first sample whose magnitude
        reaches `threshold_db` (default -50.0 dBFS, ~0.00316 amplitude), skipping
        leading digital zeros and MP3 encoder fade-in padding.
        """
        linear_thresh = 10.0 ** (threshold_db / 20.0)
        for idx in range(start_idx, len(samples)):
            if abs(samples[idx]) >= linear_thresh:
                return idx
        return start_idx

    def _freq_to_note(self, freq: float) -> tuple:
        """Converts frequency in Hz to (Note Name, MIDI Number, Cents Offset)."""
        if freq <= 0.0:
            return ("N/A", 0, 0.0)
        midi_float = 69.0 + 12.0 * math.log2(freq / 440.0)
        midi_round = int(round(midi_float))
        cents = (midi_float - midi_round) * 100.0
        note_name = self.NOTE_NAMES[midi_round % 12]
        octave = (midi_round // 12) - 1
        return (f"{note_name}{octave}", midi_round, cents)

    def _a_weighting_db(self, freq: float) -> float:
        """Computes standard IEC 61672 A-weighting offset in dB at frequency f (Hz)."""
        if freq <= 0.0:
            return -120.0
        f2 = freq * freq
        num = (12194.0 ** 2) * (f2 ** 2)
        den = (
            (f2 + 20.6 ** 2)
            * math.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
            * (f2 + 12194.0 ** 2)
        )
        if den <= 0.0:
            return -120.0
        ra = num / den
        return 20.0 * math.log10(max(ra, 1e-12)) + 2.00

    def _compute_spectrum(self, centered: list) -> tuple:
        """
        Computes Hann-windowed magnitude spectrum (freqs, magnitudes).
        Uses NumPy rfft when available and falls back to pure-Python DFT.
        """
        n = len(centered)
        if HAS_NUMPY:
            hann = np.hanning(n)
            windowed = np.array(centered, dtype=np.float64) * hann
            mag = np.abs(np.fft.rfft(windowed))
            freqs = np.fft.rfftfreq(n, d=1.0 / self.TARGET_RATE)
            return freqs[1:].tolist(), mag[1:].tolist()

        # Pure-Python fallback for environments without NumPy
        half_n = n // 2
        hann = [0.5 * (1.0 - math.cos((2.0 * math.pi * i) / (n - 1))) for i in range(n)]
        windowed = [centered[i] * hann[i] for i in range(n)]
        freqs = []
        mags = []
        two_pi_over_n = (2.0 * math.pi) / n
        for k in range(1, half_n + 1):
            re = 0.0
            im = 0.0
            angle_step = two_pi_over_n * k
            for idx in range(n):
                ang = angle_step * idx
                re += windowed[idx] * math.cos(ang)
                im -= windowed[idx] * math.sin(ang)
            freqs.append((k * self.TARGET_RATE) / n)
            mags.append(math.hypot(re, im))
        return freqs, mags
    def _analyze_window(self, samples: list) -> dict:
        """
        Computes comprehensive loudness, pitch, harmonic, chordal, psychoacoustic,
        and temporal envelope metrics for the 2,048-sample buffer.
        """
        n = len(samples)

        # 1. Signal Integrity: DC Offset, Clipping & True-Peak
        dc_offset = sum(samples) / n if n > 0 else 0.0
        centered = [s - dc_offset for s in samples]
        peak = max(abs(s) for s in samples) if samples else 0.0
        clipped_samples = sum(1 for s in samples if abs(s) >= 0.999)

        # 2. Loudness & Dynamics (Unweighted dBFS + Crest Factor)
        rms = math.sqrt(sum(s * s for s in centered) / n) if n > 0 else 0.0
        dbfs_rms = 20.0 * math.log10(rms) if rms > 1e-12 else -120.0
        dbfs_peak = 20.0 * math.log10(peak) if peak > 1e-12 else -120.0
        crest_factor_db = dbfs_peak - dbfs_rms

        # Zero-Crossing Rate
        zero_crossings = sum(
            1 for i in range(1, n)
            if (centered[i - 1] >= 0.0 and centered[i] < 0.0) or (centered[i - 1] < 0.0 and centered[i] >= 0.0)
        )
        zcr_ratio = zero_crossings / n

        # 3. Temporal Envelope: 4 Sub-Frames of 512 Samples (~11.61 ms each)
        q_size = n // 4
        quadrant_db = []
        for q in range(4):
            seg = centered[q * q_size:(q + 1) * q_size]
            q_rms = math.sqrt(sum(x * x for x in seg) / len(seg)) if seg else 0.0
            quadrant_db.append(20.0 * math.log10(q_rms) if q_rms > 1e-12 else -120.0)

        env_delta = quadrant_db[3] - quadrant_db[0]
        if env_delta > 3.0:
            envelope_trend = f"Rising / Attack (+{env_delta:.1f} dB across window)"
        elif env_delta < -3.0:
            envelope_trend = f"Decaying / Release ({env_delta:.1f} dB across window)"
        else:
            envelope_trend = f"Steady / Sustain ({env_delta:+.1f} dB across window)"

        # 4. Fundamental Pitch & Periodicity via Normalized Autocorrelation (40 Hz to 2000 Hz)
        min_lag = int(self.TARGET_RATE / 2000.0)
        max_lag = min(int(self.TARGET_RATE / 40.0), n // 2)
        energy = sum(c * c for c in centered)

        best_lag = 0
        max_periodicity = 0.0
        r_vals = {}

        if energy > 1e-12:
            for lag in range(min_lag, max_lag + 1):
                corr = sum(centered[i] * centered[i + lag] for i in range(n - lag))
                norm = math.sqrt(
                    sum(centered[i] * centered[i] for i in range(n - lag)) *
                    sum(centered[i + lag] * centered[i + lag] for i in range(n - lag))
                )
                r_vals[lag] = (corr / norm) if norm > 1e-12 else 0.0

            peak_candidates = []
            for lag in range(min_lag + 1, max_lag):
                if r_vals[lag] > r_vals[lag - 1] and r_vals[lag] >= r_vals[lag + 1]:
                    peak_candidates.append((lag, r_vals[lag]))

            if peak_candidates:
                global_max_r = max(val for _, val in peak_candidates)
                for lag, val in peak_candidates:
                    if val >= 0.85 * global_max_r and val > 0.25:
                        best_lag = lag
                        max_periodicity = val
                        break
                if best_lag == 0:
                    best_lag, max_periodicity = max(peak_candidates, key=lambda x: x[1])

        fundamental_hz = 0.0
        if min_lag < best_lag < max_lag:
            y0 = r_vals[best_lag - 1]
            y1 = r_vals[best_lag]
            y2 = r_vals[best_lag + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            refined_lag = best_lag + max(-0.5, min(0.5, delta))
            fundamental_hz = self.TARGET_RATE / refined_lag

        clamped_r = max(0.0, min(0.9999, max_periodicity))
        hnr_db = 10.0 * math.log10(clamped_r / (1.0 - clamped_r)) if clamped_r > 0.001 else -30.0
        harmonicity_pct = clamped_r * 100.0

        # 5. Spectral, Psychoacoustic & Harmonic Overtones Analysis
        spectral_centroid_hz = 0.0
        spectral_flatness = 1.0
        rolloff_85_hz = 0.0
        rolloff_95_hz = 0.0
        spectral_slope_db_oct = 0.0
        a_weighted_dba = dbfs_rms
        even_harmonic_pct = 0.0
        odd_harmonic_pct = 0.0
        inharmonicity_coeff = 0.0
        top_peaks_info = []

        if energy > 1e-12:
            f_bins, mag = self._compute_spectrum(centered)
            mag_sum = sum(mag)
            power = [m * m for m in mag]
            total_power = sum(power)

            if mag_sum > 1e-12 and total_power > 1e-20:
                # Spectral Centroid
                spectral_centroid_hz = sum(f * m for f, m in zip(f_bins, mag)) / mag_sum

                # Spectral Flatness
                log_sum = sum(math.log(p + 1e-20) for p in power)
                geo_mean = math.exp(log_sum / len(power))
                arith_mean = total_power / len(power)
                spectral_flatness = geo_mean / arith_mean

                # Spectral Rolloff (85% & 95% energy thresholds)
                cum_power = 0.0
                found_85 = False
                for f, p in zip(f_bins, power):
                    cum_power += p
                    ratio = cum_power / total_power
                    if not found_85 and ratio >= 0.85:
                        rolloff_85_hz = f
                        found_85 = True
                    if ratio >= 0.95:
                        rolloff_95_hz = f
                        break

                # Spectral Slope (dB per octave via linear regression over log2(f))
                valid_pts = [
                    (math.log2(f), 10.0 * math.log10(p + 1e-20))
                    for f, p in zip(f_bins, power)
                    if 50.0 <= f <= 16000.0
                ]
                if len(valid_pts) > 2:
                    mean_x = sum(x for x, _ in valid_pts) / len(valid_pts)
                    mean_y = sum(y for _, y in valid_pts) / len(valid_pts)
                    num_s = sum((x - mean_x) * (y - mean_y) for x, y in valid_pts)
                    den_s = sum((x - mean_x) ** 2 for x, _ in valid_pts)
                    spectral_slope_db_oct = (num_s / den_s) if den_s > 1e-12 else 0.0

                # A-Weighted Loudness Estimate (dBA)
                weighted_power = sum(
                    p * (10.0 ** (self._a_weighting_db(f) / 10.0))
                    for f, p in zip(f_bins, power)
                )
                a_weight_shift = 10.0 * math.log10(max(weighted_power / total_power, 1e-12))
                a_weighted_dba = dbfs_rms + a_weight_shift

                # Top 5 Local Spectral Peaks & Musical Intervals relative to Fundamental
                local_peaks = []
                for idx in range(1, len(mag) - 1):
                    if mag[idx] > mag[idx - 1] and mag[idx] >= mag[idx + 1]:
                        local_peaks.append((f_bins[idx], mag[idx]))
                local_peaks.sort(key=lambda x: x[1], reverse=True)

                max_mag = local_peaks[0][1] if local_peaks else 1.0
                for p_freq, p_mag in local_peaks[:5]:
                    p_note, _, _ = self._freq_to_note(p_freq)
                    rel_db = 20.0 * math.log10(max(p_mag / max_mag, 1e-12))
                    if fundamental_hz > 20.0 and p_freq > 20.0:
                        semis = int(round(12.0 * math.log2(p_freq / fundamental_hz)))
                        interval_label = self.INTERVAL_NAMES.get(semis % 12, "Complex")
                        interval_str = f"{semis:+d} st ({interval_label})"
                    else:
                        interval_str = "N/A"
                    top_peaks_info.append({
                        "freq_hz": p_freq,
                        "note": p_note,
                        "rel_db": rel_db,
                        "interval": interval_str,
                    })

                # Odd vs. Even Harmonics & Inharmonicity Coefficient (Harmonics 2..8)
                if fundamental_hz > 30.0:
                    bin_width = self.TARGET_RATE / n
                    even_pow = 0.0
                    odd_pow = 0.0
                    inharm_devs = []

                    for h in range(2, 9):
                        target_f = fundamental_hz * h
                        if target_f >= (self.TARGET_RATE / 2.0) - bin_width:
                            break
                        center_bin = int(round(target_f / bin_width)) - 1
                        lo = max(0, center_bin - 1)
                        hi = min(len(power) - 1, center_bin + 1)
                        best_idx = max(range(lo, hi + 1), key=lambda k: power[k])
                        h_power = power[best_idx]
                        actual_f = f_bins[best_idx]

                        if h % 2 == 0:
                            even_pow += h_power
                        else:
                            odd_pow += h_power

                        dev_ratio = abs(actual_f - target_f) / target_f
                        inharm_devs.append((dev_ratio / (h * h)) * h_power)

                    harm_total = even_pow + odd_pow
                    if harm_total > 1e-20:
                        even_harmonic_pct = (even_pow / harm_total) * 100.0
                        odd_harmonic_pct = (odd_pow / harm_total) * 100.0
                        inharmonicity_coeff = sum(inharm_devs) / harm_total

        note_str, midi_num, cents = self._freq_to_note(fundamental_hz)

        if harmonicity_pct >= 80.0:
            tonal_label = "Highly Harmonic / Pure Musical Tone"
        elif harmonicity_pct >= 50.0:
            tonal_label = "Moderately Harmonic / Complex Instrument or Voice"
        elif harmonicity_pct >= 25.0:
            tonal_label = "Semi-Periodic / Breathiness or Percussive Attack"
        else:
            tonal_label = "Inharmonic / Noise or Transient Click"

        return {
            "sample_rate": self.TARGET_RATE,
            "window_samples": n,
            "duration_ms": (n / self.TARGET_RATE) * 1000.0,
            "rms_dbfs": dbfs_rms,
            "peak_dbfs": dbfs_peak,
            "crest_factor_db": crest_factor_db,
            "a_weighted_dba": a_weighted_dba,
            "dc_offset": dc_offset,
            "clipped_samples": clipped_samples,
            "quadrant_db": quadrant_db,
            "envelope_trend": envelope_trend,
            "fundamental_hz": fundamental_hz,
            "musical_note": note_str,
            "midi_note": midi_num,
            "cents_offset": cents,
            "harmonicity_pct": harmonicity_pct,
            "hnr_db": hnr_db,
            "tonal_classification": tonal_label,
            "even_harmonic_pct": even_harmonic_pct,
            "odd_harmonic_pct": odd_harmonic_pct,
            "inharmonicity_coeff": inharmonicity_coeff,
            "top_peaks": top_peaks_info,
            "spectral_centroid_hz": spectral_centroid_hz,
            "rolloff_85_hz": rolloff_85_hz,
            "rolloff_95_hz": rolloff_95_hz,
            "spectral_slope_db_oct": spectral_slope_db_oct,
            "spectral_flatness": spectral_flatness,
            "zero_crossing_rate": zcr_ratio,
        }

    def extract_and_save(
        self,
        seek_seconds: float = 0.0,
        skip_leading_silence: bool = True,
        silence_threshold_db: float = -50.0,
    ) -> dict:
        """
        Seeks to `seek_seconds` (use 0.0 for the start of the file), optionally
        advances past leading silence below `silence_threshold_db`, extracts
        2,048 samples, and writes a playable WAV slice, full TXT report, and CSV.
        """
        if seek_seconds < 0.0:
            raise ValueError("seek_seconds must be >= 0.0")

        samples = self._load_normalized_mono_44100()
        total_samples = len(samples)
        total_duration = total_samples / self.TARGET_RATE

        requested_idx = int(round(seek_seconds * self.TARGET_RATE))
        if requested_idx >= total_samples:
            raise ValueError(
                f"Seek time {seek_seconds:.3f}s exceeds audio duration ({total_duration:.3f}s)."
            )

        if skip_leading_silence:
            start_idx = self._find_first_audible_index(samples, requested_idx, silence_threshold_db)
        else:
            start_idx = requested_idx

        skipped_samples = start_idx - requested_idx
        actual_seek_sec = start_idx / self.TARGET_RATE

        window = samples[start_idx:start_idx + self.WINDOW_SIZE]
        if len(window) < self.WINDOW_SIZE:
            window.extend([0.0] * (self.WINDOW_SIZE - len(window)))

        metrics = self._analyze_window(window)
        metrics["requested_seek_sec"] = seek_seconds
        metrics["actual_seek_sec"] = actual_seek_sec
        metrics["start_sample_idx"] = start_idx
        metrics["skipped_silence_samples"] = skipped_samples

        tag = f"{self.base_name}_seek_{actual_seek_sec:.3f}s_2048samples"
        wav_out = os.path.join(self.output_dir, f"{tag}.wav")
        txt_out = os.path.join(self.output_dir, f"{tag}_report.txt")
        csv_out = os.path.join(self.output_dir, f"{tag}_samples.csv")

        # 1. Write 2,048-sample WAV slice
        pcm_ints = [int(max(-32768, min(32767, round(s * 32767.0)))) for s in window]
        with wave.open(wav_out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.TARGET_RATE)
            wf.writeframes(struct.pack(f"<{len(pcm_ints)}h", *pcm_ints))

        # 2. Write CSV of all 2,048 samples
        with open(csv_out, "w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow(["window_index", "global_sample_index", "timestamp_sec", "float_value", "pcm16_int"])
            for i, val in enumerate(window):
                g_idx = start_idx + i
                t_sec = g_idx / self.TARGET_RATE
                writer.writerow([i, g_idx, f"{t_sec:.8f}", f"{val:.8f}", pcm_ints[i]])

        # 3. Write Detailed Acoustic & Sample Report TXT (with evenly aligned colons)
        q_db = metrics["quadrant_db"]
        with open(txt_out, "w", encoding="utf-8") as tf:
            tf.write("========================================================================\n")
            tf.write("2048-SAMPLE (2^11) AUDIO WINDOW EXTRACTION & ACOUSTIC REPORT\n")
            tf.write("========================================================================\n")
            tf.write(f"Source File              : {self.filepath}\n")
            tf.write(f"Requested Seek Time      : {seek_seconds:.6f} sec (Sample #{requested_idx})\n")
            tf.write(f"Actual Window Start      : {actual_seek_sec:.6f} sec (Sample #{start_idx} of {total_samples})\n")
            tf.write(f"Skipped Leading Silence  : {skipped_samples} samples ({(skipped_samples / self.TARGET_RATE) * 1000.0:.2f} ms @ {silence_threshold_db:.1f} dBFS thresh)\n")
            tf.write(f"Window Length            : {self.WINDOW_SIZE} samples ({metrics['duration_ms']:.4f} ms @ 44,100 Hz)\n")

            tf.write("------------------------------------------------------------------------\n")
            tf.write("LOUDNESS, PSYCHOACOUSTICS & SIGNAL INTEGRITY\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write(f"RMS Level (Unweighted)   : {metrics['rms_dbfs']:.2f} dBFS\n")
            tf.write(f"Perceived Level (A-Wt)   : {metrics['a_weighted_dba']:.2f} dBA (relative to full scale)\n")
            tf.write(f"Peak Level               : {metrics['peak_dbfs']:.2f} dBFS\n")
            tf.write(f"Crest Factor             : {metrics['crest_factor_db']:.2f} dB\n")
            tf.write(f"DC Offset                : {metrics['dc_offset']:+.6f}\n")
            tf.write(f"Clipped Samples (>=0dBFS): {metrics['clipped_samples']} / {self.WINDOW_SIZE}\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write("TEMPORAL ENVELOPE (FOUR 512-SAMPLE / 11.61 MS SUB-FRAMES)\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write(f"Sub-Frame RMS (Q1..Q4)   : {q_db[0]:.1f} dB | {q_db[1]:.1f} dB | {q_db[2]:.1f} dB | {q_db[3]:.1f} dB\n")
            tf.write(f"Envelope Trajectory      : {metrics['envelope_trend']}\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write("PITCH, HARMONICITY & OVERTONE BALANCE\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write(f"Fundamental Frequency    : {metrics['fundamental_hz']:.2f} Hz\n")
            tf.write(f"Nearest Musical Note     : {metrics['musical_note']} ({metrics['cents_offset']:+.1f} cents)\n")
            tf.write(f"Harmonicity Score        : {metrics['harmonicity_pct']:.1f}%\n")
            tf.write(f"Harmonic-to-Noise (HNR)  : {metrics['hnr_db']:.2f} dB\n")
            tf.write(f"Tonal Classification     : {metrics['tonal_classification']}\n")
            tf.write(f"Even vs. Odd Harmonics   : {metrics['even_harmonic_pct']:.1f}% Even (warm) / {metrics['odd_harmonic_pct']:.1f}% Odd (hollow)\n")
            tf.write(f"Inharmonicity Coeff.     : {metrics['inharmonicity_coeff']:.6f} (0.0 = pure harmonic)\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write("TOP 5 SPECTRAL PEAKS & CHORDAL INTERVALS\n")
            tf.write("------------------------------------------------------------------------\n")
            if metrics["top_peaks"]:
                for idx, pk in enumerate(metrics["top_peaks"], start=1):
                    tf.write(
                        f"Peak #{idx}                  : {pk['freq_hz']:8.2f} Hz ({pk['note']:<4}) | "
                        f"{pk['rel_db']:+6.1f} dB | {pk['interval']}\n"
                    )
            else:
                tf.write("Top Spectral Peaks       : None (silent window)\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write("TIMBRE & SPECTRAL SHAPE\n")
            tf.write("------------------------------------------------------------------------\n")
            tf.write(f"Spectral Centroid        : {metrics['spectral_centroid_hz']:.2f} Hz (Brightness)\n")
            tf.write(f"Spectral Rolloff (85%)   : {metrics['rolloff_85_hz']:.2f} Hz\n")
            tf.write(f"Spectral Rolloff (95%)   : {metrics['rolloff_95_hz']:.2f} Hz\n")
            tf.write(f"Spectral Slope / Tilt    : {metrics['spectral_slope_db_oct']:+.2f} dB/octave\n")
            tf.write(f"Spectral Flatness        : {metrics['spectral_flatness']:.4f} (0.0 = Pure Tone, 1.0 = Noise)\n")
            tf.write(f"Zero-Crossing Rate       : {metrics['zero_crossing_rate']:.4f}\n")
            tf.write("========================================================================\n")
            tf.write("RAW 2048 FLOATING-POINT SAMPLES [-1.0 to +1.0]\n")
            tf.write("========================================================================\n")
            for i, val in enumerate(window):
                tf.write(f"[{i:04d}]  {val:+.8f}\n")

        metrics["wav_path"] = wav_out
        metrics["txt_path"] = txt_out
        metrics["csv_path"] = csv_out
        return metrics


def run_cli():
    print("=== 2048-Sample Audio Window Extractor (Pydroid 3 / Windows 11) ===")
    path = input("Enter path to WAV or MP3 file                      : ").strip().strip('"').strip("'")
    seek_input = input("Enter start/seek time in seconds (Enter for 0.0s)  : ").strip()
    seek_sec = float(seek_input) if seek_input else 0.0
    skip_input = input("Skip leading silence before capture? [Y/n]         : ").strip().lower()
    skip_silence = False if skip_input == "n" else True

    extractor = AudioWindowExtractor(path)
    result = extractor.extract_and_save(seek_seconds=seek_sec, skip_leading_silence=skip_silence)

    print("\n--- Extraction Complete ---")
    print(f"Actual Window Start: {result['actual_seek_sec']:.6f}s (Sample #{result['start_sample_idx']}, skipped {result['skipped_silence_samples']} samples)")
    print(f"Fundamental Pitch  : {result['fundamental_hz']:.2f} Hz ({result['musical_note']}, {result['cents_offset']:+.1f} cents)")
    print(f"Loudness (RMS/A-Wt): {result['rms_dbfs']:.2f} dBFS / {result['a_weighted_dba']:.2f} dBA (Peak: {result['peak_dbfs']:.2f} dBFS)")
    print(f"Harmonicity        : {result['harmonicity_pct']:.1f}% (HNR: {result['hnr_db']:.2f} dB) -> {result['tonal_classification']}")
    print(f"Even/Odd Harmonics : {result['even_harmonic_pct']:.1f}% Even / {result['odd_harmonic_pct']:.1f}% Odd")
    print(f"Envelope Trajectory: {result['envelope_trend']}")
    print(f"Spectral Rolloff   : 85% @ {result['rolloff_85_hz']:.1f} Hz | 95% @ {result['rolloff_95_hz']:.1f} Hz")
    print(f"DC Offset / Clips  : {result['dc_offset']:+.6f} / {result['clipped_samples']} clipped samples")
    print(f"\nSaved WAV slice    : {result['wav_path']}")
    print(f"Saved TXT report   : {result['txt_path']}")
    print(f"Saved CSV samples  : {result['csv_path']}")


if __name__ == "__main__":
    run_cli()


