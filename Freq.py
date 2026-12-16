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

class FrequencyTimelineLogger:
    """
    Scans any WAV or MP3 audio file sequentially in 2,048-sample (2^11)
    windows at 44,100 Hz, logs every frequency one after another into a
    TXT timeline report and CSV file, and synthesizes a playable WAV and MP3
    recreating the detected frequencies in chronological order.
    Compatible with Pydroid 3 and Windows 11.
    """

    TARGET_RATE = 44100
    WINDOW_SIZE = 2048  # 2^11 samples (~46.44 ms at 44,100 Hz)
    NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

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

    def _freq_to_note(self, freq: float) -> tuple:
        """Converts frequency in Hz to (Note Name, Cents Offset)."""
        if freq <= 0.0:
            return ("---", 0.0)
        midi_float = 69.0 + 12.0 * math.log2(freq / 440.0)
        midi_round = int(round(midi_float))
        cents = (midi_float - midi_round) * 100.0
        note_name = self.NOTE_NAMES[midi_round % 12]
        octave = (midi_round // 12) - 1
        return (f"{note_name}{octave}", cents)

    def _dominant_fft_hz(self, centered: list) -> float:
        """Returns the strongest spectral bin frequency in Hz using a Hann window."""
        n = len(centered)
        if HAS_NUMPY:
            hann = np.hanning(n)
            windowed = np.array(centered, dtype=np.float64) * hann
            mag = np.abs(np.fft.rfft(windowed))
            freqs = np.fft.rfftfreq(n, d=1.0 / self.TARGET_RATE)
            if len(mag) <= 1:
                return 0.0
            peak_idx = int(np.argmax(mag[1:])) + 1
            return float(freqs[peak_idx])

        half_n = n // 2
        hann = [0.5 * (1.0 - math.cos((2.0 * math.pi * i) / (n - 1))) for i in range(n)]
        windowed = [centered[i] * hann[i] for i in range(n)]
        two_pi_over_n = (2.0 * math.pi) / n
        best_k = 0
        best_mag = -1.0
        for k in range(1, half_n + 1):
            re = 0.0
            im = 0.0
            step = two_pi_over_n * k
            for idx in range(n):
                ang = step * idx
                re += windowed[idx] * math.cos(ang)
                im -= windowed[idx] * math.sin(ang)
            m = math.hypot(re, im)
            if m > best_mag:
                best_mag = m
                best_k = k
        return (best_k * self.TARGET_RATE) / n

    def _detect_frame_frequencies(self, window: list, silence_db: float = -55.0) -> dict:
        """
        Analyzes one 2,048-sample frame for RMS level, fundamental pitch (Hz),
        nearest musical note, dominant FFT peak (Hz), and harmonicity (%).
        """
        n = len(window)
        dc = sum(window) / n
        centered = [s - dc for s in window]
        rms = math.sqrt(sum(s * s for s in centered) / n)
        rms_db = 20.0 * math.log10(rms) if rms > 1e-12 else -120.0

        if rms_db < silence_db:
            return {
                "rms_dbfs": rms_db,
                "fundamental_hz": 0.0,
                "note": "SIL",
                "cents": 0.0,
                "dominant_fft_hz": 0.0,
                "harmonicity_pct": 0.0,
                "is_silent": True,
            }

        min_lag = int(self.TARGET_RATE / 2000.0)
        max_lag = min(int(self.TARGET_RATE / 40.0), n // 2)
        r_vals = {}

        if HAS_NUMPY:
            arr = np.array(centered, dtype=np.float64)
            for lag in range(min_lag, max_lag + 1):
                a = arr[:n - lag]
                b = arr[lag:]
                denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
                r_vals[lag] = float(np.dot(a, b)) / denom if denom > 1e-12 else 0.0
        else:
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

        best_lag = 0
        max_r = 0.0
        if peak_candidates:
            global_max = max(v for _, v in peak_candidates)
            for lag, val in peak_candidates:
                if val >= 0.85 * global_max and val > 0.25:
                    best_lag = lag
                    max_r = val
                    break
            if best_lag == 0:
                best_lag, max_r = max(peak_candidates, key=lambda x: x[1])

        fundamental_hz = 0.0
        if min_lag < best_lag < max_lag:
            y0, y1, y2 = r_vals[best_lag - 1], r_vals[best_lag], r_vals[best_lag + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            refined_lag = best_lag + max(-0.5, min(0.5, delta))
            fundamental_hz = self.TARGET_RATE / refined_lag

        note_str, cents = self._freq_to_note(fundamental_hz)
        dom_fft_hz = self._dominant_fft_hz(centered)
        harmonicity_pct = max(0.0, min(100.0, max_r * 100.0))

        return {
            "rms_dbfs": rms_db,
            "fundamental_hz": fundamental_hz,
            "note": note_str,
            "cents": cents,
            "dominant_fft_hz": dom_fft_hz,
            "harmonicity_pct": harmonicity_pct,
            "is_silent": False,
        }
    def _synthesize_timeline_audio(
        self,
        timeline: list,
        wav_out: str,
        mp3_out: str,
        freq_source: str = "fundamental",
        match_original_dynamics: bool = True,
        note_duration_sec: float = None,
    ) -> str:
        """
        Generates a phase-continuous sine/harmonic tone audio file playing every
        detected frequency in sequence. Exports WAV natively and encodes MP3 via
        FFmpeg when installed.
        """
        phase = 0.0
        two_pi = 2.0 * math.pi
        fade_samples = int(0.005 * self.TARGET_RATE)  # 5 ms anti-click fade per segment
        pcm_samples = []

        for idx, row in enumerate(timeline):
            if note_duration_sec is not None and note_duration_sec > 0.0:
                seg_len = int(round(note_duration_sec * self.TARGET_RATE))
            else:
                if idx + 1 < len(timeline):
                    dur = max(0.005, timeline[idx + 1]["start_sec"] - row["start_sec"])
                else:
                    dur = max(0.005, row["end_sec"] - row["start_sec"])
                seg_len = int(round(dur * self.TARGET_RATE))

            if seg_len <= 0:
                continue

            if row["is_silent"]:
                freq = 0.0
            elif freq_source == "fft":
                freq = row["dominant_fft_hz"]
            else:
                freq = row["fundamental_hz"] if row["fundamental_hz"] > 0.0 else row["dominant_fft_hz"]

            if freq <= 0.0:
                pcm_samples.extend([0] * seg_len)
                phase = 0.0
                continue

            if match_original_dynamics:
                # Convert RMS dBFS to peak sine amplitude with safe -3 dBFS ceiling
                amp = min(0.707, max(0.05, (10.0 ** (row["rms_dbfs"] / 20.0)) * 1.4142))
            else:
                amp = 0.45

            phase_step = (two_pi * freq) / self.TARGET_RATE
            eff_fade = min(fade_samples, seg_len // 4)

            for i in range(seg_len):
                env = 1.0
                if eff_fade > 0:
                    if i < eff_fade:
                        env = i / eff_fade
                    elif i >= seg_len - eff_fade:
                        env = (seg_len - 1 - i) / eff_fade

                # Fundamental sine + subtle 2nd harmonic warmth (20%) for clear audibility on phone/laptop speakers
                val = amp * env * (0.83 * math.sin(phase) + 0.17 * math.sin(2.0 * phase))
                pcm_samples.append(int(max(-32768, min(32767, round(val * 32767.0)))))
                phase = (phase + phase_step) % two_pi

        with wave.open(wav_out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.TARGET_RATE)
            wf.writeframes(struct.pack(f"<{len(pcm_samples)}h", *pcm_samples))

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i", wav_out,
                "-codec:a", "libmp3lame",
                "-qscale:a", "2",
                mp3_out,
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return mp3_out

        return ""

    def scan_and_log(
        self,
        hop_size: int = 1024,
        silence_threshold_db: float = -55.0,
        collapse_consecutive_notes: bool = False,
        freq_source: str = "fundamental",
        match_original_dynamics: bool = True,
        fixed_step_duration_sec: float = None,
    ) -> dict:
        """
        Steps sequentially through any WAV or MP3 file in `hop_size` increments using
        2,048-sample windows, logs every frequency in chronological order, and
        renders a playable WAV and MP3 playing those frequencies one after another.
        """
        if hop_size <= 0:
            raise ValueError("hop_size must be > 0")

        samples = self._load_normalized_mono_44100()
        total_samples = len(samples)
        total_duration = total_samples / self.TARGET_RATE

        timeline = []
        frame_idx = 0

        for start_idx in range(0, total_samples, hop_size):
            window = samples[start_idx:start_idx + self.WINDOW_SIZE]
            if len(window) < self.WINDOW_SIZE:
                if len(window) < self.WINDOW_SIZE // 4:
                    break
                window = window + [0.0] * (self.WINDOW_SIZE - len(window))

            info = self._detect_frame_frequencies(window, silence_db=silence_threshold_db)
            start_sec = start_idx / self.TARGET_RATE
            end_sec = min(start_idx + self.WINDOW_SIZE, total_samples) / self.TARGET_RATE

            entry = {
                "frame": frame_idx,
                "start_sample": start_idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                **info,
            }

            if collapse_consecutive_notes and timeline:
                if timeline[-1]["note"] == entry["note"]:
                    timeline[-1]["end_sec"] = entry["end_sec"]
                    continue

            timeline.append(entry)
            frame_idx += 1
        tag = f"{self.base_name}_frequency_timeline_hop{hop_size}"
        txt_out = os.path.join(self.output_dir, f"{tag}.txt")
        csv_out = os.path.join(self.output_dir, f"{tag}.csv")
        wav_out = os.path.join(self.output_dir, f"{tag}_playback.wav")
        mp3_out = os.path.join(self.output_dir, f"{tag}_playback.mp3")

        # 1. Write CSV Timeline
        with open(csv_out, "w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow([
                "frame",
                "start_sample",
                "start_sec",
                "end_sec",
                "fundamental_hz",
                "musical_note",
                "cents_offset",
                "dominant_fft_hz",
                "rms_dbfs",
                "harmonicity_pct",
            ])
            for row in timeline:
                writer.writerow([
                    row["frame"],
                    row["start_sample"],
                    f"{row['start_sec']:.6f}",
                    f"{row['end_sec']:.6f}",
                    f"{row['fundamental_hz']:.2f}",
                    row["note"],
                    f"{row['cents']:+.1f}",
                    f"{row['dominant_fft_hz']:.2f}",
                    f"{row['rms_dbfs']:.2f}",
                    f"{row['harmonicity_pct']:.1f}",
                ])

        # 2. Write Aligned TXT Frequency Sequence Log
        with open(txt_out, "w", encoding="utf-8") as tf:
            tf.write("====================================================================================\n")
            tf.write("SEQUENTIAL 2048-SAMPLE FREQUENCY TIMELINE LOG (44,100 HZ)\n")
            tf.write("====================================================================================\n")
            tf.write(f"Source File            : {self.filepath}\n")
            tf.write(f"Total Duration         : {total_duration:.4f} sec ({total_samples} samples)\n")
            tf.write(f"Window / Hop Size      : {self.WINDOW_SIZE} samples / {hop_size} samples ({(hop_size / self.TARGET_RATE) * 1000.0:.2f} ms step)\n")
            tf.write(f"Silence Gate Threshold : {silence_threshold_db:.1f} dBFS\n")
            tf.write(f"Playback Pitch Source  : {freq_source.upper()}\n")
            tf.write(f"Logged Frames          : {len(timeline)}\n")
            tf.write("====================================================================================\n")
            tf.write("FRAME | TIME RANGE (SEC)  | FUNDAMENTAL | NOTE  | CENTS  | PEAK FFT  | LEVEL   | HARM\n")
            tf.write("------------------------------------------------------------------------------------\n")
            for row in timeline:
                tf.write(
                    f"{row['frame']:05d} | "
                    f"{row['start_sec']:7.3f} - {row['end_sec']:7.3f} | "
                    f"{row['fundamental_hz']:8.2f} Hz | "
                    f"{row['note']:<5} | "
                    f"{row['cents']:+6.1f} | "
                    f"{row['dominant_fft_hz']:6.1f} Hz | "
                    f"{row['rms_dbfs']:6.1f}dB | "
                    f"{row['harmonicity_pct']:4.0f}%\n"
                )

        # 3. Synthesize Playable WAV & MP3 Playing the Logged Frequencies
        actual_mp3_out = self._synthesize_timeline_audio(
            timeline=timeline,
            wav_out=wav_out,
            mp3_out=mp3_out,
            freq_source=freq_source,
            match_original_dynamics=match_original_dynamics,
            note_duration_sec=fixed_step_duration_sec,
        )

        # Build concise note sequence summary (ignoring silence)
        note_sequence = []
        for row in timeline:
            if not row["is_silent"] and (not note_sequence or note_sequence[-1] != row["note"]):
                note_sequence.append(row["note"])

        return {
            "timeline": timeline,
            "note_sequence": note_sequence,
            "txt_path": txt_out,
            "csv_path": csv_out,
            "wav_path": wav_out,
            "mp3_path": actual_mp3_out,
        }

def run_cli():
    print("=== Sequential Frequency Timeline Logger & Synthesizer (Pydroid 3 / Windows 11) ===")
    path = input("Enter path to WAV or MP3 file                            : ").strip().strip('"').strip("'")
    hop_in = input("Enter hop size in samples (Enter for 1024 = 23.2ms step) : ").strip()
    hop_size = int(hop_in) if hop_in else 1024
    collapse_in = input("Merge consecutive identical notes into single spans? [y/N]: ").strip().lower()
    collapse = True if collapse_in == "y" else False
    src_in = input("Synthesize [1] Fundamental Pitch or [2] Peak FFT [1/2]   : ").strip()
    freq_source = "fft" if src_in == "2" else "fundamental"
    dur_in = input("Fixed note duration in sec (Enter for original timing)   : ").strip()
    fixed_dur = float(dur_in) if dur_in else None

    logger = FrequencyTimelineLogger(path)
    result = logger.scan_and_log(
        hop_size=hop_size,
        collapse_consecutive_notes=collapse,
        freq_source=freq_source,
        fixed_step_duration_sec=fixed_dur,
    )

    print("\n--- Frequency Scan & Audio Synthesis Complete ---")
    print(f"Total Logged Entries : {len(result['timeline'])}")
    print(f"Detected Note Flow   : {' -> '.join(result['note_sequence']) if result['note_sequence'] else 'None (Silence)'}")
    print(f"Saved TXT Timeline   : {result['txt_path']}")
    print(f"Saved CSV Data       : {result['csv_path']}")
    print(f"Saved Playback WAV   : {result['wav_path']}")
    if result["mp3_path"]:
        print(f"Saved Playback MP3   : {result['mp3_path']}")

if __name__ == "__main__":
    run_cli()
