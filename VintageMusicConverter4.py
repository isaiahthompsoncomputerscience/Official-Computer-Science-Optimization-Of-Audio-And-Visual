import os
import numpy as np
import librosa
import soundfile as sf


class AudioIO:
    """Handles loading MP3s and saving both MP3 and exact 32-bit float WAV files."""
    @staticmethod
    def load_mp3(filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Could not find input file: {os.path.abspath(filepath)}")
        samples, sr = librosa.load(filepath, sr=None, mono=False)
        return samples, sr

    @staticmethod
    def save_mp3(filepath, samples, sr):
        if samples.ndim > 1:
            samples = samples.T
        samples = np.clip(samples, -1.0, 1.0)
        sf.write(filepath, samples, sr, format="MP3")

    @staticmethod
    def save_float_wav(filepath, samples, sr):
        """Saves exact 32-bit floating-point sample values without compression or integer rounding."""
        if samples.ndim > 1:
            samples = samples.T
        samples = np.clip(samples, -1.0, 1.0).astype(np.float32)
        sf.write(filepath, samples, sr, format="WAV", subtype="FLOAT")


class BitDepthReducer:
    """1. Changes effective audio bit depth to anywhere between 2 and 16 bits."""
    def __init__(self, target_bits=8):
        if not (2 <= target_bits <= 16):
            raise ValueError("Bit depth must be between 2 and 16.")
        self.target_bits = target_bits

    def process(self, samples):
        levels = (2 ** self.target_bits) - 1
        normalized = (samples + 1.0) / 2.0
        quantized = np.round(normalized * levels) / levels
        return (quantized * 2.0) - 1.0


class EvenFloatQuantizer:
    """2. Forces audio data values to only be even floating-point numbers."""
    def __init__(self, decimals=2):
        self.decimals = decimals
        self.step = 4.0 * (10 ** -decimals)

    def process(self, samples):
        even_samples = np.round(samples / self.step) * self.step
        return np.round(even_samples, decimals=6)
class DecibelConstrainer:
    """3. Maximizes digital output to 0.0 dBFS while keeping loudness between 66 and 70 dB."""
    def __init__(self, min_db=66.0, max_db=70.0, reference_spl=70.0):
        self.target_min_dbfs = min_db - reference_spl  # -4.0 dBFS
        self.target_max_dbfs = max_db - reference_spl  #  0.0 dBFS

    def process(self, samples, sr, window_ms=100):
        is_stereo = samples.ndim > 1
        data = samples if is_stereo else samples[np.newaxis, :]
        output = np.copy(data)
        window_size = int(sr * (window_ms / 1000.0))

        for start in range(0, data.shape[1], window_size):
            chunk = output[:, start:start + window_size]
            rms = np.sqrt(np.mean(chunk ** 2)) + 1e-10
            current_dbfs = 20 * np.log10(rms)

            if current_dbfs < self.target_min_dbfs:
                gain = 10 ** ((self.target_min_dbfs - current_dbfs) / 20.0)
                output[:, start:start + window_size] *= gain
            elif current_dbfs > self.target_max_dbfs:
                gain = 10 ** ((self.target_max_dbfs - current_dbfs) / 20.0)
                output[:, start:start + window_size] *= gain

            peak = np.max(np.abs(output[:, start:start + window_size]))
            if peak > 1.0:
                output[:, start:start + window_size] /= peak

        return output if is_stereo else np.squeeze(output, axis=0)


class TempoLock60BPM:
    """4. Detects track BPM (correcting double-time detection) and time-stretches to 60 BPM."""
    def __init__(self, target_bpm=60.0, max_bpm_cutoff=95.0):
        self.target_bpm = target_bpm
        self.max_bpm_cutoff = max_bpm_cutoff

    def process(self, samples, sr):
        mono = librosa.to_mono(samples) if samples.ndim > 1 else samples
        tempo, _ = librosa.beat.beat_track(y=mono, sr=sr, start_bpm=75.0)
        detected_bpm = float(np.squeeze(tempo))

        if detected_bpm <= 0:
            raise RuntimeError("Could not detect a valid beat in this track.")

        while detected_bpm > self.max_bpm_cutoff:
            detected_bpm /= 2.0

        print(f"Detected BPM: {detected_bpm:.1f} -> Time-stretching to {self.target_bpm} BPM", flush=True)
        rate = self.target_bpm / detected_bpm

        if samples.ndim > 1:
            stretched_channels = tuple(
                librosa.effects.time_stretch(ch, rate=rate) for ch in samples
            )
            return np.vstack(stretched_channels)
        else:
            return librosa.effects.time_stretch(samples, rate=rate)


def verify_and_save_compact_txt(filepath, samples, decimals=2, max_logged=100):
    """Verifies 100% evenness across ALL samples and writes a compact, space-optimized TXT file."""
    flat = samples.ravel()
    total_count = flat.size
    scaled = np.round(flat * (10 ** decimals)).astype(np.int64)
    even_count = int(np.sum(scaled % 2 == 0))
    odd_count = total_count - even_count
    even_pct = (even_count / total_count) * 100.0

    # Sample evenly across the entire track to keep the text file tiny (~1 KB)
    step = max(1, total_count // max_logged)
    subset = flat[::step][:max_logged]
    formatted_vals = tuple(f"{float(v):.{decimals}f}" for v in subset)

    # Console verification summary
    print("\n--- EVEN-FLOAT VERIFICATION ---", flush=True)
    print(f"Total Samples Checked: {total_count:,}", flush=True)
    print(f"Even Samples:          {even_count:,} ({even_pct:.2f}%)", flush=True)
    print(f"Odd Samples Found:     {odd_count}", flush=True)
    print(f"Sample Preview (10):   {', '.join(formatted_vals[:10])}", flush=True)
    print("-------------------------------\n", flush=True)

    # Space-optimized text output (10 comma-separated values per line, no redundant labels)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"EVEN_VERIFIED={odd_count == 0}|PCT={even_pct:.2f}%|TOTAL={total_count}|ODD={odd_count}|STEP={step}\n")
        for i in range(0, len(formatted_vals), 10):
            f.write(",".join(formatted_vals[i:i + 10]) + "\n")

    print(f" -> Compact TXT ({os.path.getsize(filepath)} bytes): {os.path.abspath(filepath)}", flush=True)


if __name__ == "__main__":
    input_mp3 = "song.mp3"
    output_mp3 = "processed_song.mp3"
    output_wav = "processed_song.wav"
    verification_txt = "even_verification.txt"
    even_decimals = 2

    print("1/7 Loading MP3...", flush=True)
    audio_data, sample_rate = AudioIO.load_mp3(input_mp3)

    print("2/7 Adjusting tempo to 60 BPM (this may take 10-20 seconds)...", flush=True)
    audio_data = TempoLock60BPM(target_bpm=60.0, max_bpm_cutoff=95.0).process(audio_data, sample_rate)

    print("3/7 Constraining decibels (58.4-70.0 dB)...", flush=True)
    audio_data = DecibelConstrainer(min_db=58.4, max_db=70.0, reference_spl=70.0).process(audio_data, sample_rate)

    print("4/7 Applying bit depth & even-float quantization...", flush=True)
    audio_data = BitDepthReducer(target_bits=16).process(audio_data)
    audio_data = EvenFloatQuantizer(decimals=even_decimals).process(audio_data)

    print("5/7 Verifying complete evenness & writing compact report...", flush=True)
    verify_and_save_compact_txt(verification_txt, audio_data, decimals=even_decimals, max_logged=100)

    print("6/7 Saving 32-bit float WAV (preserves exact even floats)...", flush=True)
    AudioIO.save_float_wav(output_wav, audio_data, sample_rate)

    print("7/7 Saving MP3...", flush=True)
    AudioIO.save_mp3(output_mp3, audio_data, sample_rate)

    print("Done! All files saved:", flush=True)
    print(" -> Float WAV:", os.path.abspath(output_wav), flush=True)
    print(" -> MP3:      ", os.path.abspath(output_mp3), flush=True)
