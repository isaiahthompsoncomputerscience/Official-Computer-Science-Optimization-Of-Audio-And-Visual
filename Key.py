import os
import numpy as np
from scipy.signal import resample
from pydub import AudioSegment


class MusicalKeyTransposer:
    """
    Detects the musical key of an MP3 file using Krumhansl-Schmuckler tonal
    profiles and transposes it to any target musical key while preserving tempo.
    Compatible with Pydroid 3 (Android) and Windows 11.
    """

    NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

    ENHARMONIC_MAP = {
        'DB': 'C#', 'EB': 'D#', 'GB': 'F#', 'AB': 'G#', 'BB': 'A#',
        'C#': 'C#', 'D#': 'D#', 'F#': 'F#', 'G#': 'G#', 'A#': 'A#',
        'C': 'C', 'D': 'D', 'E': 'E', 'F': 'F', 'G': 'G', 'A': 'A', 'B': 'B'
    }

    # Krumhansl-Schmuckler key-finding profiles
    MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    def __init__(self, window_size=4096, hop_size=2048):
        self.window_size = window_size
        self.hop_size = hop_size

    def _normalize_key_input(self, key_str):
        """Parses strings like 'D Minor', 'C# Major', 'Bb minor' into (pitch_index, mode)."""
        parts = key_str.strip().upper().split()
        if len(parts) != 2 or parts[1] not in ('MAJOR', 'MINOR'):
            raise ValueError("Target key must follow the format '<Note> <Major|Minor>', e.g., 'D Minor' or 'F# Major'.")

        note_raw, mode = parts[0], parts[1].capitalize()
        if note_raw not in self.ENHARMONIC_MAP:
            raise ValueError(f"Unrecognized musical note: '{parts[0]}'.")

        canonical_note = self.ENHARMONIC_MAP[note_raw]
        pitch_index = self.NOTE_NAMES.index(canonical_note)
        return pitch_index, mode

    def _load_mp3(self, file_path):
        """Loads an MP3 file into a normalized float64 stereo/mono array and sample rate."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        audio = AudioSegment.from_mp3(file_path)
        sample_rate = audio.frame_rate
        channels = audio.channels
        sample_width = audio.sample_width

        raw_samples = np.array(audio.get_array_of_samples(), dtype=np.float64)
        max_val = float(1 << (8 * sample_width - 1))
        normalized = raw_samples / max_val

        if channels > 1:
            normalized = normalized.reshape((-1, channels))
        else:
            normalized = normalized.reshape((-1, 1))

        return normalized, sample_rate, audio.frame_width

    def detect_key(self, samples, sample_rate):
        """Computes a 12-bin chroma distribution and correlates it against Major/Minor profiles."""
        mono = np.mean(samples, axis=1)
        chroma = np.zeros(12, dtype=np.float64)
        window = np.hanning(self.window_size)

        freqs = np.fft.rfftfreq(self.window_size, d=1.0 / sample_rate)
        valid_mask = (freqs >= 32.70) & (freqs <= 4186.01)  # C1 to C8
        valid_freqs = freqs[valid_mask]

        # Map FFT frequencies to MIDI pitch classes (0 = C, ..., 11 = B)
        midi_notes = np.round(69.0 + 12.0 * np.log2(valid_freqs / 440.0)).astype(int)
        pitch_classes = midi_notes % 12

        total_samples = len(mono)
        for start in range(0, total_samples - self.window_size, self.hop_size):
            frame = mono[start:start + self.window_size] * window
            magnitudes = np.abs(np.fft.rfft(frame))[valid_mask]
            np.add.at(chroma, pitch_classes, magnitudes)

        if np.sum(chroma) == 0:
            return 0, "Major", "C Major", 0.0

        chroma = chroma / np.linalg.norm(chroma)

        best_score = -1.0
        best_index = 0
        best_mode = "Major"

        for i in range(12):
            rolled_major = np.roll(self.MAJOR_PROFILE, i)
            rolled_minor = np.roll(self.MINOR_PROFILE, i)

            major_corr = np.corrcoef(chroma, rolled_major)[0, 1]
            minor_corr = np.corrcoef(chroma, rolled_minor)[0, 1]

            if major_corr > best_score:
                best_score = major_corr
                best_index = i
                best_mode = "Major"

            if minor_corr > best_score:
                best_score = minor_corr
                best_index = i
                best_mode = "Minor"

        detected_name = f"{self.NOTE_NAMES[best_index]} {best_mode}"
        return best_index, best_mode, detected_name, float(best_score)
    def _phase_vocoder_time_stretch(self, channel_data, stretch_factor):
        """Phase vocoder time-stretching to preserve original track duration after resampling."""
        n_fft = 2048
        hop_analysis = n_fft // 4
        hop_synthesis = int(round(hop_analysis * stretch_factor))

        window = np.hanning(n_fft)
        phase_advance = np.linspace(0, np.pi * hop_analysis, n_fft // 2 + 1)

        padded = np.pad(channel_data, (n_fft // 2, n_fft // 2), mode='constant')
        num_frames = (len(padded) - n_fft) // hop_analysis

        output_length = num_frames * hop_synthesis + n_fft
        output = np.zeros(output_length, dtype=np.float64)
        window_sum = np.zeros(output_length, dtype=np.float64)

        phase_acc = None
        prev_phase = None

        for frame_idx in range(num_frames):
            in_start = frame_idx * hop_analysis
            frame = padded[in_start:in_start + n_fft] * window
            spectrum = np.fft.rfft(frame)
            magnitude = np.abs(spectrum)
            phase = np.angle(spectrum)

            if prev_phase is None:
                phase_acc = phase.copy()
            else:
                delta_phase = phase - prev_phase - phase_advance
                delta_phase = delta_phase - 2.0 * np.pi * np.round(delta_phase / (2.0 * np.pi))
                true_freq = phase_advance + delta_phase
                phase_acc += true_freq * stretch_factor

            prev_phase = phase
            reconstructed_spectrum = magnitude * np.exp(1j * phase_acc)
            reconstructed_frame = np.fft.irfft(reconstructed_spectrum) * window

            out_start = frame_idx * hop_synthesis
            output[out_start:out_start + n_fft] += reconstructed_frame
            window_sum[out_start:out_start + n_fft] += window ** 2

        non_zero = window_sum > 1e-8
        output[non_zero] /= window_sum[non_zero]

        # Trim padding to match expected stretched length
        trim_start = n_fft // 2
        expected_len = int(round(len(channel_data) * stretch_factor))
        trimmed = output[trim_start:trim_start + expected_len]
        return trimmed

    def _pitch_shift_channel(self, channel_data, semitones):
        """Shifts pitch by exact semitones without altering track tempo or length."""
        if semitones == 0:
            return channel_data.copy()

        pitch_ratio = 2.0 ** (semitones / 12.0)

        # Step 1: Time-stretch by pitch_ratio
        stretched = self._phase_vocoder_time_stretch(channel_data, pitch_ratio)

        # Step 2: Resample back to the original sample count
        target_length = len(channel_data)
        shifted = resample(stretched, target_length)
        return shifted

    def transpose_mp3(self, input_path, output_path, target_key, bitrate="320k"):
        """
        Detects the key of input_path, calculates the shortest semitone shift
        to target_key, transposes the audio, and exports to output_path.
        """
        target_index, target_mode = self._normalize_key_input(target_key)
        samples, sample_rate, _ = self._load_mp3(input_path)

        detected_index, detected_mode, detected_name, confidence = self.detect_key(samples, sample_rate)

        # Calculate shortest semitone distance (-6 to +6 semitones)
        semitone_shift = (target_index - detected_index) % 12
        if semitone_shift > 6:
            semitone_shift -= 12

        print(f"Detected Key     : {detected_name} (Confidence: {confidence:.2f})")
        print(f"Target Key       : {self.NOTE_NAMES[target_index]} {target_mode}")
        print(f"Semitone Shift   : {semitone_shift:+d} semitones")

        num_channels = samples.shape[1]
        transposed_channels = []

        for ch in range(num_channels):
            shifted_ch = self._pitch_shift_channel(samples[:, ch], semitone_shift)
            transposed_channels.append(shifted_ch)

        transposed_audio = np.column_stack(transposed_channels)

        # Prevent clipping while maintaining loudness
        peak = np.max(np.abs(transposed_audio))
        if peak > 0.99:
            transposed_audio = (transposed_audio / peak) * 0.99

        # Convert back to 16-bit PCM for MP3 export
        pcm_int16 = np.int16(transposed_audio * 32767.0)
        if num_channels > 1:
            interleaved = pcm_int16.flatten()
        else:
            interleaved = pcm_int16.ravel()

        exported_segment = AudioSegment(
            interleaved.tobytes(),
            frame_rate=sample_rate,
            sample_width=2,
            channels=num_channels
        )

        exported_segment.export(output_path, format="mp3", bitrate=bitrate)
        print(f"Saved Output     : {output_path}")

        return {
            "detected_key": detected_name,
            "target_key": f"{self.NOTE_NAMES[target_index]} {target_mode}",
            "semitone_shift": semitone_shift,
            "confidence": confidence
        }


# Example Usage
if __name__ == "__main__":
    transposer = MusicalKeyTransposer()

    # Use Android storage path on Pydroid 3 (e.g., "/storage/emulated/0/Download/song.mp3")
    # or Windows path on Windows 11 (e.g., r"C:\Users\Name\Music\song.mp3")
    input_file = "input_track.mp3"
    output_file = "transposed_track.mp3"

    if os.path.exists(input_file):
        transposer.transpose_mp3(
            input_path=input_file,
            output_path=output_file,
            target_key="G Minor"
        )
    else:
        print(f"Place an MP3 at '{input_file}' or update the path to run.")
