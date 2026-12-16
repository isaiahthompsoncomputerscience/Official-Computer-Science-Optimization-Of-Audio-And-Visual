import math
import os
import struct
import wave


class PleasantHarmonicSequenceGenerator:
    """
    Pure-Python audio sequence generator for Pydroid 3 (Android).
    Generates any Major or Minor chord in the exact contour and inversion:
    Line 1: 5th -> Upper Octave Root -> 3rd -> Lower Root (e.g., G4 -> C5 -> E4 -> C4, 0.5s each = 2.00s)
    Optional Line 2: Root -> 3rd -> 5th -> Upper Octave Root in the next octave up (e.g., C5 -> E5 -> G5 -> C6, 0.25s each = 1.00s, repeated twice = 2.00s)
    Optional Line 3: 2.00s whole note (Perfect 8th above Line 1's 1st note, e.g., G5) = 2.00s
    Uses four even harmonic levels (20%, 8%, 4%, 2%) and duration-scaled exponential decay.
    """

    def __init__(
        self,
        root_note="C",
        chord_type="major",
        base_octave=4,
        include_line2=False,
        include_line3=False,
        sample_rate=44100,
        note_duration=0.5,
        master_volume=0.85,
        output_filename=None,
    ):
        self.root_note = root_note.strip().capitalize()
        self.chord_type = chord_type.strip().lower()
        self.base_octave = int(base_octave)
        self.include_line2 = bool(include_line2)
        self.include_line3 = bool(include_line3)
        self.sample_rate = sample_rate
        self.note_duration = note_duration
        self.master_volume = master_volume

        # Semitone offsets from C within an octave
        self.pitch_classes = {
            "C": 0,
            "C#": 1,
            "Db": 1,
            "D": 2,
            "D#": 3,
            "Eb": 3,
            "E": 4,
            "F": 5,
            "F#": 6,
            "Gb": 6,
            "G": 7,
            "G#": 8,
            "Ab": 8,
            "A": 9,
            "A#": 10,
            "Bb": 10,
            "B": 11,
        }

        if self.root_note not in self.pitch_classes:
            raise ValueError(
                f"Unsupported root note '{root_note}'. Choose from: {list(self.pitch_classes.keys())}"
            )

        if self.chord_type not in ("major", "minor"):
            raise ValueError("chord_type must be 'major' or 'minor'.")

        if output_filename is None:
            safe_root = self.root_note.replace("#", "sharp")
            lines_tag = ""
            if self.include_line2:
                lines_tag += "_L2"
            if self.include_line3:
                lines_tag += "_L3"
            output_filename = (
                f"{safe_root}{self.base_octave}_{self.chord_type}{lines_tag}_harmonics.wav"
            )

        self.output_path = self._resolve_output_path(output_filename)

        # Build Line 1 (G4 -> C5 -> E4 -> C4 for C4 major), optional Line 2, and optional Line 3
        self.sequence = self._build_chord_sequence()
        self.line2_sequence = self._build_line2_sequence() if self.include_line2 else []
        self.line3_sequence = self._build_line3_sequence() if self.include_line3 else []

        # Four even harmonic levels: (harmonic_multiplier, initial_weight, base_decay_tau_seconds)
        # Fundamental (1 * f0) is at 1.0 (100%)
        # Harmonic Level 1 (2 * f0) = 20% (0.20)
        # Harmonic Level 2 (4 * f0) = 8%  (0.08)
        # Harmonic Level 3 (6 * f0) = 4%  (0.04)
        # Harmonic Level 4 (8 * f0) = 2%  (0.02)
        self.harmonic_levels = [
            (2, 0.20, 0.35),
            (4, 0.08, 0.20),
            (6, 0.04, 0.10),
            (8, 0.02, 0.05),
        ]

    def _resolve_output_path(self, filename):
        """Resolves path to Android/Pydroid3 Documents directory if available."""
        android_docs = "/storage/emulated/0/Documents"
        if os.path.isdir(android_docs):
            return os.path.join(android_docs, filename)
        return os.path.abspath(filename)

    def _midi_to_hz(self, midi_note):
        """Converts a MIDI note number to frequency in Hz (A4 = MIDI 69 = 440.0 Hz)."""
        return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))

    def _midi_to_name(self, midi_note):
        """Converts a MIDI note number back into a readable note name with octave."""
        note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        octave = (midi_note // 12) - 1
        name = note_names[midi_note % 12]
        return f"{name}{octave}"

    def _get_root_and_third(self):
        """Returns root MIDI number and major/minor third semitone offset."""
        root_midi = (self.base_octave + 1) * 12 + self.pitch_classes[self.root_note]
        third_offset = 4 if self.chord_type == "major" else 3
        return root_midi, third_offset

    def _build_chord_sequence(self):
        """
        Line 1 (G4 -> C5 -> E4 -> C4 when root_note='C', chord_type='major', base_octave=4):
        1. Fifth (+7 semitones) for 0.5s -> G4
        2. Upper Octave Root (+12 semitones) for 0.5s -> C5
        3. Third (+4 semitones for major, +3 semitones for minor) for 0.5s -> E4
        4. Lower Root (+0 semitones) for 0.5s -> C4
        """
        root_midi, third_offset = self._get_root_and_third()

        intervals = [
            7,             # G4 (for C4)
            12,            # C5 (for C4)
            third_offset,  # E4 (for C4 major)
            0,             # C4 (for C4)
        ]

        sequence = []
        for offset in intervals:
            midi_val = root_midi + offset
            sequence.append(
                (self._midi_to_name(midi_val), self._midi_to_hz(midi_val), self.note_duration)
            )
        return sequence
    def _build_line2_sequence(self):
        """
        Optional Line 2 (0.25s each = 1.00s arpeggio, repeated twice across 2.00s):
        Starts in the next octave up (e.g., C5 -> E5 -> G5 -> C6):
        1. 0.25s Root (+12) -> C5
        2. 0.25s Major or Minor 3rd (+12 + third_offset) -> E5
        3. 0.25s Perfect 5th (+19) -> G5
        4. 0.25s Next Octave Root (+24) -> C6
        """
        root_midi, third_offset = self._get_root_and_third()
        next_octave_root = root_midi + 12

        intervals = [
            0,             # C5
            third_offset,  # E5
            7,             # G5
            12,            # C6
        ]

        sequence = []
        for offset in intervals:
            midi_val = next_octave_root + offset
            sequence.append(
                (self._midi_to_name(midi_val), self._midi_to_hz(midi_val), 0.25)
            )
        return sequence

    def _build_line3_sequence(self):
        """
        Optional Line 3:
        1. 2.00s note a perfect 8th (+12 semitones) above the 1st note of Line 1 (G4 + 12 = G5)
        """
        root_midi, _ = self._get_root_and_third()
        first_note_midi = root_midi + 7
        octave_above_first_midi = first_note_midi + 12

        return [
            (
                self._midi_to_name(octave_above_first_midi),
                self._midi_to_hz(octave_above_first_midi),
                2.0,
            ),
        ]

    def _compute_envelope(self, sample_index, total_samples):
        """
        Applies an 8 ms raised-cosine attack and 12 ms release envelope
        to prevent clicks or pops at note boundaries.
        """
        attack_samples = int(0.008 * self.sample_rate)
        release_samples = int(0.012 * self.sample_rate)

        if sample_index < attack_samples:
            progress = sample_index / float(attack_samples)
            return 0.5 * (1.0 - math.cos(math.pi * progress))
        elif sample_index > (total_samples - release_samples):
            remaining = total_samples - sample_index
            progress = max(0.0, remaining / float(release_samples))
            return 0.5 * (1.0 - math.cos(math.pi * progress))
        else:
            return 1.0

    def generate_note_samples(self, fundamental_hz, duration=None):
        """
        Synthesizes normalized floating-point samples [-1.0, 1.0] for one note
        or rest using the fundamental plus four even harmonic levels.
        """
        if duration is None:
            duration = self.note_duration

        total_samples = int(round(self.sample_rate * duration))

        if fundamental_hz is None:
            return [0.0] * total_samples

        two_pi = 2.0 * math.pi
        duration_scale = duration / 0.5

        # Calculate normalization factor so summed harmonics never exceed 1.0
        max_possible_amplitude = 1.0 + sum(weight for _, weight, _ in self.harmonic_levels)
        norm_scale = 1.0 / max_possible_amplitude

        samples = []
        for i in range(total_samples):
            t = i / float(self.sample_rate)
            envelope = self._compute_envelope(i, total_samples)

            # Fundamental frequency (100% base weight with full sustain)
            value = math.sin(two_pi * fundamental_hz * t)

            # Add the four even harmonic levels with duration-proportional decay
            for multiplier, weight, base_tau in self.harmonic_levels:
                tau = base_tau * duration_scale
                harmonic_freq = fundamental_hz * multiplier
                harmonic_decay = math.exp(-t / tau)
                value += (weight * harmonic_decay) * math.sin(two_pi * harmonic_freq * t)

            samples.append(value * envelope * norm_scale)

        return samples

    def _render_line(self, note_events, target_length):
        """Renders a sequence of (name, hz, duration) events and matches target_length."""
        pattern_samples = []
        for _, freq, dur in note_events:
            pattern_samples.extend(self.generate_note_samples(freq, dur))

        if not pattern_samples:
            return [0.0] * target_length

        line_samples = []
        while len(line_samples) < target_length:
            line_samples.extend(pattern_samples)

        return line_samples[:target_length]

    def render_bar_samples(self):
        """Generates unnormalized mixed samples for this single 2.00s chord bar."""
        line1_samples = []
        for _, freq, dur in self.sequence:
            line1_samples.extend(self.generate_note_samples(freq, dur))

        total_length = len(line1_samples)
        mixed_samples = list(line1_samples)

        if self.include_line2:
            line2_samples = self._render_line(self.line2_sequence, total_length)
            for i in range(total_length):
                mixed_samples[i] += line2_samples[i]

        if self.include_line3:
            line3_samples = self._render_line(self.line3_sequence, total_length)
            for i in range(total_length):
                mixed_samples[i] += line3_samples[i]

        return mixed_samples

    def _write_samples_to_wav(self, samples, filepath):
        """Peak-normalizes samples to master_volume and writes a 16-bit mono PCM WAV file."""
        peak = max((abs(s) for s in samples), default=1.0)
        scale = (self.master_volume / peak) if peak > 0.0 else 0.0

        with wave.open(filepath, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)  # 16-bit PCM
            wav_file.setframerate(self.sample_rate)

            packed_frames = bytearray()
            for sample in samples:
                clamped = max(-1.0, min(1.0, sample * scale))
                pcm_int = int(round(clamped * 32767.0))
                packed_frames.extend(struct.pack("<h", pcm_int))

            wav_file.writeframes(packed_frames)

        return filepath

    def build_wav(self):
        """Builds and writes this single chord bar to a 16-bit mono PCM WAV file."""
        mixed_samples = self.render_bar_samples()
        return self._write_samples_to_wav(mixed_samples, self.output_path)

    def build_progression_wav(self, chords, output_filename="chord_progression.wav"):
        """
        Chains multiple (root_note, chord_type, base_octave) tuples into one continuous WAV file.
        Inherits sample_rate, note_duration, master_volume, include_line2, and include_line3.
        """
        all_samples = []
        for chord_spec in chords:
            root = chord_spec[0]
            quality = chord_spec[1]
            octave = chord_spec[2] if len(chord_spec) > 2 else self.base_octave

            bar_gen = PleasantHarmonicSequenceGenerator(
                root_note=root,
                chord_type=quality,
                base_octave=octave,
                include_line2=self.include_line2,
                include_line3=self.include_line3,
                sample_rate=self.sample_rate,
                note_duration=self.note_duration,
                master_volume=self.master_volume,
            )
            all_samples.extend(bar_gen.render_bar_samples())

        out_path = self._resolve_output_path(output_filename)
        return self._write_samples_to_wav(all_samples, out_path)


if __name__ == "__main__":
    # C Major: Line 1 = G4 -> C5 -> E4 -> C4 (0.5s each)
    gen = PleasantHarmonicSequenceGenerator(
        root_note="Bb",
        chord_type="major",
        base_octave=4,
        include_line2=True,
        include_line3=True,
    )
    print("Line 1:", [(n, round(f, 3) if f else None, d) for n, f, d in gen.sequence])
    print("Line 2 (repeats x2):", [(n, round(f, 3) if f else None, d) for n, f, d in gen.line2_sequence])
    print("Line 3:", [(n, round(f, 3) if f else None, d) for n, f, d in gen.line3_sequence])
    print("Single Bar Saved:", gen.build_wav())
