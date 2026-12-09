import os
import colorsys
import numpy as np
from PIL import Image

class NoteSequenceImageGenerator:
    """
    Prompts the user to enter 16 musical notes from the 1-octave
    Blue-Start chromatic scale (C4 to B4) and generates a lossless PNG
    where each note plays for 0.5 seconds in BlueSpectrumSonifier.
    Designed for Pydroid 3 on Android.
    """

    NOTE_TO_SEMITONE = {
        "C"  : 0,  "C4"  : 0,
        "C#" : 1,  "C#4" : 1,  "DB" : 1,  "DB4" : 1,
        "D"  : 2,  "D4"  : 2,
        "D#" : 3,  "D#4" : 3,  "EB" : 3,  "EB4" : 3,
        "E"  : 4,  "E4"  : 4,
        "F"  : 5,  "F4"  : 5,
        "F#" : 6,  "F#4" : 6,  "GB" : 6,  "GB4" : 6,
        "G"  : 7,  "G4"  : 7,
        "G#" : 8,  "G#4" : 8,  "AB" : 8,  "AB4" : 8,
        "A"  : 9,  "A4"  : 9,
        "A#" : 10, "A#4" : 10, "BB" : 10, "BB4" : 10,
        "B"  : 11, "B4"  : 11,
    }

    DISPLAY_NOTES = [
        ("C4",  "261.63 Hz", "Pure Blue"),
        ("C#4", "277.18 Hz", "Blue-Cyan"),
        ("D4",  "293.66 Hz", "Cyan"),
        ("D#4", "311.13 Hz", "Cyan-Green"),
        ("E4",  "329.63 Hz", "Pure Green"),
        ("F4",  "349.23 Hz", "Yellow-Green"),
        ("F#4", "369.99 Hz", "Pure Yellow"),
        ("G4",  "392.00 Hz", "Pure Orange"),
        ("G#4", "415.30 Hz", "Pure Red"),
        ("A4",  "440.00 Hz", "Rose-Red"),
        ("A#4", "466.16 Hz", "Magenta"),
        ("B4",  "493.88 Hz", "Violet-Blue"),
    ]

    def __init__(
        self,
        width=256,
        note_duration_sec=0.5,
        sequence_length=16,
        spectral_row_ms=45
    ):
        self.width = width
        self.note_duration_sec = note_duration_sec
        self.sequence_length = sequence_length
        self.spectral_row_ms = spectral_row_ms

    def _semitone_to_rgb(self, semitone):
        """
        Converts a semitone offset (0-11) above Pure Blue (240 deg)
        back into an exact (R, G, B) uint8 color tuple.
        """
        blue_shifted_hue = (semitone % 12) / 12.0
        blue_anchor = 4.0 / 6.0
        standard_hue = (blue_anchor - blue_shifted_hue) % 1.0
        r, g, b = colorsys.hsv_to_rgb(standard_hue, 1.0, 1.0)
        return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))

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

    def prompt_for_notes(self):
        """
        Displays the 12 available Blue-Start notes and prompts the user
        to enter 16 notes sequentially.
        """
        print("Available Blue-Start Notes (1 Octave) :")
        print("-" * 48)
        for note_name, freq, color_label in self.DISPLAY_NOTES:
            print(f"  {note_name:<4} | {freq:<10} | {color_label}")
        print("-" * 48)
        print(f"Enter {self.sequence_length} notes one by one (e.g., C4, E4, G4, or C, F#, Bb) :\n")

        chosen_notes = []
        while len(chosen_notes) < self.sequence_length:
            step = len(chosen_notes) + 1
            raw = input(f"  Note [{step:02d}/{self.sequence_length}] : ").strip().upper()
            if raw in self.NOTE_TO_SEMITONE:
                semitone = self.NOTE_TO_SEMITONE[raw]
                canonical_name = self.DISPLAY_NOTES[semitone][0]
                chosen_notes.append((canonical_name, semitone))
            else:
                print("    Invalid note. Enter one of: C, C#, Db, D, D#, Eb, E, F, F#, Gb, G, G#, Ab, A, A#, Bb, B")

        return chosen_notes

    def build_sequence_image(self, note_sequence, filename="custom_16_note_sequence.png"):
        """
        Generates and saves the lossless horizontal-band PNG image for
        the given list of (note_name, semitone) pairs.
        """
        rows_per_note = max(1, int(round((self.note_duration_sec * 1000.0) / self.spectral_row_ms)))
        total_height = len(note_sequence) * rows_per_note
        img_array = np.zeros((total_height, self.width, 3), dtype=np.uint8)

        for idx, (_, semitone) in enumerate(note_sequence):
            y_start = idx * rows_per_note
            y_end = y_start + rows_per_note
            img_array[y_start:y_end, :] = self._semitone_to_rgb(semitone)

        out_path = self._get_output_path(filename)
        Image.fromarray(img_array, mode="RGB").save(out_path, format="PNG")

        actual_note_sec = (rows_per_note * self.spectral_row_ms) / 1000.0
        return {
            "output_path"   : out_path,
            "dimensions"    : f"{self.width}x{total_height}",
            "rows_per_note" : rows_per_note,
            "note_sec"      : round(actual_note_sec, 3),
            "total_sec"     : round(actual_note_sec * len(note_sequence), 2),
            "sequence"      : [n[0] for n in note_sequence]
        }

if __name__ == "__main__":
    seq_gen = NoteSequenceImageGenerator(
        width=256,
        note_duration_sec=0.5,
        sequence_length=16,
        spectral_row_ms=45
    )

    notes = seq_gen.prompt_for_notes()
    result = seq_gen.build_sequence_image(notes)

    print("\nGenerated Sequence PNG :")
    print("-" * 48)
    print(f"  File       : {result['output_path']}")
    print(f"  Dimensions : {result['dimensions']} ({result['rows_per_note']} rows = {result['note_sec']}s/note)")
    print(f"  Duration   : {result['total_sec']}s")
    print(f"  Notes      : {' -> '.join(result['sequence'])}")
