# The rules, version by version

[繁體中文](rules.zh-TW.md)

The rule generator is in `rulegen/`. `generate(seed, version)` returns one eight-bar phrase,
and the same seed and version always give the same notes. Every version stays in the code, so
any phrase made with an older version can be rebuilt. A new version is added next to the old
ones; old values are never edited, and a test compares each old version with a stored
fingerprint.

Version 4 is the default. This page says what each version does. It does not say which one sounds best: that is a
matter of taste, and the versions exist so that they can be compared by ear.

| Version | Instruments | In one line |
|---|---|---|
| 1 | piano | The first complete set of rules |
| 2 | piano | Fewer melody shapes, calmer accompaniment, never transposed upwards |
| 3 | piano | More space at the start, softer melody against louder chords |
| 4 | piano and bass | Version 3 with a bass player; the piano leaves its low notes out |
| 5 | piano and bass | Version 4 with a new melody: phrases may start early and are held over bar lines |
| 6 | piano and bass | Version 5 with the melody notes spread over both bars of a phrase |

## What all versions share

- **Length and grid.** Eight bars of 4/4. A bar has 48 steps, so a beat is 12 steps and a
  sixteenth note is 3.
- **Key.** Everything is written in C major or A minor using only the seven notes of that
  scale, then moved down (or, in version 1, up) by a few semitones as a whole. A note outside
  the scale cannot appear.
- **Chords.** One chord per bar from a loop of two or four chords. There are 20 loops, all of
  them common, generic progressions, and 11 seventh, ninth and sixth chords (`rulegen/theory.py`).
- **Right-hand shapes.** Each chord has several close shapes inside a fixed range. One shape
  per chord is chosen so that the hand moves little around the whole loop, including the
  return to the first chord.
- **Melody rhythm.** A phrase is four two-bar parts. Each part is a phrase (A or B), an
  ending (E), or left to the chords ("."). The rhythm of a part comes from a short list of
  hand-written two-bar cells.
- **Melody pitches.** Each part has a contour (arch, rise, fall, ...). Pitches are drawn from
  a probability model over the whole part at once (forward filtering, backward sampling), so
  the line knows where it is going. The costs prefer steps over leaps, notes that fit the
  chord on long notes, an ending on a stable note, and no semitone against the chord.
- **Redrawing.** A melody that breaks a limit (a leap of more than 7 semitones, too many
  leaps, too many repeated notes, a range that is too narrow or too wide) is drawn again. The
  rule is the same for every seed, and the number of tries is recorded.
- **Tempo and feel.** 68 to 80 beats per minute, with a swing of 0.50 (straight) to 0.57.
- **Performance.** Swing, small timing drift, rolled chords, the pedal and a soft closing
  chord are added afterwards by `render/perform.py`. They are not part of what a rule version
  writes, and they are applied in the same way to rule phrases and model phrases.

## Version 1

The starting point.

- Melody contours: phrase A is an arch, a rise, a wave or a dip; phrase B is a fall, an arch,
  a wave or a rise.
- Forms: `ABAE`, `A.AE`, `.ABE` or `AB.E`.
- Accompaniment: one of five patterns per phrase (`hold`, `late`, `push`, `broken`, `rock`),
  with a second pattern in bars 3–4 and 7–8. The piano plays its own bass notes with the left
  hand. Chord echoes that would land next to a melody note are left out.
- Transposition: from 5 semitones down to 4 up, as far as the melody and the bass stay in
  their ranges.
- Basic key velocities: bass 42, chords 37, melody 60.

## Version 2

Three changes to version 1.

1. **Direction.** Phrase A always goes up and comes back (arch); phrase B always climbs
   (rise); the ending comes home.
2. **Accompaniment.** Only `hold` and `broken` remain: chords are held or unfold one note at a
   time. The patterns that bounce between bass and chord are gone.
3. **Register.** The phrase is never transposed upwards.

## Version 3

Two changes to version 2.

1. **Space.** Only the forms `.ABE` and `A.AE` are used, so two of the first four bars are
   left to the chords.
2. **Balance.** Chords and bass are a little louder (47 and 47), the melody a little softer
   (57). Chord notes that start together with a melody note are played 4 softer, so the two
   never pile up.

## Version 4

Version 3 with a bass player next to the piano (`rulegen/bass.py`).

- The form is always `.ABE`: the first two bars belong to the chords.
- The piano leaves out its own low notes; the bass has that register to itself.
- **Bass line.** Every bar starts on the root of its chord. Two to four of the eight bars add
  one more note: the root again, the fifth, the octave, or a scale step that leads into the
  next chord. A bar in which the melody has four or more notes gets no extra note, and the
  extra note is less likely the busier the melody is. The last bar is one long root.
- **Bass range.** The line stays low (MIDI 26 to 41 as heard), and moves at most 10 semitones
  to the next note, except for the octave above a root.
- **No rubbing.** The bass avoids a note a semitone away from a piano note that is still
  sounding, and the melody avoids the note a semitone above the root the bass is holding.
- The bass draws from its own random stream, so changing the bass rules leaves the piano part
  of every seed as it is.

## Version 5

Version 5 takes the whole of version 4 for the same seed — chords, piano accompaniment, bass
line, tempo, swing and key — and writes only a new melody over it. The two versions can
therefore be compared on their melodies alone.

- The first note of a bar may start half a beat or a whole beat before the bar line (half of
  the time) and is held across it. It still ends where it would have ended.
- A note that starts in the last beat and is held over the bar line belongs to the chord of
  the next bar and has to fit it.
- Per phrase, two to four notes are held over a bar line, and at least one two-bar part starts
  early. The very first melody note is never moved: the opening bars stay with the chords.
- The new melody may not strike a key the piano strikes at the same moment, may not crowd a
  chord echo or sit just beside an extra bass note, and may not rub against the bass.

## Version 6

Version 5 with different rhythm cells: every cell has notes in both of its two bars, a beat or
two apart, instead of one burst of notes followed by a long wait. After the opening, no bar is
left without a melody note.

## Checks

`rulegen/limits.py` holds the hard limits every phrase has to meet. They are checked after
the phrase has been performed, so they see what is actually heard: `problems()` for the piano,
`bass_problems()` for the bass line, and `melody_problems()` for the melodies of versions 5
and 6. A phrase that fails is never repaired or thrown away by hand; a failure means the
rules need fixing. The full list is in [how-it-works.md](how-it-works.md#checks).

## Where the rules come from

No third-party recording, MIDI file, score or transcription is used as training data or as
material, and no phrase reproduces an existing piece of music. The design direction — what
to try next, and what to leave out — was informed by listening to lofi music in general and
by measurements of it. The ranges, chances and velocities written in the rules are ordinary
arranging practice and values found by trial and error with this generator.
