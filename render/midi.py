"""Write played notes as a standard MIDI file."""
import mido

from .drums import MIDI_KEYS

TICKS = 480


PIANO, FINGER_BASS, DRUM_CHANNEL = 0, 33, 9  # General MIDI


def write_midi(path, played, tempo, bass=(), drums=()):
    """The piano alone gives one track; bass and drums get a track and a channel of their own."""
    mid = mido.MidiFile(type=1 if bass or drums else 0, ticks_per_beat=TICKS)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    per_s = TICKS * tempo / 60
    fill(track, played, per_s, 0, PIANO)
    if bass:
        mid.tracks.append(fill(mido.MidiTrack(), bass, per_s, 1, FINGER_BASS))
    if drums:
        loud = {"main": 80, "soft": 55, "ghost": 35}
        hits = [(t, t + 0.1, MIDI_KEYS[kind], loud[level], kind) for kind, _, _, level, t in drums]
        mid.tracks.append(fill(mido.MidiTrack(), hits, per_s, DRUM_CHANNEL))
    mid.save(path)


def fill(track, played, per_s, channel, program=None):
    if program is not None:
        track.append(mido.Message("program_change", program=program, channel=channel))
    events = []
    for start, end, pitch, vel, _ in played:
        events.append((round(start * per_s), 1, pitch, vel))
        events.append((round(end * per_s), 0, pitch, 0))
    now = 0
    for at, on, pitch, vel in sorted(events):
        track.append(mido.Message("note_on" if on else "note_off", note=pitch, velocity=vel, time=at - now, channel=channel))
        now = at
    return track


def read_midi(path, channel=0):
    """Back to [(start_s, end_s, pitch, velocity)] of one channel; used to check the files."""
    now, held, out = 0.0, {}, []
    for msg in mido.MidiFile(path):
        now += msg.time
        if getattr(msg, "channel", channel) != channel:
            continue
        if msg.type == "note_on" and msg.velocity > 0:
            held[msg.note] = (now, msg.velocity)
        elif msg.type in ("note_off", "note_on") and msg.note in held:
            start, vel = held.pop(msg.note)
            out.append((start, now, msg.note, vel))
    if held:
        raise ValueError("unfinished notes in MIDI file")
    return sorted(out)
