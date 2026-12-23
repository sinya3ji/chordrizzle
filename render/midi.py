"""Write played notes as a standard MIDI file."""
import mido

TICKS = 480


def write_midi(path, played, tempo):
    mid = mido.MidiFile(type=0, ticks_per_beat=TICKS)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    track.append(mido.Message("program_change", program=0))
    per_s = TICKS * tempo / 60
    events = []
    for start, end, pitch, vel, _ in played:
        events.append((round(start * per_s), 1, pitch, vel))
        events.append((round(end * per_s), 0, pitch, 0))
    now = 0
    for at, on, pitch, vel in sorted(events):
        track.append(mido.Message("note_on" if on else "note_off", note=pitch, velocity=vel, time=at - now))
        now = at
    mid.save(path)


def read_midi(path):
    """Back to [(start_s, end_s, pitch, velocity)]; used to check the files."""
    now, held, out = 0.0, {}, []
    for msg in mido.MidiFile(path):
        now += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            held[msg.note] = (now, msg.velocity)
        elif msg.type in ("note_off", "note_on") and msg.note in held:
            start, vel = held.pop(msg.note)
            out.append((start, now, msg.note, vel))
    if held:
        raise ValueError("unfinished notes in MIDI file")
    return sorted(out)
