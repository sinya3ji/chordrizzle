"""Render notes with an SFZ piano through pysfizz (44.1 kHz stereo)."""
import numpy as np
import pysfizz

SR = 44100
BLOCK = 256  # notes start at exact samples inside a block, so this only affects speed


class Piano:
    def __init__(self, sfz_path):
        self.synth = pysfizz.Synth(sample_rate=SR, block_size=BLOCK)
        if not self.synth.load_sfz_file(sfz_path):
            raise RuntimeError(f"could not load {sfz_path}")
        self.playable = set(self.synth.playable_keys)

    def render(self, notes, total_s):
        """notes: iterable of (start_s, end_s, pitch, velocity). Returns float32 (n, 2)."""
        core = self.synth._synth
        events = []
        for start, end, pitch, vel in notes:
            if pitch not in self.playable:
                raise ValueError(f"pitch {pitch} is outside the piano's range")
            # At equal times, note-off (0) must come before note-on (1).
            events.append((int(round(start * SR)), 1, int(pitch), int(vel)))
            events.append((int(round(end * SR)), 0, int(pitch), 0))
        events.sort()
        blocks = int(np.ceil(total_s * SR / BLOCK))
        left, right, i = [], [], 0
        for b in range(blocks):
            limit = (b + 1) * BLOCK
            while i < len(events) and events[i][0] < limit:
                at, kind, pitch, vel = events[i]
                delay = max(0, at - b * BLOCK)
                if kind:
                    core.note_on(delay, pitch, vel)
                else:
                    core.note_off(delay, pitch, 0)
                i += 1
            l, r = core.render_block()
            left.append(np.array(l, dtype=np.float32))
            right.append(np.array(r, dtype=np.float32))
        while core.get_num_active_voices() > 0:  # leave no ringing voices for the next render
            core.render_block()
        return np.stack([np.concatenate(left), np.concatenate(right)], axis=1)
