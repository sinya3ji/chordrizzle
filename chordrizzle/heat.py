"""Stop training when the machine gets hot, or when nobody is measuring.

Reads the last line of a CSV written by a separate monitor, with at least the columns
ts (local time, YYYY-MM-DD HH:MM:SS), cpu_pkg, cpu_max_core and gpu in degrees Celsius.
"""
import time


class HeatGuard:
    def __init__(self, path, cpu=85.0, gpu=80.0, strikes=2, stale=60.0, every=10.0, clock=time.time):
        self.path, self.cpu, self.gpu, self.strikes, self.stale, self.every, self.clock = path, cpu, gpu, strikes, stale, every, clock
        self.hot, self.seen, self.checked = 0, None, None
        self.started = clock()
        self.valid_at = None
        self.top = {"cpu": 0.0, "gpu": 0.0}

    def read(self):
        """(time, cpu, gpu) from the newest complete line, or None if it cannot be read."""
        try:
            with open(self.path, "rb") as f:
                names = f.readline().decode().strip().split(",")
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                lines = [x for x in f.read().decode(errors="replace").split("\n")[:-1] if x.strip()]
            row = dict(zip(names, lines[-1].split(",")))
            at = time.mktime(time.strptime(row["ts"], "%Y-%m-%d %H:%M:%S"))
            return at, max(float(row["cpu_pkg"]), float(row["cpu_max_core"])), float(row["gpu"])
        except (OSError, ValueError, KeyError, IndexError):
            return None

    def check(self, force=False):
        """None while everything is fine, otherwise the reason to stop. Cheap to call at every step."""
        now = self.clock()
        if not force and self.checked is not None and now - self.checked < self.every:
            return None
        self.checked = now
        row = self.read()
        if row:
            at, cpu, gpu = row
            self.valid_at = at
            if at != self.seen:  # the same line never counts twice
                self.seen = at
                self.top = {"cpu": max(self.top["cpu"], cpu), "gpu": max(self.top["gpu"], gpu)}
                self.hot = self.hot + 1 if cpu >= self.cpu or gpu >= self.gpu else 0
                if self.hot >= self.strikes:
                    return f"too hot: cpu {cpu:.0f}, gpu {gpu:.0f}"
        if now - (self.valid_at if self.valid_at is not None else self.started) > self.stale:
            return f"no temperature reading for {self.stale:.0f} s"
        return None
