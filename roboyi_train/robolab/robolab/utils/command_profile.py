"""Engine-independent timed velocity commands for policy demonstrations."""

import json
import math
from pathlib import Path


class CommandProfile:
    def __init__(self, path):
        self.path = Path(path)
        self.segments = json.loads(self.path.read_text())
        if not isinstance(self.segments, list) or not self.segments:
            raise ValueError("A command profile must contain a nonempty list of segments")
        previous_end = 0.0
        for segment in self.segments:
            end = float(segment["end_s"])
            values = [float(segment.get(key, 0.0)) for key in ("vx", "vy", "wz")]
            if not all(math.isfinite(value) for value in [end, *values]) or end <= previous_end:
                raise ValueError("Command profile times must increase and all values must be finite")
            previous_end = end

    def at(self, seconds):
        for segment in self.segments:
            if seconds < float(segment["end_s"]) - 1e-9:
                return segment
        return self.segments[-1]
