"""Apply embedded Groove Pool patterns in MIDI clip time."""

from bisect import bisect_right
from functools import cache
from math import floor, isfinite
from random import Random

from .live_xml import enabled_notes, integer, number


MAX_AMOUNT = 1.3125


def groove_pool(live, amount):
    """Read each assigned pattern once, leaving unused pool entries alone."""
    pool = {g.get("Id"): g for g in live.findall("GroovePool/Grooves/Groove")}

    @cache
    def lookup(groove_id):
        if groove_id not in pool:
            raise ValueError(f"missing Groove Pool entry {groove_id}")
        return Groove(pool[groove_id], amount / 100)

    return lookup


class Groove:
    def __init__(self, node, amount):
        if not 0 <= amount <= MAX_AMOUNT:
            raise ValueError("invalid global groove amount")
        self.divisions = (1, 2, 3, 4, 6, 8)[integer(node, "Grid", 5)]
        self.quantize = number(node, "QuantizationAmount", 0, 100) / 100
        self.timing = number(node, "TimingAmount", 0, 100) / 100 * amount
        self.velocity = number(node, "VelocityAmount", -100, 100) / 100 * amount
        self.jitter = number(node, "RandomAmount", 0, 100) / 100 * amount**2

        pattern = node.find("Clip/Value/MidiClip")
        if pattern is None:
            raise ValueError("missing Groove MIDI pattern")
        start = number(pattern, "Loop/LoopStart")
        length = number(pattern, "Loop/LoopEnd") - start
        if length <= 0 or not isfinite(length * self.divisions):
            raise ValueError("invalid Groove loop")
        self.size = max(1, round(length * self.divisions))

        # Each subdivision takes the nearest hit on C1. Empty steps keep
        # the previous accent, but return to straight timing.
        self.offsets = {}
        self.accents = {}
        for pitch, note in enabled_notes(pattern):
            if pitch != 36:
                continue
            beat = float(note.attrib["Time"]) - start
            vel = float(note.attrib["Velocity"])
            if not isfinite(beat * self.divisions) or not 1 <= vel <= 127:
                raise ValueError("invalid Groove note")
            i = floor(beat * self.divisions + .5)
            delta = beat - i / self.divisions
            if 0 <= i < self.size and abs(delta) < abs(self.offsets.get(i, 1)):
                self.offsets[i] = delta
                self.accents[i] = vel / 127
        self.hits = sorted(self.accents)
        if all(v == 1 for v in self.accents.values()):
            self.velocity = 0

        # Random timing needs room on both sides even at maximum global amount.
        if self.jitter:
            self.spacing = 1 / (MAX_AMOUNT * self.divisions)
            closest = min((self._gap(i) for hit in self.hits for i in (hit - 1, hit)), default=self.spacing)
            self.limit = (3 * self.spacing + closest) / 4

    def _gap(self, i):
        return self.spacing + self.offsets.get((i + 1) % self.size, 0) - self.offsets.get(i % self.size, 0)

    def apply(self, pitch, beat, duration, velocity, seed, loop_start):
        def step(i):
            slot = i % self.size
            offset = self.timing * self.offsets.get(slot, 0)
            if self.jitter:
                # One displacement per pitch and grid point, stable across loop passes.
                room = max(0, min(self.limit, self._gap(i - 1), self._gap(i)))
                random = Random(f"{seed}:{pitch}:{slot}").uniform(-.5, .5) * room * self.jitter
                offset += max(0, random) if i / self.divisions == loop_start else random
            return offset

        def interpolate(t, field):
            pos = t * self.divisions
            i = floor(pos)
            a, b = field(i), field(i + 1)
            return a + (pos - i) * (b - a)

        def accent(i):
            prev = bisect_right(self.hits, i % self.size) - 1
            return self.accents[self.hits[prev]]

        # Quantize the attack, then warp both endpoints independently.
        nearest = floor(beat * self.divisions + .5) / self.divisions
        beat += (nearest - beat) * self.quantize
        attack = interpolate(beat, step)
        release = interpolate(beat + duration, step)
        if self.velocity:
            weight = interpolate(beat, accent)
            attenuation = 1 - weight if self.velocity > 0 else weight
            velocity *= 1 - abs(self.velocity) * attenuation
        return beat + attack, max(1e-6, duration + release - attack), max(1, velocity)
