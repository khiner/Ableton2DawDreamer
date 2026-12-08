"""Translate saved Operator envelope stages and repeat divisions."""

OPERATOR_SYNC_BEATS = (1/12, 1/8, 1/6, 1/4, 1/3, 1/2, 2/3, 1, 4/3, 2, 4, 6, 8, 12, 16)
LEVEL_STAGES = ("Attack", "Decay", "Sustain", "Release")
SILENT_LEVEL = 0.000317


def stage_controls(read, base, *, label=str, shape=(("Slope", "Slope"),)):
    controls = {}
    for stage in ("Attack", "Decay", "Release"):
        prefix, key = base + stage, label(stage)
        controls[key] = read(prefix + "Time", 0, 60000) / 1000
        for field, suffix in shape:
            controls[key + suffix] = read(prefix + field, -1, 1)
    return controls


def stage_levels(read, base, minimum, maximum):
    for stage in LEVEL_STAGES:
        yield stage, read(base + stage + "Level", minimum, maximum)


def synced_seconds(division, tempo):
    return OPERATOR_SYNC_BEATS[division] * 60 / tempo
