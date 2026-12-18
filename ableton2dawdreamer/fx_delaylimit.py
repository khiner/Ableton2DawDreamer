"""Filter Delay and stereo-linked standard Limiter profiles."""

from functools import partial

from .runtime.parameters import division_ms
from .live_xml import DELAY_SIXTEENTHS, checked_tempo, flag, integer, number, require


def limiter(dev, tempo):
    require(dev, dict(Routing=0, Maximize="false", LegacySmoothing="false"))
    auto = flag(dev, "AutoRelease")
    return dict(kind="limiter", controls=dict(
        mode=integer(dev, "Mode", 2), lookahead=integer(dev, "Lookahead", 2),
        link=number(dev, "LinkAmount", 0, 1), auto_release=auto,
        gain_db=number(dev, "Gain", -24, 24), ceiling_db=number(dev, "Ceiling", -24, 0),
        release_ms=number(dev, "Release", 0.01, 3000.001),
    ))


def filter_delay(dev, tempo):
    read = partial(number, dev)
    active = [tap for tap in range(1, 4) if flag(dev, f"On{tap}")]

    def gain(key, high):
        level = read(key, 0, high)
        return 0 if level <= 0.000316228 else level

    def tap_controls(tap):
        if flag(dev, f"DelayTimeSwitch{tap}"):
            checked_tempo(tempo)
            division = f"BeatDelayEnum{tap}"
            index = integer(dev, division, len(DELAY_SIXTEENTHS) - 1)
            offset = read(f"BeatDelayOffset{tap}", -0.5, 0.5)
            milliseconds = division_ms(tempo, index) * (1 + offset)
            if not 1 <= milliseconds <= 5000:
                raise ValueError(f"FilterDelay/{division} resolves to {milliseconds:g} ms (requires 1 to 5000)")
        else:
            milliseconds = read(f"DelayTime{tap}", 1, 999)
        filter_on = flag(dev, f"FilterOn{tap}")
        controls = {
            "filter_on": filter_on,
            "milliseconds": milliseconds,
            "feedback": read(f"Feedback{tap}", 0, 0.95),
            "pan": read(f"Pan{tap}", -1, 1),
            "level": gain(f"Volume{tap}", 2),
        }
        if filter_on:
            controls.update(
                hz=read(f"MidFreq{tap}", 50, 18000),
                octaves=read(f"BandWidth{tap}", 0.5, 9),
            )
        return controls

    dry = gain("DryVolume", 1)
    if len(active) == 1:
        tap = active[0]
        return {"kind": "filter_delay", "controls": dict(tap_controls(tap), tap=tap, dry=dry)}

    controls = {"dry": dry}
    for tap in active:
        controls.update({f"{key}_{tap}": setting for key, setting in tap_controls(tap).items()})
    return {"kind": "filter_delay_multi", "controls": controls}


def delay_automation(dev, effect, tempo):
    """Keep the stepped beat division separate from the continuous time offset."""
    controls, lanes = effect["controls"], effect["automation"]
    filtered = dev.tag == "FilterDelay"
    if not any(key.startswith("sync_") for key in lanes):
        return

    def bind(suffix, index_path, offset_path):
        division, offset = "sync_division"+suffix, "sync_offset"+suffix

        def duration(index):
            if not 0 <= index < len(DELAY_SIXTEENTHS) or index != int(index):
                raise ValueError(f"invalid {dev.tag}/{index_path} value {index:g}")
            return min(10000, division_ms(tempo, int(index)))

        controls[division] = duration(integer(dev, index_path, len(DELAY_SIXTEENTHS) - 1))
        controls[offset] = number(dev, offset_path, -.5, .5)
        for point in lanes.get(division, ()):
            point[1] = duration(point[1])
        for point in lanes.get(offset, ()):
            if not -.5 <= point[1] <= .5:
                raise ValueError(f"{dev.tag}/{offset_path} outside -0.5 to 0.5")
            if filtered:
                # The Filter Delay offset lane stops at one-third below the division.
                point[1] = max(-1/3, point[1])
            else:
                point[1] = min(.333, max(-.333, point[1]))

    if filtered:
        for tap in range(1, 4):
            suffix = "" if controls.get("tap") == tap else f"_{tap}"
            if "sync_division"+suffix in lanes or "sync_offset"+suffix in lanes:
                bind(suffix, f"BeatDelayEnum{tap}", f"BeatDelayOffset{tap}")
    else:
        linked = flag(dev, "DelayLine_Link")
        for side, suffix in (("L", ""), ("R", "_right")):
            if linked or "sync_division"+suffix in lanes or "sync_offset"+suffix in lanes:
                bind(suffix, "DelayLine_SyncedSixteenth"+("L" if linked else side), "DelayLine_Offset"+side)
        if linked:
            controls["sync_linked"] = 1
