"""Filter Delay and stereo-linked standard Limiter profiles."""

from functools import partial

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


def _sixteenth_milliseconds(tempo, division):
    return 15000 / tempo * DELAY_SIXTEENTHS[division]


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
            milliseconds = _sixteenth_milliseconds(tempo, index) * (1 + offset)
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


def filter_delay_automation(dev, effect, tempo):
    controls, lanes = effect["controls"], effect["automation"]
    taps = ((controls["tap"], ""),) if effect["kind"] == "filter_delay" else (
        (tap, f"_{tap}") for tap in range(1, 4)
    )
    for tap, suffix in taps:
        division = "sync_division" + suffix
        offset = "sync_offset" + suffix
        if division not in lanes and offset not in lanes:
            continue

        def duration(index):
            if not 0 <= index < len(DELAY_SIXTEENTHS) or index != int(index):
                raise ValueError(f"invalid FilterDelay/BeatDelayEnum{tap} value {index:g}")
            return min(10000, _sixteenth_milliseconds(tempo, int(index)))

        controls[division] = duration(integer(dev, f"BeatDelayEnum{tap}", len(DELAY_SIXTEENTHS) - 1))
        controls[offset] = number(dev, f"BeatDelayOffset{tap}", -.5, .5)
        for point in lanes.get(division, ()):
            point[1] = duration(point[1])
        for point in lanes.get(offset, ()):
            if not -.5 <= point[1] <= .5:
                raise ValueError(f"FilterDelay/BeatDelayOffset{tap} outside -0.5 to 0.5")
            # The current Live offset lane stops at one-third below the division.
            point[1] = max(-1/3, point[1])
