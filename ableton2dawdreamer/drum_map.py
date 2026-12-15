"""Resolve SFZ drum regions into pads, pedal ranges and sample takes."""

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re

from .runtime.sfz_files import read_sfz


_REGION = set("""
    sample lokey hikey pitch_keycenter pitch_keytrack transpose tune offset end
    lovel hivel xfin_lovel xfin_hivel xfout_lovel xfout_hivel xf_velcurve
    volume amplitude pan amp_veltrack loop_mode loop_start loop_end ampeg_attack ampeg_release ampeg_dynamic
    seq_length seq_position group off_by off_mode trigger output group_label region_label
    master_label global_label global_volume master_volume group_volume
    lorand hirand locc4 hicc4 locc64 hicc64 sw_last sw_lokey sw_hikey sw_default sw_label
""".split())
_TONE = set("""
    width position polyphony note_polyphony off_time cutoff resonance fil_type
    ampeg_hold ampeg_decay ampeg_sustain ampeg_start amp_random pitch_random pan_random
""".split())


@dataclass(frozen=True)
class Layer:
    region: dict
    velocity: tuple
    pedal: tuple
    output: int
    chance: tuple
    position: int
    length: int
    gain: float = 1
    play_key: int | None = None

    @property
    def voice(self):
        """Zones can share an instrument when their device-wide controls agree."""
        settings = tuple(self.region.get(k) for k in ("loop_mode", "ampeg_attack", "ampeg_release",
                                                       "amp_veltrack", "xf_velcurve"))
        return self.output, self.length > 1, self.chance != (0, 1), settings


def _key(value):
    match = re.fullmatch(r"([A-Ga-g])([#b]?)(-?[0-9]+)", value)
    if match:
        letter, accidental, octave = match.groups()
        note = (int(octave) + 1) * 12 + "C D EF G A B".index(letter.upper())
        note += {"#": 1, "b": -1, "": 0}[accidental]
    else:
        note = int(value)
    if not 0 <= note <= 127:
        raise ValueError(f"invalid MIDI key {value}")
    return note


def _number(region, name, default, low, high):
    value = float(region.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be in {low}..{high}")
    return value


def _velocity(region):
    def velocity(name, default, minimum=0):
        value = int(region.get(name, default))
        if not minimum <= value <= 127:
            raise ValueError(f"invalid {name}={value}")
        return max(1, value)  # MIDI velocity zero is note-off.

    low, high = velocity("lovel", 1), velocity("hivel", 127, 1)
    for prefix in ("xfin_", "xfout_"):
        if (prefix + "lovel" in region) != (prefix + "hivel" in region):
            raise ValueError("velocity crossfades need both lovel and hivel endpoints")
    # Live ties each fade's outside edge to the edge of its zone.
    left, fade_in = velocity("xfin_lovel", low), velocity("xfin_hivel", low)
    fade_out, right = velocity("xfout_lovel", high), velocity("xfout_hivel", high, 1)
    if not low <= left <= fade_in <= fade_out <= right <= high:
        raise ValueError("invalid, clipped or overlapping velocity fades")
    return left, right, fade_in, fade_out


def _pedal(region):
    controls = [cc for cc in (4, 64) if f"locc{cc}" in region or f"hicc{cc}" in region]
    if not controls:
        return None, 0, 127
    if len(controls) > 1:
        raise ValueError("a pad cannot require both CC4 and CC64")
    cc = controls[0]
    low = int(region.get(f"locc{cc}", 0))
    high = int(region.get(f"hicc{cc}", 127))
    if not 0 <= low <= high <= 127:
        raise ValueError(f"invalid CC{cc} range")
    return cc, low, high


def _initial_cc_gain(region, defaults, warnings):
    ramps = {}
    for key in list(region):
        if match := re.fullmatch(r"xf(in|out)_(lo|hi)cc(\d+)", key):
            direction, edge, cc = match.groups()
            ramps.setdefault((direction, int(cc)), {})[edge] = _number(region, key, 0, 0, 127)
            del region[key]
    if not ramps:
        return 1
    curve = region.pop("xf_cccurve", "power")
    if curve not in ("gain", "power"):
        raise ValueError("expected xf_cccurve=gain or power")
    gain = 1.
    for (direction, cc), edges in sorted(ramps.items()):
        low, high = edges.get("lo", 0), edges.get("hi", 0)
        if low > high:
            raise ValueError(f"invalid CC{cc} crossfade range")
        if cc in (4, 64):
            raise ValueError(f"dynamic CC{cc} crossfades cannot be represented by a pedal selector")
        v = defaults.get(cc, 0) * 127
        x = min(1, max(0, (v - low) / (high - low))) if high > low else float(v >= low)
        level = x if direction == "in" else 1 - x
        gain *= math.sqrt(level) if curve == "power" else level
        warnings.add(f"fixed CC{cc} crossfade at its initial value")
    return gain


def _settings(region, defaults, warnings):
    dynamic = _number(region, "ampeg_dynamic", 0, 0, 1)
    # Re-reading a constant envelope during playback has no effect.
    if dynamic and any(re.fullmatch(r"ampeg_.*_(?:on|curve|smooth|step)?cc\d+", k) for k in region):
        raise ValueError("Drum Rack does not support dynamically modulated amplitude envelopes")
    gain = _initial_cc_gain(region, defaults, warnings)
    for key in sorted(region.keys() - _REGION):
        if key in _TONE or re.fullmatch(
                r"(?:ampeg_(?:hold|decay|sustain)_(?:on|curve)|width_on|tune_(?:curve)?)cc\d+", key):
            warnings.add(f"omitted {key}")
        elif match := re.fullmatch(r"(amplitude|pan|volume)_oncc(\d+)", key):
            name, cc = match.groups()
            amount = _number(region, key, 0, -1000, 1000) * defaults.get(int(cc), 0)
            # SFZ amplitude CCs multiply the level; pan and dB offsets add.
            if name == "amplitude":
                region[name] = float(region.get(name, 100)) * amount / 100
            else:
                region[name] = float(region.get(name, 0)) + amount
            warnings.add("fixed mixer CCs at their initial values")
        elif not re.fullmatch(r"amp_velcurve_\d+", key):
            raise ValueError(f"unsupported drum rack opcode {key}")
    if not isinstance(region.get("sample"), Path):
        raise ValueError(f"Drum Rack requires sample files, got {region.get('sample')}")
    output = int(region.get("output", 0))
    if output < 0:
        raise ValueError("negative SFZ output")
    if output:
        warnings.add("mixed SFZ outputs to stereo")
    chance = (_number(region, "lorand", 0, 0, 1), _number(region, "hirand", 1, 0, 1))
    position, length = int(region.get("seq_position", 1)), int(region.get("seq_length", 1))
    if not 1 <= position <= length:
        raise ValueError("seq_position must be within seq_length")
    if chance[0] >= chance[1] or (length > 1 and chance != (0, 1)):
        raise ValueError("invalid or combined random and sequential selection")
    return Layer(region, _velocity(region), _pedal(region), output, chance, position, length,
                 gain=gain)


def _initial_ccs(region, defaults, warnings):
    ranges = [key for key in region if re.fullmatch(r"(?:lo|hi)cc\d+", key) and key not in _REGION]
    for key in ranges:
        cc = int(key[4:])
        limit = _number(region, key, 0, 0, 127)
        value = defaults.get(cc, 0) * 127
        warnings.add(f"fixed CC{cc} region selection at its initial value")
        if (key.startswith("lo") and value < limit) or (key.startswith("hi") and value > limit):
            return False
    for key in ranges:
        del region[key]
    return True


def _chokes(pads, silent, omitted, warnings):
    # Only IDs targeted by off_by participate. Unrelated SFZ groups may ring together.
    regions = {note: [layer.region for layer in layers] + silent.get(note, [])
               for note, layers in pads.items()}
    targets = {int(r.get("off_by", 0)) for rows in regions.values() for r in rows} - {0}
    groups = {int(r.get("group", 0)) for rows in regions.values() for r in rows}
    if (targets - groups) & omitted:
        warnings.add("omitted chokes targeting skipped regions")
        targets -= omitted - groups
    if any(key < 0 for key in targets):
        raise ValueError("negative off_by group")
    if targets - groups:
        warnings.add("ignored choke targets with no playable regions")
        targets &= groups

    # Live has one choke group per pad. Merge SFZ groups that share a pad.
    memberships = {}
    components = []
    for note, rows in regions.items():
        pad = set()
        for r in rows:
            group, off = int(r.get("group", 0)), int(r.get("off_by", 0))
            active = {group, off} & targets
            pad.update(active)
            if active and (group != off or r.get("off_mode", "fast") != "fast"):
                warnings.add("approximated directed or timed chokes with mutual Live choke groups")
        if not pad:
            continue
        memberships[note] = min(pad)
        connected = [c for c in components if c & pad]
        if len(pad) > 1:
            warnings.add("merged SFZ choke groups that share a Live pad")
        components = [c for c in components if not c & pad] + [pad.union(*connected)]
    if len(components) > 16:
        raise ValueError("Live supports at most 16 choke groups")
    ids = {key: i for i, component in enumerate(sorted(components, key=min), 1) for key in component}
    return {note: ids.get(memberships.get(note), 0) for note in pads}


def _switches(pads):
    """Collect last-note switch states for a single Live Articulation macro."""
    names, defaults = {}, set()
    for layer in (layer for layers in pads.values() for layer in layers):
        r = layer.region
        if "sw_default" in r:
            defaults.add(_key(r["sw_default"]))
        if "sw_last" not in r:
            continue
        key = _key(r["sw_last"])
        if not _key(r.get("sw_lokey", "0")) <= key <= _key(r.get("sw_hikey", "127")):
            raise ValueError("sw_last is outside the keyswitch range")
        name = r.get("sw_label") or f"Switch {key}"
        if names.setdefault(key, name) != name:
            raise ValueError(f"conflicting labels for sw_last={key}")
        r["sw_last"] = str(key)
    if not names:
        return {}, 0
    if len(defaults) != 1 or not defaults <= names.keys():
        raise ValueError("last-note keyswitches need one shared, playable sw_default")
    count = len(names)
    switches = {key: (names[key], i*128//count, (i+1)*128//count-1)
                for i, key in enumerate(sorted(names))}
    return switches, switches[defaults.pop()][1]


def drum_map(sfz, asset_root):
    _, blocks = read_sfz(sfz, asset_root, drum_rack=True)
    pads, labels, defaults, warnings = defaultdict(list), {}, {}, set()
    omitted = set()
    silent = defaultdict(list)
    for header, region in blocks:
        if header == "control":
            for name, text in region.items():
                if name.startswith("label_key"):
                    labels[_key(name.removeprefix("label_key"))] = text
                elif match := re.fullmatch(r"set_(hd)?cc(\d+)", name):
                    limit = 1 if match[1] else 127
                    defaults[int(match[2])] = _number(region, name, 0, 0, limit) / limit
                elif name not in ("default_path", "image", "image_controls", "hint_ram_based") and not name.startswith("label_cc"):
                    raise ValueError(f"unsupported drum rack control {name}")
            continue
        if header == "curve":
            warnings.add("omitted SFZ controller curves")
            continue
        if header != "region":
            raise ValueError(f"unsupported drum rack header <{header}>")
        if not _initial_ccs(region, defaults, warnings):
            omitted.add(int(region.get("group", 0)))
            continue
        if "hipolyaft" in region or "lopolyaft" in region:
            raise ValueError("Drum Rack does not support polyphonic aftertouch regions")
        trigger = region.get("trigger", "attack")
        if trigger == "release":
            raise ValueError("Drum Rack does not support pedal-deferred trigger=release")
        if trigger == "release_key":
            region["loop_mode"] = "one_shot"
        elif trigger != "attack":
            raise ValueError(f"unsupported Drum Rack trigger={trigger}")
        if not {"lokey", "hikey"} <= region.keys():
            raise ValueError("drum regions need key or both lokey and hikey")
        first, last = _key(region["lokey"]), _key(region["hikey"])
        if first > last:
            raise ValueError("lokey exceeds hikey")
        if region.get("sample") == "*silence":
            warnings.add("translated silent choke regions without adding sample voices")
            for note in range(first, last + 1):
                silent[note].append(region)
            continue
        if "seq_length" not in region and int(region.get("seq_position", 1)) > 1:
            warnings.add("omitted sequence positions outside the default one-step cycle")
            omitted.add(int(region.get("group", 0)))
            continue
        layer = _settings(region, defaults, warnings)
        for note in range(first, last + 1):
            pads[note].append(layer)
    if not pads:
        raise ValueError("no playable drum regions")
    chokes = _chokes(pads, silent, omitted, warnings)
    controls = sorted({l.pedal[0] for layers in pads.values() for l in layers if l.pedal[0]})
    macros = {cc: (i, round(127 * defaults.get(cc, 0))) for i, cc in enumerate(controls)}
    switches = _switches(pads)
    if switches[0]:
        warnings.add("use the Articulation rack macro instead of SFZ keyswitch notes")
    return pads, labels, chokes, macros, switches, warnings


def takes(layers, warnings):
    """Order the takes within each velocity band. Return shared MIDI choices if needed."""
    bands = defaultdict(list)
    for layer in layers:
        bands[layer.pedal, layer.velocity].append(layer)
    linked = False
    grids = set()
    for band in bands.values():
        grid = tuple(sorted({layer.chance for layer in band}))
        if grid == ((0, 1),):
            continue
        if grid[0][0] != 0 or grid[-1][1] != 1 or any(a[1] != b[0] for a, b in zip(grid, grid[1:])):
            raise ValueError("random intervals must cover 0..1 without gaps or overlaps")
        if any(not math.isclose(b-a, 1/len(grid)) for a, b in grid):
            warnings.add("used equal chances for weighted random takes")
        grids.add(grid)
        linked |= len(grid) < len(band) or len({layer.voice for layer in band}) > 1
    if not linked:
        return {}
    # A single upstream Random decides the take for every microphone.
    if len(grids) != 1 or (0, 1) in (layer.chance for layer in layers):
        raise ValueError("linked random layers require the same intervals across the pad")
    grid = grids.pop()
    if len(grid) > 24:
        raise ValueError("linked takes exceed MIDI Random's 24 choices")
    return {chance: 61+i for i, chance in enumerate(grid)}


def velocity_curve(region, warnings):
    """Return the dB gain per velocity step and an optional SFZ amplitude curve."""
    tracking = _number(region, "amp_veltrack", 100, 0, 100) / 100
    points = {int(k[13:]): _number(region, k, 0, 0, 1) for k in region if k.startswith("amp_velcurve_")}
    if not points:
        # Match the default power law at velocities 64 and 127.
        return 40 * math.log10(127/64) / 63 * tracking, None
    if min(points) < 0 or max(points) > 127:
        raise ValueError("invalid velocity curve index")
    points.setdefault(0, 0)
    points.setdefault(127, 1)
    warnings.add("fitted custom velocity curves to instrument volume and zone levels")
    values = [0.] * 128
    previous = 0
    for end in sorted(points):
        for v in range(previous+1, end+1):
            t = (v-previous)/(end-previous)
            values[v] = ((1-t)*points[previous] + t*points[end]) ** tracking
        previous = end
    # Fit one common slope and compensate each velocity zone at its center.
    if values[127] <= 0 or any(a > b for a, b in zip(values, values[1:])):
        raise ValueError("velocity curve must be increasing")
    slope = 20*math.log10(values[127]/max(1e-9, values[1])) / 126
    return min(.4, slope), values
