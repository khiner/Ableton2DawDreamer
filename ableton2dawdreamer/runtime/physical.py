"""Build Faust voices and estimate decay times for Live's physical instruments."""
import math

from . import noise_stream, patch_source
from .automation import BLOCK, active_clock, block_start, master_runs, note_frame
from .midi import attack_order, midi_hz
from .parameters import knob
from .performance import HOST_CONTROLS

STRIKE_SYNTHS = {"collision", "electric", "tension"}
SYNTHS = {"analog", *STRIKE_SYNTHS}


def modes(shape, quality, aspect_ratio):
    """Return frequency ratios and mode numbers along the struck surface."""
    count = (4, 16, 30, 70)[quality]
    if shape in (3, 4):
        # Rectangular membrane (linear dispersion) or plate (quadratic).
        # A long membrane has fewer rows in its mode grid.
        aspect = 20 ** (math.floor(127*aspect_ratio+.5)/127)
        columns = 1 + int(math.sqrt(count * aspect))
        rows = 1 + int(math.sqrt(count / aspect))
        pairs = sorted((x*x + (aspect*y)**2, x, y)
                       for x in range(1, columns+1) for y in range(1, rows+1))
        for square, x, y in pairs[:count]:
            yield (square / (1+aspect**2)) ** (.5 if shape == 3 else 1), x, y
        return

    # Strings have integer harmonics. Beams and bars use the roots of
    # cosh(k) cos(k) = 1, with the bar's first few modes tuned separately.
    bar = (1, 3.96, 10.669, 19.17, 27.005)
    roots = (4.730, 7.853, 10.996)
    for n in range(1, count+1):
        if shape == 2:
            yield n, n, 0
        elif shape == 1 and n <= len(bar):
            yield bar[n-1], n, 0
        else:
            k = roots[n-1] if n <= len(roots) else math.pi*(n+.5)
            yield (k/roots[0])**2 * (2 if shape == 1 else 1), n, 0


def _geometry(controls, *suffixes):
    for suffix in suffixes:
        index = f"({suffix})" if suffix else ""
        prefix = suffix + "," if suffix else ""
        shape = controls["shape"+suffix]
        if shape >= 5:
            continue
        partials = list(modes(shape, controls["quality"+suffix], controls["ratio"+suffix]))
        yield f"count{index} = {len(partials)};"
        for i, (mult, x, y) in enumerate(partials):
            yield f"geometry({prefix}{i}) = {mult},{x},{y};"


def corpus_source(controls, lanes, midi):
    program = patch_source("corpus", controls, lanes or (), _geometry(controls, ""))
    return program + ("process = corpus;" if midi else "process(l,r) = corpus(l,r,0,1);")


def instrument_source(device, rate, name):
    """Specialize the patch and expose MIDI controls only for native voices."""
    kind = device["kind"]
    controls = device["controls"] | dict.fromkeys(HOST_CONTROLS.values(), 0)
    lanes = device.get("automation") or ()
    extra = ()
    if kind == "collision":
        extra = _geometry(controls, "1", "2")
    elif kind == "tension":
        controls["stream"] = noise_stream(name)
        extra = tension_source(controls, rate, lanes)
    elif kind == "analog":
        controls["glide"] = float(device.get("poly_glide", 0))
        for stage in ("oscillator", "amplifier"):
            for i in (1, 2):
                controls[f"{stage}Enabled{i}"] = int(controls[f"{stage}{i}"] > 0)
    program = patch_source(kind, controls, lanes, (*extra, "bend = midiBend*bendRange;"))
    if device.get("explicit_voice") or device.get("mono_schedule"):
        return program
    return program + """
freq = hslider("freq",440,1,24000,.01);
gain = hslider("gain",1,0,1,.001);
gate = button("gate");
effect = _,_;
"""


def decay_scale(decay, shape):
    """Multiplier on the nominal 1/162 second decay time in physical.lib."""
    return (2 if shape == 5 else 1) * 700**knob(decay)


def ringout(decay, shape):
    """Allow at least 140 dB of attenuation before ending the render."""
    return .15 + .11 * decay_scale(decay, shape)


def collision_tail(c, note=None):
    """Bound the export tail, or estimate the active interval for a single strike."""
    noise = .005 * 2000**c["noiseRelease"] if c["noiseOn"] else 0
    if note is not None:
        key, velocity, held = note
        if noise:  # Continuous excitation until note-off.
            return held + collision_tail(c)

    def duration(i):
        k, v = c["keyDecay"+i], c["velDecay"+i]
        offset = (abs(k)+abs(v))/5 if note is None else ((key-60)*k + (velocity-68)*v)/635
        decay = min(1, max(0, c["decay"+i] + offset))
        release = decay * (1-c["release"+i])
        shape = c["shape"+i]
        if note is None:
            return ringout(release, shape)
        # At note-off, finish the remaining fraction of the 70 dB decay
        # at the faster release rate.
        sustain = (8/162) * decay_scale(decay, shape)
        elapsed = min(held, sustain)
        return elapsed + (1 - elapsed/sustain)*((8/162)*decay_scale(release, shape))

    durations = (duration(i) for i in ("1", "2") if c["enabled"+i])
    return noise + (max(durations, default=0) if c["parallel"] else sum(durations))


TENSION_RELEASE_LIMIT = 36
TENSION_LOSS = 180.6  # inverse seconds at middle C with minimum decay
TENSION_FILTER_FLOOR = 20  # modulation reaches below the 30 Hz cutoff dial


def tension_release(c, lanes):
    if "stringDecayKbdMod" in lanes:
        return TENSION_RELEASE_LIMIT
    decay = 1 if "stringDecay" in lanes else c["stringDecay"]
    # Even at maximum keyboard stretch, every key is within six octaves
    # of middle C. Continuous knob travel bounds the stepped depth in Faust.
    tracking = c["stringDecayKbdMod"]
    depth = .1 * (160**knob(abs(tracking)) + (1 if tracking < 0 else -1))
    ratio = 0 if "stringDecayRatio" in lanes else c["stringDecayRatio"]
    # Bound the slowest pitch-scaled loss. Rounding the release ratio
    # down a step also covers float32 values just below a knob detent.
    scale = (.47*48000/midi_hz(60))**.1
    rate = TENSION_LOSS / scale * 1000**(knob(ratio) - 1/127 - knob(decay))
    return min(TENSION_RELEASE_LIMIT, 18/rate * 2**(6*depth)) if ratio else TENSION_RELEASE_LIMIT


def tension_source(controls, rate, lanes):
    """Tune four independent paths to prime sample lengths to avoid shared resonances."""
    scale = (.3, .7, 1, 1.3, 2)[controls["size"]]
    paths = ((5.422, 6.53, 7.6, 9.34), (2.375, 2.86, 5.39, 10),
             (1.25, 1.83, 2.427, 3.44), (6.51, 7.825, 8.75, 11.5))[controls["body"]]

    def frames(ms):
        n = int(ms * scale * rate / 1000)
        while any(n % k == 0 for k in range(2, math.isqrt(n)+1)):
            n -= 1
        return n

    yield f"stringLoss = {TENSION_LOSS};"
    yield f"filterFloor = {TENSION_FILTER_FLOOR};"
    # A heavy pad can move after the string dies. Let it settle within
    # the render allowance, leaving a quarter second for the output filter.
    limit = min(TENSION_RELEASE_LIMIT, .5 + tension_release(controls, lanes))
    yield f"maxRelease = {limit};"
    yield f"scatter = {.29126 * math.sqrt(scale)};"
    for i, (length, diffuser) in enumerate(zip(paths, (1, 1.09, 1.39, 1.615))):
        yield f"path({i}) = {frames(length)}; diffuser({i}) = {frames(diffuser)};"


def tension_tail(c, lanes):
    """Allow the string, filter and body to decay in series."""
    release = tension_release(c, lanes)
    if c["useFilter"]:
        mode = c["filterMode"]
        if mode >= 8:
            release += 18 * 30 / (math.pi * 135)
        else:
            # Modulation can reach the bottom of the cutoff range. Include
            # the slow real pole of an overdamped section as well.
            moving = any(k.startswith("filterQFactor") for k in lanes) or any(c["filterQFactor"+m+"Mod"] for m in ("Kbd", "LFO", "Env"))
            q = 120 if moving or "midiPressure" in lanes else .1 * 1200**knob(c["filterQFactor"])
            if mode in (1, 7):
                q = math.sqrt(q)
            release += (24 if mode % 2 else 18) * max(5, q) / (math.pi * TENSION_FILTER_FLOOR)
    if c["useBody"]:
        decay = 1 if "bodyDecay" in lanes else c["bodyDecay"]
        # The longest path can traverse its diffuser several times per round trip.
        release += 4 * .04 * 15**knob(decay)
    return .75 + release


def electric_tail(controls, lanes, lowest_pitch):
    """Allow the slowest fork at full downward bend 20 e-folds after key-up."""
    release = 1 if "forkReleaseTime" in lanes else controls["forkReleaseTime"]
    bend = controls["bendRange"] if "midiBend" in lanes else 0
    key = lowest_pitch - bend - .6 + controls["transpose"]
    ratio = max(.125, 2**((key-60)/12))
    return .25 + 20*(32**(release-.5) / (46*ratio))


def strike_notes(notes, rate, tempo, device):
    """Snap note events to each instrument's shared millisecond clock."""
    controls = device["controls"]
    kind = device["kind"]
    frames_per_beat = 60 * rate / tempo
    tick = round(rate / 1000)
    # Tension's clock runs continuously, 32 frames ahead of each tick.
    tension = kind == "tension"
    clock = active_clock(() if tension else master_runs(device, rate, tempo))
    origin, active_until = -32 if tension else 16, 0
    if kind == "analog":
        release = max(controls["release3"], controls["release4"])
        release_ticks = 1 + int(release*rate/tick)
        coast = (release_ticks + 100)*tick

    def align(frame):
        snapped = frame - (frame - origin) % tick
        return snapped + tick if snapped < block_start(frame) else snapped

    result = []
    for pitch, velocity, beat, duration in attack_order(notes):
        frame = note_frame(beat, rate, tempo)
        block = block_start(frame)
        if not tension and block > active_until:
            # Only sleeping blocks pause the instrument's tick counter.
            origin += block - active_until - int(clock(block) - clock(active_until))
        start = align(frame)
        if tension or kind == "analog":
            stop = max(start + 1, align(note_frame(beat + duration, rate, tempo)))
            duration = (stop - start) / frames_per_beat
            if not tension:
                active_until = max(active_until, block_start(stop + coast) + BLOCK)
        else:
            held = duration*60/tempo
            if kind == "electric":
                start += tick  # Hammer travel
                seconds = held + 3
            else:
                seconds = collision_tail(controls, (pitch, velocity, held))
            end = start + rate*(seconds + .09)
            active_until = max(active_until, (math.ceil(end / BLOCK) + 1)*BLOCK)
        result.append((pitch, velocity, start / frames_per_beat, duration))
    return result
