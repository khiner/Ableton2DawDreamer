"""Specialize editable Operator patches into compact Faust sources."""

import math
import re

MAX_HARMONICS = 512
PANEL_SUFFIXES = ("Volume", "Pan", "Tone", "Time")

WAVEFORMS = re.compile(r"(?ms)^// BEGIN WAVEFORMS\n.*?^// END WAVEFORMS$")
ROUTES = re.compile(r"(?ms)^// BEGIN ROUTES\n.*?^// END ROUTES$")
CONTROL = re.compile(r'(nentry|checkbox)\("(?P<label>op[A-Za-z0-9]+)(%i)?"(?:,([^)]*))?\)')
MATRIX_TARGET = re.compile(r"opMatrix\w+Dest(\d+)")


def control_literal(match, params, key, automation=()):
    control, _, _, limits = match.groups()
    default, low, high, _ = map(float, limits.split(",")) if limits else (0, 0, 1, 1)
    value = float(params.pop(key, default))
    if not low <= value <= high or (control == "checkbox" and value not in (0, 1)):
        raise ValueError(f"Operator/{key} = {value} outside [{low}, {high}]")
    if key in automation:
        return match[0].replace(match["label"] + "%i", key)
    return str(int(value)) if control == "checkbox" else repr(value)


def indexed_control(match, params, definitions, keys, automation=(), *, name=None):
    label = match["label"]
    function = name or label
    if label not in definitions:
        definitions[label] = [
            f"{function}({index}) = {control_literal(match, params, key, automation)};"
            for index, key in enumerate(keys)
        ]
    return f"{function}(i)"


def specialize(source, params, automation=()):
    if not WAVEFORMS.search(source):
        raise ValueError("Operator DSP is missing its waveform definitions")
    automation = set(automation)
    definitions = [f"spreadEnabled = {int(bool(params.get('opSpread')))};"]
    for index in range(4):
        for label in ("Level", "Feedback"):
            definitions.append(f"automated{label}({index}) = {int(f'op{label}{index}' in automation)};")
        for label, function, maximum in (("On", "oscillatorEnabled", 1), ("Carrier", "carrier", 1),
                                         ("LoopMode", "envelopeMode", 4), ("Wave", "waveformKind", 7)):
            value = params.pop(f"op{label}{index}", 0)
            if value not in range(maximum + 1):
                raise ValueError(f"Operator oscillator {index}: invalid {label} {value}")
            definitions.append(f"{function}({index}) = {int(value)};")
        for target in range(index):
            connected = params.pop(f"opEdge{index}-{target}", 0)
            if connected not in (0, 1):
                raise ValueError(f"Operator oscillator {index}: invalid edge to {target}")
            definitions.append(f"edge({index},{target}) = {int(connected)};")
        partials = []
        for partial in range(1, MAX_HARMONICS + 1):
            amplitude = float(params.pop(f"opPartial{index}-{partial}", 0))
            if not math.isfinite(amplitude) or abs(amplitude) > 4:
                raise ValueError(f"Operator oscillator {index}, partial {partial}: invalid amplitude")
            if amplitude:
                partials.append((partial, amplitude))
        partials = partials or [(1, 0.0)]
        definitions.append(f"harmonicCount({index}) = {len(partials)};")
        for slot, (number, amplitude) in enumerate(partials):
            definitions.append(f"harmonicNumber({index},{slot}) = {number};")
            definitions.append(f"harmonicAmplitude({index},{slot}) = {amplitude!r};")
    indexed = {}
    automated_tuning = [
        i for i in range(4) if not params.get(f"opFixedMode{i}")
        and ({f"opCoarse{i}", f"opFine{i}"} & automation)
    ]

    def scalar(match):
        label = match["label"]
        if not match[3]:
            return match[0]
        first = label not in indexed
        keys = (f"{label}{i}" for i in range(4))
        call = indexed_control(match, params, indexed, keys, automation, name="oscillator" + label[2:])
        if first and label == "opRatio":
            for i in automated_tuning:
                coarse = tuning_control(params, automation, f"opCoarse{i}", 1, 48)
                fine = tuning_control(params, automation, f"opFine{i}", 0, 1000)
                indexed[label][i] = f"oscillatorRatio({i}) = max(.5,{coarse})*(1+{fine}/1000);"
        return call

    source = CONTROL.sub(scalar, source)
    definitions.extend(line for cases in indexed.values() for line in cases)
    return WAVEFORMS.sub("\n".join(definitions), source, count=1)


def tuning_control(params, automation, name, default, maximum):
    declaration = f'nentry("{name}",{default},0,{maximum},1)'
    return control_literal(CONTROL.fullmatch(declaration), params, name, automation)


def specialize_globals(source, params, automation=(), *, neutral_unrouted_hosts=False):
    automated = set(automation)
    matrix_targets = sorted({
        int(match[1]) for label in automated | {name for name, value in params.items() if value}
        if (match := MATRIX_TARGET.fullmatch(label))
    })
    pitch_target = int(params.get("opPitchBTarget", 0))
    lfo_target = int(params.get("opLfoSecondaryTarget", 0))
    lfo_depth = float(params.get("opLfoSecondaryDepth", 0))
    lfo_levels = ("opEnvAttackLevel2", "opEnvDecayLevel2", "opEnvSustainLevel2")

    def controls_off(*keys):
        return not any(params.get(key) or key in automated for key in keys)

    flat_lfo = (lfo_target == 23 and controls_off("opEnvMode2", "opEnvLoop2", "opPitchLfo")
                and automated.isdisjoint(lfo_levels)
                and len({params.get(label, 0) for label in lfo_levels}) == 1)
    pitch_time_one_shot = pitch_target == 23 and controls_off("opEnvMode0", "opEnvLoop0")
    routes = [
        f"pitchEnabled = {int(bool(params.get('opPitchAmount') or 'opPitchAmount' in automated))};",
        *(f"matrixEnabled({target}) = 1;" for target in matrix_targets),
        "matrixEnabled(target) = 0;",
        f"pitchSecondaryDepth({pitch_target}) = pitchBDepth;",
        "pitchSecondaryDepth(target) = 0.0;",
        f"lfoFlatHeld = {int(flat_lfo)};",
        f"pitchTimeOneShot = {int(pitch_time_one_shot)};",
    ]
    if lfo_target and lfo_depth:
        routes.append(f"lfoEnabled({lfo_target}) = 1;")
    routes.append("lfoEnabled(target) = 0;")
    if automated.isdisjoint(("opLfoSecondaryTarget", "opLfoSecondaryDepth")):
        routes.extend((f"lfoSecondaryDepth({lfo_target}) = {lfo_depth!r};", "lfoSecondaryDepth(target) = 0.0;"))
    else:
        routes.append("lfoSecondaryDepth(target) = (target==lfoTarget)*lfoDepth;")
    body, count = ROUTES.subn("\n".join(routes), source)
    if count != 1:
        raise ValueError("Operator DSP is missing its global route definitions")
    definitions = {}

    def constant(match):
        label = match["label"]
        if label in automated:
            return match[0]
        if label.startswith("opHost"):
            if not neutral_unrouted_hosts:
                return match[0]
            params.pop(label, None)
            return "0.0"
        if not match[3]:
            return control_literal(match, params, label)
        if label.startswith("opMatrix") and label.endswith("Panel"):
            keys = (label[:-5] + suffix for suffix in PANEL_SUFFIXES)
            return indexed_control(match, params, definitions, keys, automated)
        size = 24 if label.startswith("opMatrix") else 3 if label.startswith("opEnv") else 4
        keys = (f"{label}{index}" for index in range(size))
        return indexed_control(match, params, definitions, keys)

    body = CONTROL.sub(constant, body)
    return body + "\n" + "\n".join(line for cases in definitions.values() for line in cases)
