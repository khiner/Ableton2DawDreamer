"""Compile the saved EQ Eight cascade; its topology stays editable in JSON."""


def bank_modes(controls, prefix):
    for i in range(1, 9):
        yield i, controls.get(f"{prefix}mode{i}", 0)


def cascade(kind, controls, lanes):
    channels = controls.get("channels", 0)
    if channels not in (0, 1, 2):
        raise ValueError("EQ Eight channel mode must be Stereo, L/R or M/S")
    source = ['import("stdfaust.lib");', f'eq = library("{kind}.dsp");']
    params = dict(controls)
    params.pop("channels", None)
    uses_scale = False
    for bank, prefix in enumerate(("", "b")):
        stages = ["eq.upsample"] if kind == "eq8_os" else []
        for i, mode in bank_modes(controls, prefix):
            if mode not in range(9):
                raise ValueError("EQ Eight band mode must be an integer from 0 to 8")
            params.pop(f"{prefix}mode{i}", None)
            if not mode or (bank and not channels):
                for parameter in ("db", "hz", "q"):
                    params.pop(f"{prefix}{parameter}{i}", None)
                continue
            selector = f"{prefix}mode{i}"
            switch = f"{prefix}on{i}"
            # The all-pass and steep sections have different state sizes.
            # Only a moving type selector needs the parallel alternatives.
            stage = f"eq.band({int(mode)},{bank},{i})"
            bypass = "ba.bypass2" if kind == "eq8_os" else "ba.bypass1"
            if selector in lanes:
                select = f'nentry("{selector}",{int(mode)%8},0,7,1)'
                stage = " : ".join(f"{bypass}({select}!={m%8}, eq.band({m},{bank},{i}))" for m in range(1,9))
            if switch in lanes:
                stage = f'{bypass}(1-checkbox("{switch}"),({stage}))'
            stages.append(stage)
            if mode in (2, 3, 5) or selector in lanes:
                uses_scale = True
            else:
                params.pop(f"{prefix}db{i}", None)
        if kind == "eq8_os":
            stages.append("(_,!)")
        stages.append("eq.outputGain")
        source.append(f'bank{bank} = ' + " : ".join(stages) + ";")
    if not uses_scale:
        params.pop("scale", None)
    source.append(("process = bank0,bank0;", "process = bank0,bank1;",
                   "process(l,r) = m+s,m-s with {m=bank0((l+r)*.5); s=bank1((l-r)*.5);};")[int(channels)])
    return "\n".join(source), params
