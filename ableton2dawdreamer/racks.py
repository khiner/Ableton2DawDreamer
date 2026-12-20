"""Import Live's instrument, MIDI and audio racks and their local return mixers."""
from .live_xml import flag, integer, number, value
from .sample_assets import sample_file


RACKS = {"InstrumentGroupDevice": "instrument_rack", "DrumGroupDevice": "drum_rack",
         "AudioEffectGroupDevice": "audio_rack", "MidiEffectGroupDevice": "midi_rack"}
MIDI_DEVICES = "DeviceChain/MidiToMidiDeviceChain/Devices/"
BRANCH_DEVICES = "DeviceChain/MidiToAudioDeviceChain/Devices/"
AUDIO_DEVICES = "DeviceChain/AudioToAudioDeviceChain/Devices/"


def zone(branch, path):
    points = [integer(branch, f"{path}/{key}", 127) for key in ("Min", "CrossfadeMin", "CrossfadeMax", "Max")]
    if points != sorted(points):
        raise ValueError(f"invalid {path} boundaries {points}")
    return points


def read_rack(device, parent, lanes, read_chain, enabled):
    kind = RACKS[device.tag]
    midi_only = kind == "midi_rack"
    rack = dict(type=kind, chains=[]) if midi_only else dict(kind=kind, chains=[], returns=[])
    if not enabled:
        return rack
    audio = kind == "audio_rack"
    owner = parent["id"]
    if midi_only:
        owner += f'-midi-{len(parent["midi"])}'
    elif audio:
        owner += f'-effect-{len(parent["effects"])}'
    if group := lanes.groups.get(device):
        rack.update(rack_id=owner, **group)
    if kind != "drum_rack":
        rack["selector"] = number(device, "ChainSelector", 0, 127)
        if value(device, "ChainSelector/KeyMidi/Channel", "") == "16":
            rack["quantize_selector"] = True
        if selector := lanes.get(device, {}).get("selector"):
            if any(not 0 <= point[1] <= 127 for point in selector):
                raise ValueError("invalid ChainSelector automation")
            rack["selector_lane"] = selector
    branches = device.findall("Branches/*")
    returns = device.findall("ReturnBranches/*")
    if (audio or midi_only) and returns:
        raise ValueError("unexpected effect rack returns")
    solo = any(value(b, "SoloActivatedInSessionMixer", "false") == "true" for b in branches)
    for role, group in (("chain", branches), ("return", returns)):
        midi = role == "chain" and not audio
        for i, branch in enumerate(group):
            mixer = branch.find("MixerDevice")
            label = value(branch, "Name/EffectiveName", "") or f"chain {i+1}"
            name = f"{parent['name']} / {label}"
            if mixer is None:
                raise ValueError(f"{name}: missing chain mixer")
            speaker = flag(mixer, "Speaker")
            controls = lanes.get(mixer, {})
            muted = not speaker and "activator" not in controls
            if role == "chain" and (muted or (solo and not flag(branch, "SoloActivatedInSessionMixer"))):
                continue
            if value(mixer, "RoutingHelper/TargetEnum", "0") != "0":
                raise ValueError(f"{name}: unsupported rack output routing")
            item = dict(id=f"{owner}-{role}-{i}", name=name, effects=[])
            if not midi_only:
                item.update(level=number(mixer, "Volume", 0, 64), pan=number(mixer, "Panorama", -1, 1))
            if links := lanes.links.get(mixer):
                item["macro_links"] = links
            if muted:
                item["level"] = 0
            elif controls:
                if modulation := lanes.modulation.get(mixer):
                    item["modulation"] = modulation
                for key, points in controls.items():
                    if key in ("activator", "activator_range"):
                        item[key] = points
                    else:
                        item.setdefault("automation", {})[key] = points
            if midi:
                if not midi_only and branch.find(BRANCH_DEVICES + "*") is None:
                    continue
                item["midi"] = []
                if not midi_only:
                    item["sends"] = {}
                if kind == "drum_rack":
                    # Live numbers the receive menu from the top, with All Notes at zero.
                    receive = integer(branch, "BranchInfo/ReceivingNote", 128)
                    item.update(receive=128-receive if receive else None,
                                play=integer(branch, "BranchInfo/SendingNote", 127),
                                choke=integer(branch, "BranchInfo/ChokeGroup", 16))
                else:
                    item.update(keys=zone(branch, "ZoneSettings/KeyRange"),
                                velocities=zone(branch, "ZoneSettings/VelocityRange"))
                for send in mixer.findall("SendInfos/AudioBranchSendInfo"):
                    gain = number(send, "Send", 0, 1)
                    if gain > .00031623 and flag(send, "EnabledByUser"):
                        index = integer(send, "Index", len(returns)-1)
                        item["sends"][f"{parent['id']}-return-{index}"] = gain
            if role == "chain" and kind != "drum_rack":
                item["selector"] = zone(branch, "BranchSelectorRange")
            path = MIDI_DEVICES if midi_only else BRANCH_DEVICES if midi else AUDIO_DEVICES
            read_chain(branch, item, path)
            if midi_only or not midi or "instrument" in item:
                rack[role + "s"].append(item)
    return rack


PAD_KEYS = (60, 62, 64, 65, 67, 69, 71, 72)
IMPULSE_GLOBALS = dict(GlobalVolume="gain", GlobalPitch="transpose", GlobalTime="time")
PAD_LANES = {"StartVelocity": "pitchVel", "StartRandom": "pitchRandom", "StartStretchVel": "stretchVel",
             "DecayDrive": "drive", "DecayDecay": "decay", "VolumePanVel": "panVel",
             "VolumePanRand": "panRandom", "VolumeVolumeVel": "volumeVel", "FilterFreq": "hz",
             "FilterQ": "q", "FilterVelocity": "filterVel", "FilterRandom": "filterRandom",
             "StartStart": "start", "StartTune": "pitch", "StartStretch": "stretch",
             "VolumeVolume": "volume", "VolumePan": "pan"}


def impulse(device, parent, path, automation, links):
    """Treat Impulse as eight fixed drum pads, including the linked hi-hat pair."""
    solo = {i for i in range(len(PAD_KEYS)) if flag(device, f"VolumeSolo.{i}")}
    linked = flag(device, "LinkVoices7and8")
    volume = number(device, "GlobalVolume", -100, 36)
    tune = number(device, "GlobalPitch", -48, 48)
    time = number(device, "GlobalTime", -1, 1)
    chains = []
    for i, key in enumerate(PAD_KEYS):
        ref = device.find(f"TabSample.{i}/Value/SampleRef/FileRef")
        if ref is None or flag(device, f"VolumeMute.{i}") or (solo and i not in solo):
            continue
        if not (value(ref, "RelativePath", "") or value(ref, "Path", "")):
            continue
        sample, info = sample_file(ref, path, aiff=True)

        def read(field, low=-1, high=1):
            return number(device, f"{field}.{i}", low, high)

        first = integer(device, f"TabAlpha.{i}", info.frames)
        last = integer(device, f"TabOmega.{i}", info.frames, low=first+1)
        controls = dict(
            start=read("StartStart", 0, 100), soft=flag(device, f"StartSoft.{i}"),
            pitch=read("StartTune", -48, 48), transpose=tune, pitchVel=read("StartVelocity"),
            pitchRandom=read("StartRandom"), time=time, stretch=read("StartStretch"),
            stretchVel=read("StartStretchVel"), shortGrains=flag(device, f"StartStretchType.{i}"),
            gate=flag(device, f"DecayDecayType.{i}"), decay=read("DecayDecay", 5, 10000),
            pan=read("VolumePan"), panVel=read("VolumePanVel"), panRandom=read("VolumePanRand"),
            volume=read("VolumeVolume", -100, 36), gain=volume, volumeVel=read("VolumeVolumeVel"),
        )
        if flag(device, f"DecaySatOn.{i}"):
            controls["drive"] = read("DecayDrive", -36, 36)
        if flag(device, f"FilterOn.{i}"):
            controls.update(filter=integer(device, f"FilterType.{i}", 6), hz=read("FilterFreq", 10, 22000),
                            q=read("FilterQ", .29, 10), filterVel=read("FilterVelocity"),
                            filterRandom=read("FilterRandom"))
        name = value(device, f"TabTitle.{i}", "") or f"Pad {i+1}"
        patch = dict(kind="impulse_slot", enabled=True, sample=sample, start=first, end=last, controls=controls)
        paths = {key: key for key in IMPULSE_GLOBALS.values()}
        paths.update({key: f"{key}.{i}" for key in PAD_LANES.values() if key in controls})
        for name_, source in (("automation", automation), ("macro_links", links)):
            if mapped := {key: source[path] for key, path in paths.items() if path in source}:
                patch[name_] = mapped
        chains.append(dict(id=f'{parent["id"]}-pad-{i}', name=name, instrument=patch, midi=[], effects=[],
                           receive=key, play=key, choke=int(linked and i >= 6), sends={}, level=1, pan=0))
    return dict(kind="impulse", chains=chains, returns=[])
