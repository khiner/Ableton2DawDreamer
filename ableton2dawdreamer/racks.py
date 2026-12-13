"""Import Live's MIDI-to-audio racks and their local return mixers."""
from .live_xml import flag, integer, number, value


RACKS = {"InstrumentGroupDevice": "instrument_rack", "DrumGroupDevice": "drum_rack"}
BRANCH_DEVICES = "DeviceChain/MidiToAudioDeviceChain/Devices/"
RETURN_DEVICES = "DeviceChain/AudioToAudioDeviceChain/Devices/"


def zone(branch, path):
    points = [integer(branch, f"{path}/{key}", 127) for key in ("Min", "CrossfadeMin", "CrossfadeMax", "Max")]
    if points != sorted(points):
        raise ValueError(f"invalid {path} boundaries {points}")
    return points


def read_rack(device, parent, lanes, read_chain):
    drum = device.tag == "DrumGroupDevice"
    rack = dict(kind=RACKS[device.tag], chains=[], returns=[])
    if not drum:
        rack["selector"] = integer(device, "ChainSelector", 127)
    branches = device.findall("Branches/*")
    returns = device.findall("ReturnBranches/*")
    solo = any(value(b, "SoloActivatedInSessionMixer", "false") == "true" for b in branches)
    for is_return, group in ((False, branches), (True, returns)):
        for i, branch in enumerate(group):
            mixer = branch.find("MixerDevice")
            label = value(branch, "Name/EffectiveName", "") or f"chain {i+1}"
            name = f"{parent['name']} / {label}"
            if mixer is None:
                raise ValueError(f"{name}: missing chain mixer")
            if not is_return and (not flag(mixer, "Speaker") or
                                  (solo and not flag(branch, "SoloActivatedInSessionMixer"))):
                continue
            if value(mixer, "RoutingHelper/TargetEnum", "0") != "0":
                raise ValueError(f"{name}: unsupported rack output routing")
            key = f"{parent['id']}-{'return' if is_return else 'chain'}-{i}"
            item = dict(id=key, name=name, effects=[], level=number(mixer, "Volume", 0, 64),
                        pan=number(mixer, "Panorama", -1, 1))
            if mixer in lanes:
                item["automation"] = lanes[mixer]
            if is_return:
                if not flag(mixer, "Speaker"):
                    item["level"] = 0
                    item.pop("automation", None)
                read_chain(branch, item)
                rack["returns"].append(item)
                continue
            if not branch.findall(BRANCH_DEVICES + "*"):
                continue
            item.update(midi=[], sends={})
            if drum:
                # Live numbers the receive menu from the top, with All Notes at zero.
                receive = integer(branch, "BranchInfo/ReceivingNote", 128)
                item.update(receive=128-receive if receive else None,
                            play=integer(branch, "BranchInfo/SendingNote", 127),
                            choke=integer(branch, "BranchInfo/ChokeGroup", 16))
            else:
                item.update(keys=zone(branch, "ZoneSettings/KeyRange"),
                            velocities=zone(branch, "ZoneSettings/VelocityRange"),
                            selector=zone(branch, "BranchSelectorRange"))
            for send in mixer.findall("SendInfos/AudioBranchSendInfo"):
                gain = number(send, "Send", 0, 1)
                if gain > .00031623 and flag(send, "EnabledByUser"):
                    index = integer(send, "Index", len(returns)-1)
                    item["sends"][f"{parent['id']}-return-{index}"] = gain
            read_chain(branch, item)
            if "instrument" in item:  # The chain reader has already reported any missing instrument.
                rack["chains"].append(item)
    return rack
