"""Extract the stereo sfizz VST3 component from a saved Live PluginDevice."""

import base64
from pathlib import Path

from .live_xml import value
from .runtime.sfizz_state import (MAX_COMPONENT_BYTES, MULTI_CLASS_ID, STATE_FORMAT,
                                  STEREO_CLASS_ID, parse_component, repath_component)
from .runtime.sfz_files import resolve_binding, sfz_dependencies


def _class_id(node):
    parts = [int(value(node, f"Uid/Fields.{index}")) for index in range(4)]
    if any(not -(1 << 31) <= part < 1 << 32 for part in parts):
        raise ValueError("invalid Live VST3 class ID")
    return "".join(f"{part & 0xffffffff:08X}" for part in parts)


def _state(preset, tag):
    found = preset.findall(tag)
    if not found:
        return b""
    if len(found) != 1 or len(found[0]) or found[0].attrib:
        raise ValueError(f"unsupported sfizz Live {tag} encoding")
    text = found[0].text or ""
    if len(text) > 4 * MAX_COMPONENT_BYTES:
        raise ValueError(f"oversized sfizz Live {tag}")
    try:
        return bytes.fromhex(text)
    except ValueError as error:
        raise ValueError(f"invalid hex in sfizz Live {tag}") from error


def extract_sfizz_component(device):
    """Read raw sfizz bytes from a Live PluginDevice, or return None if unrelated."""
    if device.tag != "PluginDevice":
        return None
    infos = device.findall("PluginDesc/Vst3PluginInfo")
    if not infos:
        return None
    if len(infos) != 1:
        raise ValueError("ambiguous Live VST3 plugin info")
    info, = infos
    class_id = _class_id(info)
    if class_id == MULTI_CLASS_ID:
        raise ValueError("sfizz multi-output VST3 is unsupported; use stereo sfizz")
    if class_id != STEREO_CLASS_ID:
        return None
    presets = info.findall("Preset/Vst3Preset")
    if len(presets) != 1:
        raise ValueError("missing or ambiguous sfizz Live Vst3Preset")
    preset, = presets
    if _class_id(preset) != class_id:
        raise ValueError("sfizz Live preset class ID does not match its plugin")
    # Live 12.4.16 stores one output bus for the stereo class. The runtime
    # checks the actual channel count after loading the plug-in.
    if (value(info, "DeviceType", "1") != "1" or value(preset, "DeviceType", "1") != "1"
            or value(info, "NumAudioInputs", "0") != "0"
            or value(info, "NumAudioOutputs", "1") not in ("1", "2")):
        raise ValueError("sfizz requires a stereo instrument without audio inputs")
    if value(preset, "MpeEnabled", "0") not in ("0", "false"):
        raise ValueError("sfizz Live MPE is unsupported")
    for setting in [preset, *preset.findall("ParameterSettings/*")]:
        if any(value(setting, name, "-1") != "-1" for name in ("PowerMacroControlIndex", "MacroControlIndex")):
            raise ValueError("sfizz Live macro mappings are unsupported")
    if _state(preset, "ControllerState"):
        raise ValueError("unsupported nonempty sfizz VST3 controller state")
    component = _state(preset, "ProcessorState")
    if not component:
        raise ValueError("missing sfizz VST3 processor state")
    parse_component(component)
    return component


def parse_sfizz(device, set_path, *, asset_root=None):
    component = extract_sfizz_component(device)
    if component is None:
        return None
    state = parse_component(component)
    set_path = Path(set_path)
    sfz = resolve_binding(set_path.parent, state.sfz_path, ".sfz")
    patch = {"kind": "sfizz", "sfz": str(sfz),
             "state": {"format": STATE_FORMAT, "version": state.version,
                       "data": base64.b64encode(repath_component(component, "", "")).decode("ascii")}}
    if asset_root is None:
        set_directory = set_path.resolve().parent
        asset_root = set_directory if sfz.is_relative_to(set_directory) else sfz.parent
    if dependencies := sfz_dependencies(sfz, asset_root):
        patch["sfz_dependencies"] = {key: str(path) for key, path in dependencies.items()}
    if state.scala_path:
        patch["tuning_file"] = str(resolve_binding(set_path.parent, state.scala_path, ".scl"))
    return patch
