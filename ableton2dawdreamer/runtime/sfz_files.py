"""Discover the local file graph for the relocatable SFZ text subset."""

import os
from pathlib import Path
import re

_TOKEN = re.compile(
    r'(?P<space>[ \t\r\n]+)|(?P<comment>//[^\r\n]*|/\*[\s\S]*?\*/)'
    r'|<(?P<header>[a-z_][a-z_0-9]*)>|#include[ \t]+"(?P<include>[^"\r\n]+)"'
    r'|#define[ \t]+(?P<define>\$\w+[ \t]+\S+)'
    r'|(?P<opcode>[A-Za-z0-9_]+)='
)
_VALUE_END = re.compile(r"\r|\n|<|//|/\*|[ \t]+(?=[A-Za-z0-9_]+=|#)")
_HEADERS = {"control", "global", "master", "group", "region", "curve", "effect"}


def resolve_binding(root, supplied, suffix=None):
    """Resolve a local sfizz file binding, including scale validation for .scl."""
    if not isinstance(supplied, str) or not supplied:
        raise ValueError("sfizz needs resolved file bindings")
    path = Path(root) / supplied
    if not path.is_file() or path.is_symlink() or (suffix and path.suffix.lower() != suffix):
        raise ValueError(f"invalid sfizz file binding: {supplied}")
    path = path.resolve()
    if suffix == ".scl":
        validate_scala(path)
    return path


def _tokens(path, macros):
    text = path.read_text(encoding="utf-8-sig")
    if "\0" in text:
        raise ValueError(f"NUL in SFZ text: {path.name}")
    def expand(value):
        def lookup(match):
            if match[0] not in macros:
                raise ValueError(f"undefined SFZ macro {match[0]} in {path.name}")
            return macros[match[0]]

        return re.sub(r"\$\w+", lookup, value) if macros is not None and "$" in value else value

    pos = 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if not match:
            if text.startswith("/*", pos):
                raise ValueError(f"unterminated SFZ comment: {path.name}")
            raise ValueError(f"unsupported SFZ syntax in {path.name} near {text[pos:pos + 25]!r}")
        kind, pos = match.lastgroup, match.end()
        if kind == "header":
            if match[kind] not in _HEADERS:
                raise ValueError(f"unsupported SFZ header <{match[kind]}>: {path.name}")
            yield kind, match[kind], ""
        elif kind == "define":
            if macros is None:
                raise ValueError(f"unsupported SFZ macro syntax in {path.name}")
            name, value = match[kind].split()
            replacement = expand(value)
            if len(replacement) > 4096:
                raise ValueError(f"excessive SFZ macro expansion in {path.name}")
            macros[name] = replacement
        elif kind == "include":
            yield kind, "", expand(match[kind])
        elif kind == "opcode":
            boundary = _VALUE_END.search(text, pos)
            end = boundary.start() if boundary else len(text)
            name, value = match[kind].lower(), text[pos:end].strip(" \t")
            if end == pos and pos < len(text) and text[pos] in " \t":
                raise ValueError(f"empty SFZ opcode {name}: {path.name}")
            value = expand(value)
            if "$" in value or name == "base64data":
                raise ValueError(f"unsupported SFZ macro or embedded data: {path.name}")
            yield kind, name, value
            pos = end


def _relative(raw, prefix=()):
    parts = [part for part in raw.replace("\\", "/").split("/") if part != "."]
    joined = [*prefix, *parts]
    first_named = next((i for i, part in enumerate(joined) if part != ".."), len(joined))
    if (not parts or "" in parts or any(ch in raw for ch in '\0\r\n:$"<>*?[]')
            or ".." in joined[first_named:]):
        raise ValueError(f"unsupported SFZ relative path {raw!r}")
    return joined


def sfz_dependencies(sfz, asset_root=None):
    """Return {map-directory-relative POSIX name: absolute Path} for a static SFZ."""
    return read_sfz(sfz, asset_root)[0]


def read_sfz(sfz, asset_root=None, *, drum_rack=False):
    """Return dependencies and ordered blocks with inherited region settings.

    sfizz 1.2.3 resolves nested includes and samples against the original map
    directory. Sample/default_path concatenation uses the region's current
    control block, including for inherited global/master/group samples.
    """
    sfz = resolve_binding(".", os.fspath(sfz), ".sfz")
    root = Path(asset_root).resolve() if asset_root is not None else sfz.parent
    if not sfz.is_relative_to(root):
        raise ValueError("SFZ map is outside its asset tree")
    files = {}
    # A rack consumes the expanded map. Portable sfizz bindings retain the
    # original text and must keep their static-path and stereo guarantees.
    macros = {} if drum_rack else None
    listings = {}
    visits = 0

    def file(raw, prefix=()):
        candidate = sfz.parent
        for part in _relative(raw, prefix):
            if part == "..":
                if candidate == root:
                    raise ValueError(f"SFZ dependency escapes the asset tree: {raw}")
                candidate = candidate.parent
            else:
                # Check exact names even on case-insensitive filesystems.
                if candidate not in listings and candidate.is_dir():
                    listings[candidate] = set(os.listdir(candidate))
                if part not in listings.get(candidate, ()):
                    raise ValueError(f"missing SFZ dependency: {raw}")
                candidate /= part
                if candidate.is_symlink():
                    raise ValueError(f"SFZ dependency is a symlink: {raw}")
        if not candidate.is_file() or candidate == sfz:
            raise ValueError(f"missing or unsupported SFZ dependency: {raw}")
        files[Path(os.path.relpath(candidate, sfz.parent)).as_posix()] = candidate
        return candidate

    def tokens(path, active):
        nonlocal visits
        visits += 1
        if path in active or len(active) >= 32 or visits > 1024:
            raise ValueError("cyclic or excessive SFZ includes")
        for kind, name, value in _tokens(path, macros):
            if kind == "include":
                yield from tokens(file(value), (*active, path))
            else:
                yield kind, name, value

    scope = {}
    default = ()
    blocks = []

    def block(header, fields):
        nonlocal default
        if header is None:
            if fields:
                raise ValueError("SFZ opcode outside a header")
            return
        if header == "control":
            blocks.append((header, dict(fields)))
            default = ()
            for name, value in fields:
                if name == "default_path":
                    if not value or value in ("./", ".\\"):
                        default = ()
                    else:
                        if not value.endswith(("/", "\\")):
                            raise ValueError("SFZ default_path must end with a directory separator")
                        default = _relative(value[:-1])
                elif name in ("image", "image_controls") and value:
                    file(value, default)
            return
        settings = {}
        for name, value in fields:
            if name == "key":
                settings.update(lokey=value, hikey=value, pitch_keycenter=value)
            elif name != "sample" or value:
                settings[name] = value
        if header in ("global", "master", "group"):
            order = ("global", "master", "group")
            for child in order[order.index(header):]:
                scope.pop(child, None)
            scope[header] = settings
            return
        if header == "region":
            settings = {key: value for level in (*scope.values(), settings) for key, value in level.items()}
            sample = settings.get("sample")
            if not sample and drum_rack and settings.get("trigger") in ("release", "release_key"):
                blocks.append((header, settings))
                return
            if not sample:
                raise ValueError("SFZ region has no sample or built-in generator")
            if sample.startswith("*"):
                if not re.fullmatch(r"\*[a-z0-9_]+", sample):
                    raise ValueError(f"unsupported SFZ generator {sample!r}")
            else:
                settings["sample"] = file(sample, default)
        blocks.append((header, settings))

    header, fields = None, []
    for kind, name, value in tokens(sfz, ()):
        if kind == "header":
            block(header, fields)
            header, fields = name, []
        else:
            if not drum_rack and name == "output" and value != "0":
                raise ValueError("unsupported SFZ non-stereo output routing")
            fields.append((name, value))
    block(header, fields)
    if not any(header == "region" for header, _ in blocks):
        raise ValueError("SFZ map has no regions")
    return files, blocks


def validate_scala(path):
    """Reject an invalid scale before sfizz can fall back to equal temperament."""
    rows = [line for line in path.read_text().splitlines() if not line.startswith("!")]
    try:
        count = int(rows[1].strip())
        degrees = [line for line in rows[2:] if line][:count]
        if not 1 <= count <= 64 or len(degrees) != count:
            raise ValueError
        for line in degrees:
            token = line.split()[0]
            if "." in token:
                cents = float(token)
                if not -24000 <= cents <= 24000:
                    raise ValueError
            else:
                parts = token.split("/")
                if len(parts) > 2 or any(not 0 < int(part) < 1 << 31 for part in parts):
                    raise ValueError
    except (IndexError, ValueError) as error:
        raise ValueError(f"invalid or unsupported sfizz Scala tuning: {path}") from error
