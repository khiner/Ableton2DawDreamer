"""Read and edit gzipped Live Set XML used by regression tests."""
import gzip
import xml.etree.ElementTree as ET

def read(path):
    return ET.fromstring(gzip.decompress(path.read_bytes()))


def set_value(parent, path, value):
    node = parent.find(path)
    if node is None:
        raise ValueError(f"{parent.tag} lacks {path}")
    manual = node.find("Manual")
    (node if manual is None else manual).set("Value", str(value).lower() if isinstance(value, bool) else str(value))


def save(root, path):
    for element in root.iter():
        for key, value in element.attrib.items():
            if any(prefix in value for prefix in ("/Users/", "/Volumes/", "/private/tmp/", "/tmp/")):
                element.set(key, "")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(ET.tostring(root, encoding="utf-8", xml_declaration=True), mtime=0))
