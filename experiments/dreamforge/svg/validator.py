"""SVG checks: well-formed XML, namespaces, size + viewBox, every internal reference resolves, nothing external,
every embedded image decodes, element counts. Returns a dict; "ok" is False with the reasons in "errors"."""
import base64
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np

SVG, XL = "{http://www.w3.org/2000/svg}", "{http://www.w3.org/1999/xlink}"


def validate(svg_text):
    errors, info = [], {}
    try:
        root = ET.fromstring(svg_text.encode())
    except ET.ParseError as e:
        return {"ok": False, "errors": [f"XML: {e}"]}
    if root.tag != SVG + "svg":
        errors.append(f"root is {root.tag}, not svg in the SVG namespace")
    for a in ("width", "height", "viewBox"):
        if not root.get(a):
            errors.append(f"missing {a}")
    ids = {e.get("id") for e in root.iter() if e.get("id")}
    refs = set()
    for e in root.iter():
        for k, v in e.attrib.items():
            for m in re.finditer(r"url\(#([^)]+)\)", v):
                refs.add(m.group(1))
            if k in (XL + "href", "href"):
                if v.startswith("#"):
                    refs.add(v[1:])
                elif v.startswith("data:image/"):
                    try:
                        raw = base64.b64decode(v.split(",", 1)[1])
                        if cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED) is None:
                            errors.append(f"embedded image in {e.get('id')} does not decode")
                    except Exception as ex:   # noqa: BLE001
                        errors.append(f"embedded image in {e.get('id')}: {ex}")
                else:
                    errors.append(f"external reference {v[:60]} (not self-contained)")
    missing = refs - ids
    if missing:
        errors.append(f"unresolved references: {sorted(missing)[:5]}")
    tags = {}
    for e in root.iter():
        t = e.tag.replace(SVG, "")
        tags[t] = tags.get(t, 0) + 1
    info["elements"] = {k: tags[k] for k in ("path", "ellipse", "circle", "g", "use", "image", "clipPath") if k in tags}
    info["layers"] = [g.get("id") for g in root.findall(SVG + "g")
                      if g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer"]
    info["bytes"] = len(svg_text.encode())
    return {"ok": not errors, "errors": errors, **info}
