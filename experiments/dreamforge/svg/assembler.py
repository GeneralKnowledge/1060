"""E. Hybrid SVG assembly: editable vector layers + the painterly texture as an embedded raster, clipped per layer.

What is vector and what is raster (also written into the SVG's <desc>):
  vector  every colour region (paths), every fine mark (ellipses/circles), every layer's clip outline
  raster  one embedded image, the paint texture: brush streaks, relief, canvas and pigment variation that turn the
          vector colour base into the oil painting under mix-blend-mode: overlay (mid grey = no change)

Each layer group holds its vectors and a <use> of the texture clipped to that layer's own outline, so hiding a
layer hides its texture too. Texture intensity is the opacity of those <use> elements: set_texture_intensity()
changes it in the finished SVG without rebuilding any paths. Layers are Inkscape layers (inkscape:groupmode).
"""
import base64
import html
import io
import json
import re

import cv2

NS = ('xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
      'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"')


def embed_image(path, quality=90):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def assemble(out_path, width, height, layers, vectors, texture_path, intensity=1.0, settings=None, mode="hybrid",
             texture_quality=90):
    """layers: layer records in depth order; vectors: trace.vectorise output. mode: hybrid | pure."""
    order = sorted(layers, key=lambda L: L["depth"])
    parts = [f'<?xml version="1.0" encoding="UTF-8"?>\n<svg {NS} version="1.1" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">',
             "<title>DreamForge oil painting</title>",
             "<desc>" + html.escape(json.dumps({
                 "vector": "colour regions (path), fine marks (ellipse/circle), layer outlines (clipPath)",
                 "raster": "one embedded paint texture, overlay-blended, clipped per layer" if mode == "hybrid" else "none",
                 "settings": settings or {}})) + "</desc>", "<defs>"]
    if mode == "hybrid":
        parts.append(f'<image id="paint-texture" x="0" y="0" width="{width}" height="{height}" '
                     f'preserveAspectRatio="none" xlink:href="{embed_image(texture_path, texture_quality)}"/>')
    for L in order:
        sil = vectors[L["id"]]["silhouette"]
        if mode == "hybrid" and sil:
            parts.append(f'<clipPath id="clip-{L["id"]}">' + "".join(sil) + "</clipPath>")
    parts.append("</defs>")
    for L in order:
        v = vectors[L["id"]]
        parts.append(f'<g id="{L["id"]}" inkscape:groupmode="layer" inkscape:label="{html.escape(L["name"])}" '
                     f'data-type="{L["type"]}" data-depth="{L["depth"]}" data-confidence="{L["confidence"]}">')
        parts.append(f'<g id="{L["id"]}-vectors">' + "".join(v["paths"]) + "</g>")
        if mode == "hybrid" and v["silhouette"]:
            parts.append(f'<use id="{L["id"]}-texture" class="texture" xlink:href="#paint-texture" '
                         f'clip-path="url(#clip-{L["id"]})" style="mix-blend-mode:overlay;opacity:{intensity:.3f}"/>')
        parts.append("</g>")
    parts.append("</svg>\n")
    svg = "\n".join(parts)
    open(out_path, "w").write(svg)
    return svg


def set_texture_intensity(svg, value):
    """Change texture intensity in a finished SVG (no re-vectorisation)."""
    return re.sub(r'(class="texture"[^>]*style="mix-blend-mode:overlay;opacity:)[0-9.]+', lambda m: m.group(1) + f"{value:.3f}", svg)


def render(svg, width=None, height=None):
    """Rasterise with resvg (same engine family as browsers for static SVG) -> BGR uint8."""
    import numpy as np
    import resvg_py
    from PIL import Image
    png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=width, height=height))
    im = Image.open(io.BytesIO(png)).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
