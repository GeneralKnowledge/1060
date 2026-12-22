"""Make a Godot web export fit hosts with a per-file size cap (claude.ai artifacts: 32 MiB a file).

Splits index.wasm into parts and adds a small loader to index.html that joins them when the engine fetches
index.wasm. Nothing else changes: the game, its data and its pack are as exported.

    python web_pack.py build/web [--part-mb 24]
"""
import argparse
from pathlib import Path

LOADER = """<script>
// Joins the split engine (web_pack.py) when Godot asks for index.wasm.
{
const parts = %s, pckParts = %s, real = window.fetch.bind(window);
const unb64 = t => { const s = atob(t.replace(/\\s/g, '')), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; };
window.fetch = async (u, o) => {
  const path = String(u).split('?')[0];
  if (path.endsWith('index.pck') && pckParts.length) {
    const bufs = await Promise.all(pckParts.map(p => real(p).then(r => { if (!r.ok) throw new Error(p + ' ' + r.status); return r.text(); })));
    return new Response(new Blob(bufs.map(unb64)), {status: 200, headers: {'Content-Type': 'application/octet-stream'}});
  }
  if (!path.endsWith('index.wasm')) return real(u, o);
  const bufs = await Promise.all(parts.map(p => real(p).then(r => { if (!r.ok) throw new Error(p + ' ' + r.status); return r.arrayBuffer(); })));
  return new Response(new Blob(bufs), {status: 200, headers: {'Content-Type': 'application/wasm'}});
};
}
</script>
"""
META = '<meta name="claude:search" content="A living medieval atlas: a 3D replay of a simulated region with three villages, a market, roads and a river. Step through the months, click houses, fields, roads and people to inspect them, and open story cards for robberies, raids and watches.">\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--part-mb", type=int, default=24)
    ap.add_argument("--pck-as-text", action="store_true", help="hosts that refuse .pck: ship it base64 in a .txt")
    a = ap.parse_args()
    d = Path(a.dir)
    wasm = d / "index.wasm"
    data = wasm.read_bytes()
    size = a.part_mb * 1024 * 1024
    names = []
    for i in range(0, len(data), size):
        n = f"index-part{len(names)}.wasm"
        (d / n).write_bytes(data[i:i + size])
        names.append(n)
    wasm.unlink()
    html = (d / "index.html").read_text()
    pck_names = []
    if a.pck_as_text:             # base64 in .txt parts, each under the per-file cap once encoded
        import base64
        pck = d / "index.pck"
        raw = pck.read_bytes()
        step = (size * 3 // 4) // 3 * 3
        for i in range(0, len(raw), step):
            n = f"index.pck.part{len(pck_names)}.b64.txt"
            (d / n).write_bytes(base64.encodebytes(raw[i:i + step]))
            pck_names.append(n)
        pck.unlink()
    loader = LOADER % ("[" + ", ".join(f"'{n}'" for n in names) + "]", "[" + ", ".join(f"'{n}'" for n in pck_names) + "]")
    html = html.replace('<script src="index.js"></script>', loader + '\t\t<script src="index.js"></script>', 1)
    if "claude:search" not in html:
        html = html.replace("</title>", "</title>\n" + META, 1)
    (d / "index.html").write_text(html)
    print(names + pck_names)


if __name__ == "__main__":
    main()
