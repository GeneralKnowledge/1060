"""The Research Workbench API and activity page (RW1): one API for the laptop page now and the iPhone and Discord
clients later (RW3). Binds 127.0.0.1 by default (reach it with an SSH tunnel, like the mind dashboard).

Reads (no token):
  GET  /                                       the activity page (projects, inbox, task tree, diagnostics, resources)
  GET  /api/projects                           projects with document and run counts
  GET  /api/inbox                              inbox items in dispatch order
  GET  /api/items/<item>                       one item with its task tree
  GET  /api/items/<item>/report                the report (JSON) rebuilt from the journal
  GET  /api/items/<item>/events?after=N        journal events of the item's run after seq N
  GET  /api/projects/<p>/diag                  diagnostics of every run in the project
  GET  /api/projects/<p>/memory?q=words        project memory (all, or matching)
  GET  /api/resources                          sampler summary
Writes (header `Authorization: Bearer $RW_TOKEN`; refused when RW_TOKEN is not set):
  POST /api/submit   {project, objective, priority?, due_ms?, settings?, client?}
  POST /api/answer   {item, task, text}
  POST /api/cancel   {item}
  POST /api/projects {name}
Document upload is not an API call in RW1: documents are added on the laptop (rw.py docs add), so no client can
make the laptop read an arbitrary path.
"""
from __future__ import annotations

import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import diag
import rwreport

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Research Workbench</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:14px system-ui,sans-serif;margin:16px;max-width:1100px;color:#222}h1{font-size:18px}
h2{font-size:15px;margin:18px 0 6px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;
padding:4px 6px;text-align:left;vertical-align:top}tr.sel{background:#eef}pre{background:#f6f6f6;padding:8px;
white-space:pre-wrap;font-size:12px}.s-done{color:#070}.s-failed{color:#b00}.s-running{color:#06c}
@media(prefers-color-scheme:dark){body{background:#111;color:#ddd}pre{background:#1c1c1c}tr.sel{background:#223}}
</style></head><body><h1>Research Workbench</h1>
<h2>Inbox</h2><table id="inbox"></table><h2>Task tree</h2><pre id="tree">select an item</pre>
<h2>Diagnostics</h2><pre id="diag"></pre><h2>Resources</h2><pre id="res"></pre>
<script>
let sel=null;
const j=u=>fetch(u).then(r=>r.json());
function esc(s){return String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function tree(n,d){let s='  '.repeat(d)+'- ['+n.state+(n.level?'/'+n.level:'')+'] '+n.title+(n.error?'  ('+n.error.slice(0,80)+')':'')+'\\n';
 for(const c of (n.children_tasks||[]))s+=tree(c,d+1);return s}
async function tick(){
 const inbox=await j('/api/inbox');
 document.getElementById('inbox').innerHTML='<tr><th>item</th><th>project</th><th>state</th><th>priority</th><th>objective</th></tr>'+
  inbox.map(i=>`<tr class="${i.item_id==sel?'sel':''}" onclick="sel='${i.item_id}';tick()"><td>${i.item_id}</td><td>${esc(i.project)}</td>`+
  `<td class="s-${i.state}">${i.state}</td><td>${i.priority}</td><td>${esc(i.objective.slice(0,120))}</td></tr>`).join('');
 if(sel){const it=await j('/api/items/'+sel);document.getElementById('tree').textContent=it.tree?tree(it.tree.root,0):'(not started)';
  const d=await j('/api/projects/'+it.project_id+'/diag?run='+(it.run_id||''));document.getElementById('diag').textContent=d.text||'';}
 document.getElementById('res').textContent=JSON.stringify(await j('/api/resources'),null,1);
}
tick();setInterval(tick,3000);
</script></body></html>"""


def handler(rw):
    token = os.environ.get("RW_TOKEN", "")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj, ensure_ascii=False, default=str).encode(), "application/json; charset=utf-8",
                       code)

        def _item(self, iid):
            it = rw.item(iid)
            p = rw.project(it["project_id"])
            it["project"] = p.name
            if it["run_id"]:
                it["tree"] = p.wb.tree(it["run_id"])
            return it, p

        def do_GET(self):
            u = urlparse(self.path)
            qs = {k: v[-1] for k, v in parse_qs(u.query).items()}
            parts = [x for x in u.path.split("/") if x]
            try:
                if not parts:
                    return self._send(PAGE.encode(), "text/html; charset=utf-8")
                if parts == ["api", "projects"]:
                    return self._json([rw.project(p["project_id"]).info() for p in rw.projects()])
                if parts == ["api", "inbox"]:
                    return self._json([{**i, "project": rw.project(i["project_id"]).name} for i in rw.inbox()])
                if parts == ["api", "resources"]:
                    return self._json(diag.resources(str(rw.root / "resources.csv")))
                if len(parts) >= 3 and parts[:2] == ["api", "items"]:
                    it, p = self._item(parts[2])
                    if len(parts) == 3:
                        return self._json(it)
                    if parts[3] == "report" and it["run_id"]:
                        return self._json(rwreport.build(p, it["run_id"]))
                    if parts[3] == "events" and it["run_id"]:
                        return self._json(p.wb.events(it["run_id"], after=int(qs.get("after", 0)), limit=500))
                if len(parts) == 4 and parts[:2] == ["api", "projects"]:
                    p = rw.project(parts[2])
                    if parts[3] == "diag":
                        runs = [qs["run"]] if qs.get("run") else [r["run_id"] for r in p.wb.runs()]
                        ds = [diag.run_diag(p, r) for r in runs if r]
                        return self._json({"runs": ds, "text": "\n\n".join(diag.text(d) for d in ds)})
                    if parts[3] == "memory":
                        return self._json(p.memory.recall(qs["q"]) if qs.get("q") else p.memory.items())
                return self._json({"error": "not found"}, 404)
            except KeyError as e:
                return self._json({"error": str(e)}, 404)
            except (BrokenPipeError, ConnectionResetError):
                return None

        def do_POST(self):
            given = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            if not token or not hmac.compare_digest(given, token):
                return self._json({"error": "writes need RW_TOKEN on the server and the same bearer token"}, 401)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
                path = urlparse(self.path).path
                if path == "/api/submit":
                    iid = rw.submit(body["project"], body["objective"], body.get("priority", "interactive"),
                                    body.get("due_ms"), str(body.get("client", "api"))[:40], body.get("settings") or {})
                    return self._json({"item_id": iid})
                if path == "/api/answer":
                    it = rw.item(body["item"])
                    rw.project(it["project_id"]).wb.answer(it["run_id"], body["task"], str(body["text"])[:2000])
                    rw.log("answered", it["project_id"], body["item"], task=body["task"])
                    return self._json({"ok": True})
                if path == "/api/cancel":
                    return self._json({"state": rw.cancel(body["item"])})
                if path == "/api/projects":
                    return self._json(rw.create_project(str(body["name"])[:120]).info())
                return self._json({"error": "not found"}, 404)
            except (KeyError, ValueError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
    return H


def make_server(rw, port=8197, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), handler(rw))


def serve(rw, port=8197, host="127.0.0.1"):
    srv = make_server(rw, port, host)
    print(f"Research Workbench on http://{host}:{port}/  (writes {'enabled' if os.environ.get('RW_TOKEN') else 'off: set RW_TOKEN'})")
    srv.serve_forever()
