#!/usr/bin/env python3
"""Browser front end for the assistant: talk with the microphone, show a camera snapshot or a picture file, and
hear the reply. The laptop is headless, so the browser on your own computer is the microphone, camera and speaker:

    laptop:  python3 web.py --port 8091          (plus the same MM_* settings as assistant.py)
    yours:   ssh -N -L 8091:127.0.0.1:8091 red@<laptop>   then open http://localhost:8091

Browsers allow the microphone and camera on http://localhost, which is why the tunnel is used instead of the
laptop's address. The page records 16 kHz mono WAV itself, so the laptop needs no ffmpeg.
"""
import argparse
import base64
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from assistant import Session, add_common   # noqa: E402

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Assistant</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:16px system-ui,sans-serif;max-width:760px;margin:20px auto;padding:0 12px;color:#222}
button{font-size:16px;padding:10px 16px;margin:4px 4px 4px 0;border-radius:8px;border:1px solid #888;background:#f4f4f4}
button.rec{background:#c62828;color:#fff}#log div{margin:10px 0;padding:8px 10px;border-radius:8px}
.u{background:#eef3ff}.b{background:#f0f7ee}.m{color:#666;font-size:13px}video,img.prev{max-width:240px;border-radius:8px}
input[type=text]{width:60%;font-size:16px;padding:8px}</style></head><body>
<h2>Assistant</h2>
<div><button id="talk">Hold to talk</button><button id="cam">Camera</button><button id="snap" disabled>Snapshot</button>
<label><input type="file" id="file" accept="image/*"> picture</label></div>
<div><video id="v" autoplay playsinline muted hidden></video> <img id="prev" class="prev" hidden></div>
<div><input type="text" id="txt" placeholder="or type"><button id="send">Send</button>
<button id="reset">New conversation</button></div>
<div id="log"></div>
<script>
const $=id=>document.getElementById(id); let img=null, rec=null, tSend=0, lastTurn=0;
function addLog(cls,html){const d=document.createElement('div');d.className=cls;d.innerHTML=html;$('log').prepend(d)}
function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
let actx=null;
function audioCtx(){ if(!actx) actx=new AudioContext(); if(actx.state==='suspended') actx.resume(); return actx; }
async function turn(body){
  if(img){body.image_b64=img;}
  const ac=audioCtx(); let nextT=0, firstPlay=null, sources=[];
  tSend=performance.now(); addLog('m','thinking...'); const wait=$('log').firstChild;
  const u=document.createElement('div'); u.className='u'; u.innerHTML='<b>you:</b> '+esc(body.text||'');
  const bot=document.createElement('div'); bot.className='b'; bot.innerHTML='<b>assistant:</b> <span></span><br><span class=m></span>';
  let shown=false; const show=()=>{ if(!shown){ wait.remove(); $('log').prepend(u); $('log').prepend(bot); shown=true; } };
  const r=await fetch('/api/turn',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!r.ok){ show(); const j=await r.json().catch(()=>({})); bot.innerHTML='error: '+esc(j.error||r.status); return; }
  const rd=r.body.getReader(), dec=new TextDecoder(); let buf='', done=null;
  while(true){
    const {value,done:end}=await rd.read(); if(end)break; buf+=dec.decode(value,{stream:true});
    let i; while((i=buf.indexOf('\n'))>=0){ const line=buf.slice(0,i); buf=buf.slice(i+1); if(!line.trim())continue;
      const ev=JSON.parse(line);
      if(ev.type==='error'){ show(); bot.innerHTML='error: '+esc(ev.error); continue; }
      if(ev.type==='heard'){ show(); u.innerHTML='<b>you said:</b> '+esc(ev.text); }
      if(ev.type==='observation'){ show(); u.innerHTML+='<br><span class=m>saw: '+esc(ev.text)+'</span>'; }
      if(ev.type==='text'){ show(); bot.children[1].textContent+=ev.delta; }
      if(ev.type==='audio'){   // play each sentence as soon as it arrives, back to back
        const bytes=Uint8Array.from(atob(ev.wav_b64),c=>c.charCodeAt(0));
        const ab=await ac.decodeAudioData(bytes.buffer); const src=ac.createBufferSource(); src.buffer=ab; src.connect(ac.destination);
        const at=Math.max(ac.currentTime+0.02,nextT); src.start(at); nextT=at+ab.duration; sources.push(src);
        if(firstPlay===null){ firstPlay=(performance.now()-tSend)/1000+(at-ac.currentTime); } }
      if(ev.type==='done'){ done=ev.result; }
    }
  }
  show(); img=null; $('prev').hidden=true; playing=sources;
  if(done){ lastTurn=done.turn; const tm=done.timings||{}; if(firstPlay!==null) tm.playback_start_s=+firstPlay.toFixed(3);
    bot.lastChild.textContent=JSON.stringify(tm);
    if(firstPlay!==null) fetch('/api/metric',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({turn:done.turn,playback_start_s:firstPlay,first_audio_s:tm.first_audio_s,turn_s:tm.turn_s})}); }
}
let playing=[];
function stopPlayback(){ for(const s of playing){ try{s.stop()}catch(e){} } playing=[]; }
function wav16k(chunks,rate){
  let n=chunks.reduce((a,c)=>a+c.length,0), x=new Float32Array(n), o=0; for(const c of chunks){x.set(c,o);o+=c.length}
  const m=Math.floor(n*16000/rate), y=new Int16Array(m);
  for(let i=0;i<m;i++){const v=x[Math.min(n-1,Math.floor(i*rate/16000))];y[i]=Math.max(-1,Math.min(1,v))*32767}
  const b=new ArrayBuffer(44+m*2), d=new DataView(b), w=(o,s)=>{for(let i=0;i<s.length;i++)d.setUint8(o+i,s.charCodeAt(i))};
  w(0,'RIFF');d.setUint32(4,36+m*2,true);w(8,'WAVE');w(12,'fmt ');d.setUint32(16,16,true);d.setUint16(20,1,true);
  d.setUint16(22,1,true);d.setUint32(24,16000,true);d.setUint32(28,32000,true);d.setUint16(32,2,true);d.setUint16(34,16,true);
  w(36,'data');d.setUint32(40,m*2,true);new Int16Array(b,44).set(y);
  let s='';const u=new Uint8Array(b);for(let i=0;i<u.length;i+=32768)s+=String.fromCharCode.apply(null,u.subarray(i,i+32768));return btoa(s)}
async function startRec(){
  const st=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}});
  const ac=new AudioContext(), src=ac.createMediaStreamSource(st), p=ac.createScriptProcessor(4096,1,1), chunks=[];
  p.onaudioprocess=e=>chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(p);p.connect(ac.destination); rec={st,ac,p,chunks}; $('talk').classList.add('rec');stopPlayback();audioCtx();
}
async function stopRec(){
  if(!rec)return; const {st,ac,p,chunks}=rec; rec=null; $('talk').classList.remove('rec');
  p.disconnect(); st.getTracks().forEach(t=>t.stop()); const rate=ac.sampleRate; await ac.close();
  if(chunks.length<3)return; turn({audio_b64:wav16k(chunks,rate),text:$('txt').value}); $('txt').value='';
}
$('talk').onmousedown=$('talk').ontouchstart=e=>{e.preventDefault();startRec()};
$('talk').onmouseup=$('talk').ontouchend=$('talk').onmouseleave=e=>{e.preventDefault();stopRec()};
$('send').onclick=()=>{audioCtx();const t=$('txt').value.trim(); if(t||img){turn({text:t});$('txt').value=''}};
$('txt').onkeydown=e=>{if(e.key==='Enter')$('send').onclick()};
$('reset').onclick=async()=>{await fetch('/api/reset',{method:'POST'});addLog('m','new conversation (long-term memory kept)')};
$('cam').onclick=async()=>{$('v').srcObject=await navigator.mediaDevices.getUserMedia({video:{width:640}});$('v').hidden=false;$('snap').disabled=false};
$('snap').onclick=()=>{const v=$('v'),c=document.createElement('canvas');c.width=v.videoWidth;c.height=v.videoHeight;
  c.getContext('2d').drawImage(v,0,0);const u=c.toDataURL('image/jpeg',0.85);img=u.split(',')[1];$('prev').src=u;$('prev').hidden=false};
$('file').onchange=e=>{const f=e.target.files[0];if(!f)return;const r=new FileReader();
  r.onload=()=>{img=r.result.split(',')[1];$('prev').src=r.result;$('prev').hidden=false};r.readAsDataURL(f)};
</script></body></html>"""


def wav_bytes(samples, sr):
    import io
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, samples, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def make_handler(S, lock):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/memory":
                return self._send(200, S.mem.facts)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > 32 << 20:
                return self._send(413, {"error": "too large"})
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/metric":     # browser-measured: time from end of input to audible reply
                with open(os.path.join(S.dir, "playback.jsonl"), "a") as f:
                    f.write(json.dumps(body) + "\n")
                return self._send(200, {"ok": True})
            if self.path == "/api/reset":
                with lock:
                    S.reset(keep_memory=True)
                return self._send(200, {"ok": True})
            if self.path != "/api/turn":
                return self._send(404, {"error": "not found"})
            with tempfile.TemporaryDirectory() as td, lock:     # one turn at a time
                started = False
                try:
                    aud = img = None
                    if body.get("audio_b64"):
                        aud = os.path.join(td, "q.wav")
                        open(aud, "wb").write(base64.b64decode(body["audio_b64"]))
                    if body.get("image_b64"):
                        img = os.path.join(S.dir, f"picture_{S.turn + 1}.jpg")   # kept: the memory may refer to it
                        open(img, "wb").write(base64.b64decode(body["image_b64"]))
                    started = True
                    self.send_response(200)          # NDJSON, one event per line, connection closes at the end
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    wlock = threading.Lock()

                    def send(ev):
                        if ev.get("type") == "audio":
                            ev = {"type": "audio", "sentence": ev["sentence"], "t": ev["t"],
                                  "wav_b64": base64.b64encode(wav_bytes(ev["samples"], ev["sr"])).decode()}
                        with wlock:
                            try:
                                self.wfile.write(json.dumps(ev).encode() + b"\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                pass

                    res = S.run_turn(body.get("text") or None, aud, img, None, defer_memory=True, on_event=send)
                    res.pop("wav", None)
                    send({"type": "done", "result": res})
                    S.flush_memory()        # after the reply has gone out; the next turn waits for it (lock)
                except Exception as e:      # report to the page instead of dropping the connection
                    if not started:
                        return self._send(500, {"type": "error", "error": f"{type(e).__name__}: {e}"})
                    try:
                        self.wfile.write(json.dumps({"type": "error", "error": f"{type(e).__name__}: {e}"}).encode() + b"\n")
                    except Exception:
                        pass
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()
    S = Session(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(S, threading.Lock()))
    print(f"assistant page on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
