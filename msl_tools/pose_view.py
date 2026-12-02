"""Pose файлуудыг браузерт жагсаалтаас дараад харах.

  python msl_tools/pose_view.py --root C:\\msl-data
  python msl_tools/pose_view.py --root C:\\msl-data --root "G:\\My Drive\\MSL-1\\msl-data"

Браузер автоматаар нээгдэнэ (http://127.0.0.1:8765). Хайх талбарт үг бичээд,
жагсаалтаас дарахад тоглуулна. ↑/↓ товч: өмнөх/дараах, Space: зогсоох.
mnsl клипүүдэд гар буусан (тооцоогүй) хэсэг бүдэг харагдана.
Хаахдаа энэ цонхонд Ctrl+C дарна.

Уншдаг файлууд: <root>/03_processed/segments.jsonl ба <root>/mnsl/segments.jsonl
"""
import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from common import data_root, die, ok

PARTS = ["POSE_LANDMARKS", "FACE_LANDMARKS", "LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"]
BODY_POINTS = 25  # 25-аас хойш нь хөлийн цэгүүд (дохионд хэрэггүй)


def load_rows(roots):
    rows = {}
    for root in roots:
        for sub in ("03_processed", "mnsl"):
            f = root / sub / "segments.jsonl"
            if not f.exists():
                continue
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    r["_path"] = str(root / sub / r["pose_file"])
                    rows.setdefault(r["segment_id"], r)
    return rows


def pose_json(row):
    """Кадр бүрийн 2D цэгүүд (илрээгүй цэг = null) + шугамууд."""
    from pose_format import Pose
    with open(row["_path"], "rb") as f:
        pose = Pose.read(f.read())
    comps = {c.name: c for c in pose.header.components}
    data, conf = pose.body.data[:, 0], pose.body.confidence[:, 0]
    start, parts = 0, {}
    for c in pose.header.components:
        parts[c.name] = (start, start + len(c.points))
        start += len(c.points)
    out = {"fps": float(pose.body.fps), "w": pose.header.dimensions.width,
           "h": pose.header.dimensions.height, "parts": {}}
    for name in PARTS:
        a, b = parts[name]
        if name == "POSE_LANDMARKS":
            b = a + BODY_POINTS
        xy = data[:, a:b, :2].round().astype(int).tolist()
        cf = conf[:, a:b] > 0
        frames = [[p if cf[t, i] else None for i, p in enumerate(fr)] for t, fr in enumerate(xy)]
        limbs = [] if name == "FACE_LANDMARKS" else \
            [l for l in comps[name].limbs if l[0] < b - a and l[1] < b - a]
        out["parts"][name] = {"frames": frames, "limbs": limbs}
    n = len(data)
    if row.get("source") == "mnsl_dict":  # mnsl: start/end_ms нь клип доторх тайрсан хэсэг
        fps = out["fps"]
        out["window"] = [int(row["start_ms"] / 1000 * fps), min(n, int(round(row["end_ms"] / 1000 * fps)))]
    else:
        out["window"] = [0, n]
    return out


PAGE = """<!doctype html><html lang="mn"><head><meta charset="utf-8"><title>Pose харагч</title>
<style>
body{margin:0;font:14px system-ui,sans-serif;display:flex;height:100vh;background:#111;color:#eee}
#side{width:380px;display:flex;flex-direction:column;border-right:1px solid #333}
#side input,#side select{margin:8px;padding:6px;background:#222;color:#eee;border:1px solid #444}
#list{flex:1;overflow:auto}
.it{padding:6px 10px;border-bottom:1px solid #222;cursor:pointer}
.it:hover{background:#1d2a3a}.it.on{background:#24496e}
.it small{color:#999;display:block}.bad{color:#e88}
#main{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px}
#txt{font-size:20px;max-width:90%;text-align:center;min-height:1.4em}
#info{color:#aaa}canvas{background:#000;max-width:95%;max-height:75vh}
button{padding:6px 14px;background:#333;color:#eee;border:1px solid #555;cursor:pointer}
</style></head><body>
<div id="side"><input id="q" placeholder="Хайх (текст, gloss, id)...">
<select id="f"><option value="">Бүгд</option><option value="sign">mnsl: дохио</option>
<option value="sentence">mnsl: өгүүлбэр</option><option value="news">Мэдээ</option>
<option value="bad">Ашиглахгүй (usable=false)</option></select>
<div id="list"></div></div>
<div id="main"><div id="txt">Жагсаалтаас сонгоно уу</div><canvas id="cv" width="640" height="512"></canvas>
<div><button id="pp">⏸</button> <button id="sp">1x</button> <span id="info"></span></div></div>
<script>
const COL={POSE_LANDMARKS:'#bbb',FACE_LANDMARKS:'#6c8',LEFT_HAND_LANDMARKS:'#f80',RIGHT_HAND_LANDMARKS:'#4af'};
let rows=[],shown=[],cur=-1,pose=null,t=0,playing=true,speed=1,last=0;
const cv=document.getElementById('cv'),cx=cv.getContext('2d');
fetch('/list').then(r=>r.json()).then(d=>{rows=d;render()});
function match(r){const q=document.getElementById('q').value.toLowerCase(),f=document.getElementById('f').value;
 if(f==='news'&&r.source==='mnsl_dict')return false;
 if((f==='sign'||f==='sentence')&&r.kind!==f)return false;
 if(f==='bad'&&r.usable)return false;
 return !q||(r.text+' '+r.gloss+' '+r.id).toLowerCase().includes(q)}
function render(){shown=rows.filter(match).slice(0,1000);const L=document.getElementById('list');
 L.innerHTML=shown.map((r,i)=>`<div class="it" data-i="${i}">${esc(r.text||'(текстгүй)')}<small class="${r.usable?'':'bad'}">${r.id} · ${r.dur}с · гар ${Math.round(r.hands*100)}%${r.gloss?' · '+esc(r.gloss):''}</small></div>`).join('');
 L.onclick=e=>{const d=e.target.closest('.it');if(d)open(+d.dataset.i)}}
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
document.getElementById('q').oninput=render;document.getElementById('f').onchange=render;
function open(i){if(i<0||i>=shown.length)return;cur=i;
 document.querySelectorAll('.it').forEach(e=>e.classList.toggle('on',+e.dataset.i===i));
 const el=document.querySelector(`.it[data-i="${i}"]`);if(el)el.scrollIntoView({block:'nearest'});
 const r=shown[i];document.getElementById('txt').textContent=r.text||'(текстгүй)';
 fetch('/pose?id='+encodeURIComponent(r.id)).then(x=>x.json()).then(p=>{pose=p;cv.width=p.w;cv.height=p.h;t=0;playing=true;document.getElementById('pp').textContent='⏸'})}
function draw(){if(!pose)return;const n=pose.parts.POSE_LANDMARKS.frames.length,f=Math.min(n-1,Math.floor(t));
 const [a,b]=pose.window,dim=f<a||f>=b;cx.fillStyle='#000';cx.fillRect(0,0,cv.width,cv.height);
 cx.globalAlpha=dim?0.25:1;
 for(const [name,p] of Object.entries(pose.parts)){const pts=p.frames[f];cx.strokeStyle=cx.fillStyle=COL[name];
  cx.lineWidth=name==='POSE_LANDMARKS'?3:2;cx.beginPath();
  for(const [i,j] of p.limbs){if(pts[i]&&pts[j]){cx.moveTo(pts[i][0],pts[i][1]);cx.lineTo(pts[j][0],pts[j][1])}}cx.stroke();
  const rad=name==='FACE_LANDMARKS'?1:2.5;
  for(const q of pts)if(q){cx.beginPath();cx.arc(q[0],q[1],rad,0,7);cx.fill()}}
 cx.globalAlpha=1;
 document.getElementById('info').textContent=`кадр ${f+1}/${n}`+(dim?' · гар буусан хэсэг (тооцохгүй)':'')}
function loop(ts){if(pose&&playing){const n=pose.parts.POSE_LANDMARKS.frames.length;t+=(ts-last)/1000*pose.fps*speed;if(t>=n)t=0}
 last=ts;draw();requestAnimationFrame(loop)}requestAnimationFrame(loop);
document.getElementById('pp').onclick=()=>{playing=!playing;document.getElementById('pp').textContent=playing?'⏸':'▶'};
document.getElementById('sp').onclick=e=>{speed=speed===1?0.5:speed===0.5?0.25:1;e.target.textContent=speed+'x'};
document.onkeydown=e=>{if(e.target.id==='q')return;
 if(e.key==='ArrowDown'){open(cur+1);e.preventDefault()}else if(e.key==='ArrowUp'){open(cur-1);e.preventDefault()}
 else if(e.key===' '){document.getElementById('pp').click();e.preventDefault()}};
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", action="append", help="дата хавтас; хэд хэдэн удаа өгч болно")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    roots = [data_root(r) for r in (args.root or [None])]
    rows = load_rows(roots)
    if not rows:
        die(f"segments.jsonl олдсонгүй: {', '.join(map(str, roots))}")
    listing = json.dumps([{"id": k, "text": r.get("text_mn", ""), "gloss": r.get("gloss", ""),
                           "kind": r.get("kind", "news"), "source": r.get("source", ""),
                           "dur": r.get("duration_s", 0), "hands": r.get("hands_visible", 0),
                           "usable": r.get("usable", True)} for k, r in rows.items()],
                         ensure_ascii=False).encode("utf-8")

    class H(BaseHTTPRequestHandler):
        def send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self.send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/list":
                self.send(listing, "application/json")
            elif u.path == "/pose":
                row = rows.get(parse_qs(u.query).get("id", [""])[0])
                if not row or not Path(row["_path"]).exists():
                    self.send_error(404, "pose file not found")
                    return
                self.send(json.dumps(pose_json(row)).encode(), "application/json")
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass

    url = f"http://127.0.0.1:{args.port}"
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    ok(f"{len(rows)} клип ачааллаа. Браузерт: {url}  (хаах: Ctrl+C)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
