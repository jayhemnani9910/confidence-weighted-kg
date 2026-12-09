"""Phase 0, step 3b (CPU): label a blind sheet in the browser, one triple at a time.

    python experiments/25_label_sheet.py data/run2/to_label.csv
then open http://127.0.0.1:8765

Keys: 1 = correct per the passage, 0 = incorrect, Backspace = clear,
Left/Right = move. Every key press saves the sheet at once (atomic replace), so
closing the tab or stopping the server loses nothing. Only the `label` column
changes. The page shows no model scores.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHOWN = ["row_id", "label", "subject", "relation", "object", "title", "passage_text"]
TARGET_WRONG = 50


def load(sheet: Path) -> pd.DataFrame:
    df = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    missing = [c for c in SHOWN if c not in df.columns]
    if missing:
        raise SystemExit(f"{sheet} is missing columns {missing}; is it a blind sheet?")
    return df


def set_label(df: pd.DataFrame, row_id: str, label: str) -> None:
    if label not in ("1", "0", ""):
        raise ValueError(f"label must be 1, 0 or empty, got {label!r}")
    hit = df.index[df["row_id"] == row_id]
    if len(hit) != 1:
        raise KeyError(f"row_id {row_id!r} matches {len(hit)} rows")
    df.loc[hit[0], "label"] = label


def save(df: pd.DataFrame, sheet: Path) -> None:
    tmp = sheet.with_name(sheet.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, sheet)


def counts(df: pd.DataFrame) -> dict:
    lab = df["label"]
    return {"labeled": int((lab != "").sum()), "wrong": int((lab == "0").sum()),
            "total": len(df), "target_wrong": TARGET_WRONG}


PAGE = """<!doctype html><meta charset="utf-8"><title>Label triples</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;
 background:#1b1b1d;color:#e6e6e6}
#bar{display:flex;gap:16px;font-size:14px;color:#aaa}
#triple{font-size:22px;margin:18px 0;padding:14px;border:1px solid #444;border-radius:8px}
#triple b{color:#9cdcfe} #triple i{color:#c9a0ff;font-style:normal}
#label{font-size:18px;margin:8px 0} .c1{color:#6c6} .c0{color:#e66}
#passage{white-space:pre-wrap;color:#ccc;border-left:3px solid #444;padding-left:12px}
mark{background:#4a4320;color:inherit} #help{font-size:13px;color:#888;margin-top:20px}
</style>
<div id="err" style="color:#f66;font-weight:bold"></div>
<div id="bar"><span id="pos"></span><span id="prog"></span><span id="title"></span></div>
<div id="triple"></div><div id="label"></div><div id="passage"></div>
<div id="help">1 correct &middot; 0 wrong &middot; Backspace clear &middot;
 &larr; &rarr; move &middot; n next unlabeled. Judge only against the passage.</div>
<script>
let rows=[], i=0, c={};
const esc=s=>s.replace(/[&<>]/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[ch]));
function mark(text, words){
  let out=esc(text);
  for(const w of words){ if(w.trim().length<2) continue;
    const re=new RegExp(esc(w).replace(/[.*+?^${}()|[\\]\\\\]/g,'\\\\$&'),'gi');
    out=out.replace(re,m=>'<mark>'+m+'</mark>'); }
  return out;
}
function show(){
  const r=rows[i];
  document.getElementById('pos').textContent=`row ${i+1} / ${rows.length}`;
  document.getElementById('prog').textContent=
    `labeled ${c.labeled} · wrong ${c.wrong} / ${c.target_wrong} target`;
  document.getElementById('title').textContent=r.title.replace(/_/g,' ');
  document.getElementById('triple').innerHTML=
    `<b>${esc(r.subject)}</b> &mdash; <i>${esc(r.relation)}</i> &mdash; <b>${esc(r.object)}</b>`;
  const L=document.getElementById('label');
  L.className=r.label==='1'?'c1':r.label==='0'?'c0':'';
  L.textContent=r.label==='1'?'correct':r.label==='0'?'wrong':'not labeled';
  document.getElementById('passage').innerHTML=mark(r.passage_text,[r.subject,r.object]);
}
let saving=Promise.resolve();
function setLabel(v){
  // update the page now, send saves one at a time in key-press order
  const r=rows[i];
  r.label=v;
  if(v!=='' && i<rows.length-1) i++;
  show();
  saving=saving.then(async()=>{
    const res=await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({row_id:r.row_id,label:v})});
    if(!res.ok) throw new Error(await res.text());
    c=await res.json(); show();
  }).catch(e=>{
    document.getElementById('err').textContent=
      `SAVE FAILED at row ${r.row_id}: ${e.message}. Reload the page before going on.`;
  });
}
function nextUnlabeled(){
  for(let k=1;k<=rows.length;k++){const j=(i+k)%rows.length; if(rows[j].label===''){i=j;return;}}
}
document.addEventListener('keydown',e=>{
  if(e.key==='1') setLabel('1'); else if(e.key==='0') setLabel('0');
  else if(e.key==='Backspace'){e.preventDefault(); setLabel('');}
  else if(e.key==='ArrowRight'){i=Math.min(i+1,rows.length-1); show();}
  else if(e.key==='ArrowLeft'){i=Math.max(i-1,0); show();}
  else if(e.key==='n'){nextUnlabeled(); show();}
});
fetch('/api/state').then(r=>r.json()).then(s=>{
  rows=s.rows; c=s.counts; i=Math.max(0,rows.findIndex(r=>r.label==='')); show();
});
</script>"""


def make_handler(df: pd.DataFrame, sheet: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: str, ctype: str = "application/json") -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE, "text/html")
            elif self.path == "/api/state":
                rows = df[SHOWN].to_dict(orient="records")
                self._send(200, json.dumps({"rows": rows, "counts": counts(df)}))
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/label":
                return self._send(404, "not found", "text/plain")
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                set_label(df, str(body["row_id"]), str(body["label"]))
                save(df, sheet)
            except (ValueError, KeyError) as e:
                return self._send(400, str(e), "text/plain")
            self._send(200, json.dumps(counts(df)))

        def log_message(self, format, *args):
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet", nargs="?", default=str(ROOT / "data" / "to_label.csv"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    sheet = Path(args.sheet)
    df = load(sheet)
    c = counts(df)
    print(f"{sheet}: {c['labeled']}/{c['total']} labeled, {c['wrong']} wrong")
    print(f"open http://127.0.0.1:{args.port}  (Ctrl+C to stop; every label is saved at once)")
    HTTPServer(("127.0.0.1", args.port), make_handler(df, sheet)).serve_forever()


if __name__ == "__main__":
    main()
