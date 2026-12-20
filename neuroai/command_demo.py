"""Local virtual-object playground; public demo uses explicitly synthetic events."""
import argparse
import json
from pathlib import Path


def synthetic():
    # Hand-authored, fake outputs, solely to exercise the interface and controls.
    events=[]
    pattern=[0,0,1,1,0,2,2,0,3,3,0,4,4,0,0,1,1,0,2,2]
    for n,c in enumerate(pattern):
        p=[.06]*5;p[c]=.76
        command=c if c and n and pattern[n-1]==c else 0
        events.append({"t":(n+3)*.5,"scores":p,"command":command,"valid":True})
    return {"kind":"synthetic demonstration — NOT measured EEG","step_s":.5,"events":events}


def render(data,path):
    payload=json.dumps(data,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    template=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeuroAI / Command Playground</title><style>
:root{color-scheme:dark;--bg:#101820;--panel:#192631;--line:#344651;--ink:#e4eef4;--sub:#a0b4c2;--cyan:#60d6d0;--gold:#f5c17f}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}main{max-width:1150px;margin:auto;padding:32px 20px}header{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;margin:0 0 24px}h1{font-size:28px;line-height:1.2;margin:0}h2{font-size:17px;margin:0 0 16px}p{color:var(--sub);margin:8px 0}.layout{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(250px,1fr);gap:16px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:18px;min-width:0}.field{position:relative;aspect-ratio:9/6;background-color:#111d26;background-image:linear-gradient(#263946 1px,transparent 1px),linear-gradient(90deg,#263946 1px,transparent 1px);background-size:11.111% 16.666%;border:1px solid var(--line);border-radius:5px;overflow:hidden}.object{position:absolute;width:7%;aspect-ratio:1;background:var(--cyan);border:2px solid #9bf5f0;border-radius:50%;transform:translate(-50%,-50%);transition:top .2s,left .2s;box-shadow:0 0 15px #60d6d050}.target{position:absolute;left:50%;top:8.333%;width:8.5%;aspect-ratio:1;border:2px dashed var(--gold);border-radius:50%;transform:translate(-50%,-50%);opacity:.8}.buttonrow{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:16px}button,select{font:inherit;cursor:pointer;color:var(--ink);background:#243947;border:1px solid var(--line);border-radius:5px;padding:9px 13px}button:hover{border-color:var(--cyan)}button.primary{background:var(--cyan);color:#10212a;font-weight:bold}.stop{color:#ffc4a2;border-color:#a87765}.score{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums;margin-top:12px}.track{height:9px;background:#101820;border-radius:5px;overflow:hidden}.fill{height:100%;background:var(--cyan);width:0%}.readout{font-size:24px;font-weight:650;margin:6px 0}.muted{color:var(--sub)}.status{border:1px solid var(--line);padding:7px 12px;border-radius:6px;white-space:nowrap;color:var(--cyan)}.footer{font-size:13px;color:var(--sub);margin-top:22px}.log{height:96px;overflow:auto;background:#111d26;border-radius:5px;padding:8px;font:13px/1.6 monospace}.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:13px;color:var(--sub);margin:12px 0}input[type=range]{width:100%;accent-color:var(--cyan)}@media(max-width:690px){.layout{grid-template-columns:1fr}header{flex-direction:column}.status{white-space:normal}}
</style></head><body><main><header><div><h1>NeuroAI / Command Playground</h1><p id="source"></p></div><div id="status" class="status">Paused</div></header>
<div class="layout"><section class="panel"><h2>Virtual control area</h2><div class="field" aria-label="Virtual object grid"><div class="target"></div><div class="object" id="object"></div></div><div class="legend"><span>Left hand: ←</span><span>Right hand: →</span><span>Feet: ↑</span><span>Tongue: select</span><span>Idle: hold</span></div><div class="buttonrow"><button class="primary" id="play">Play</button><button id="step">Step</button><button id="reset">Reset</button><button class="stop" id="stop">Stop</button><label>Speed <select id="speed"><option value="1">1×</option><option value="4">4×</option><option value="10">10×</option></select></label></div><input id="seek" aria-label="Replay progress" type="range" min="0" value="0" step="1"><div class="score"><span id="time">0.0 s</span><span id="count">0 / 0</span></div></section>
<section class="panel"><h2>Decoder output</h2><div class="readout" id="output">Hold</div><p id="detail">No accepted command.</p><div id="scores"></div><h2 style="margin-top:22px">Accepted command log</h2><div class="log" aria-live="polite" id="log">No commands.</div><p>Only accepted commands move the virtual object. Stop immediately halts playback; reset clears virtual state. Output scores are not calibrated probabilities.</p></section></div><div class="footer">Offline simulation only. No live device connected. No physical actuator or external service.</div></main>
<script type="application/json" id="record">__PAYLOAD__</script><script>
const d=JSON.parse(document.getElementById('record').textContent),$=id=>document.getElementById(id),labels=['Idle','Left hand','Right hand','Feet','Tongue'];
$('source').textContent=d.kind;$('seek').max=d.events.length;$('scores').innerHTML=labels.map((s,i)=>'<div class="score"><span>'+s+'</span><span id="p'+i+'">—</span></div><div class="track"><div class="fill" id="b'+i+'"></div></div>').join('');
let pos=0,playing=false,stopped=false,x=4,y=5,selected=false,log=[],timer=null;
function apply(e){if(e.command===1)x=Math.max(0,x-1);if(e.command===2)x=Math.min(8,x+1);if(e.command===3)y=Math.max(0,y-1);if(e.command===4)selected=!selected;if(e.command)log.push(e.t.toFixed(1)+' s · '+labels[e.command])}
function draw(){const e=pos?d.events[pos-1]:null;$('object').style.left=((x+.5)/9*100)+'%';$('object').style.top=((y+.5)/6*100)+'%';$('object').style.background=selected?'#f5c17f':'#60d6d0';$('output').textContent=e&&e.command?labels[e.command]:'Hold';$('detail').textContent=!e?'Waiting for window':!e.valid?'Signal quality rejected':e.command?'Accepted by command gate':'No accepted command';for(let i=0;i<5;i++){const p=e&&e.scores?e.scores[i]:null;$('p'+i).textContent=p===null?'—':(100*p).toFixed(1)+'%';$('b'+i).style.width=(p===null?0:100*p)+'%'}$('log').textContent=log.slice(-7).join('\n')||'No commands.';$('log').style.whiteSpace='pre-line';$('time').textContent=(e?e.t:0).toFixed(1)+' s';$('count').textContent=pos+' / '+d.events.length;$('seek').value=pos;$('status').textContent=stopped?'Stopped':playing?'Playing':'Paused';$('play').textContent=playing?'Pause':'Play'}
function resetState(){pos=0;x=4;y=5;selected=false;log=[]}
function advance(){if(stopped||pos>=d.events.length){playing=false;draw();return}apply(d.events[pos++]);draw();if(playing)timer=setTimeout(advance,d.step_s*1000/Number($('speed').value))}
function halt(){playing=false;clearTimeout(timer);timer=null}
$('play').onclick=()=>{if(stopped)return;if(playing){halt();draw()}else{if(pos>=d.events.length)resetState();playing=true;draw();advance()}};
$('step').onclick=()=>{halt();advance()};$('reset').onclick=()=>{halt();stopped=false;resetState();draw()};$('stop').onclick=()=>{halt();stopped=true;draw()};$('seek').oninput=()=>{if(stopped){draw();return}halt();const n=Number($('seek').value);resetState();while(pos<n)apply(d.events[pos++]);draw()};draw();
</script></body></html>'''
    Path(path).write_text(template.replace("__PAYLOAD__",payload),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",default="reports/v0.6.0/synthetic_demo.html")
    a=p.parse_args();path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);render(synthetic(),path)
