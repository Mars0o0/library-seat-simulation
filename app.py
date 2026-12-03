#Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#Simulation Parameters
SEATS = 30
SIMULATION_HOURS = 6
TIME_STEP = 1          # minutes per step


#Exam-season scenarios: arrivals per hour (lam) and study duration in minutes (min, most likely, max)
SCENARIOS = {
    "Moderate": {"lam": 12, "dur": (30, 60, 100)},
    "High":     {"lam": 18, "dur": (40, 75, 120)},
    "Peak":     {"lam": 24, "dur": (50, 90, 150)},
}
SEED = 42
N_RUNS = 1000


def summarize(arrivals, served, occupancy, seats):
    """Common metrics used by both models."""
    return {
        "arrivals": arrivals,
        "served": served,
        "unserved": arrivals - served,
        "rejection_rate": (arrivals - served) / arrivals if arrivals else 0.0,
        "avg_occupancy": occupancy.mean(),
        "peak_occupancy": occupancy.max(),
        "utilization": occupancy.mean() / seats * 100,
        "pct_time_full": (occupancy >= seats).mean() * 100,
    }


def simulate_once(lam, dur, seats=SEATS, hours=SIMULATION_HOURS, step=TIME_STEP, rng=None):
    """One Monte Carlo run: Poisson arrivals, triangular study times, students turned away if full."""
    rng = rng if rng is not None else np.random.default_rng()
    n_steps = int(hours * 60 / step)
    lam_step = lam / 60 * step            # expected arrivals per step
    leave_times = []                      # when each seated student leaves
    occupancy = np.zeros(n_steps, dtype=int)
    arrivals = served = 0

    for i in range(n_steps):
        t = i * step
        leave_times = [x for x in leave_times if x > t]      # free seats
        for _ in range(rng.poisson(lam_step)):               # new arrivals
            arrivals += 1
            if len(leave_times) < seats:
                leave_times.append(t + rng.triangular(*dur))
                served += 1
        occupancy[i] = len(leave_times)

    return summarize(arrivals, served, occupancy, seats), occupancy


def run_many(model, lam, dur, n_runs=N_RUNS, seed=SEED, **kw):
    """Repeat any model n_runs times. Returns (metrics DataFrame, occupancy matrix [runs x steps])."""
    rng = np.random.default_rng(seed)
    rows, curves = [], []
    for _ in range(n_runs):
        m, occ = model(lam, dur, rng=rng, **kw)
        rows.append(m)
        curves.append(occ)
    return pd.DataFrame(rows), np.array(curves)


class Student:
    """Agent: one student with their own arrival time, study duration and patience."""
    def __init__(self, sid, arrival, duration, patience):
        self.id = sid
        self.arrival = arrival
        self.duration = duration
        self.patience = patience      # max minutes willing to wait for a seat
        self.state = "waiting"        # waiting -> seated -> done | abandoned
        self.seated_at = None
        self.leave_at = None


class Library:
    """Environment: seats, seated students and a FIFO waiting queue."""
    def __init__(self, seats):
        self.seats = seats
        self.occupied = []
        self.queue = []

    def free_seats(self):
        return self.seats - len(self.occupied)

    def release_finished(self, t):
        for s in self.occupied:
            if s.leave_at <= t:
                s.state = "done"
        self.occupied = [s for s in self.occupied if s.leave_at > t]

    def seat_students(self, t):
        while self.queue and self.free_seats() > 0:
            s = self.queue.pop(0)
            s.state, s.seated_at, s.leave_at = "seated", t, t + s.duration
            self.occupied.append(s)

    def drop_impatient(self, t):
        keep = []
        for s in self.queue:
            if t - s.arrival >= s.patience:
                s.state = "abandoned"
            else:
                keep.append(s)
        self.queue = keep


def run_abm(lam, dur, seats=SEATS, hours=SIMULATION_HOURS, step=TIME_STEP,
            max_patience=15, rng=None):
    """One ABM run. Rules each step: (1) finished students leave, (2) new students arrive and queue,
    (3) waiting students take free seats FIFO, (4) students who waited past their patience leave."""
    rng = rng if rng is not None else np.random.default_rng()
    lib = Library(seats)
    students = []
    n_steps = int(hours * 60 / step)
    occupancy = np.zeros(n_steps, dtype=int)
    queue_len = np.zeros(n_steps, dtype=int)

    for i in range(n_steps):
        t = i * step
        lib.release_finished(t)
        for _ in range(rng.poisson(lam / 60 * step)):
            s = Student(len(students), t, rng.triangular(*dur), rng.uniform(0, max_patience))
            students.append(s)
            lib.queue.append(s)
        lib.seat_students(t)
        lib.drop_impatient(t)
        occupancy[i] = len(lib.occupied)
        queue_len[i] = len(lib.queue)

    served = [s for s in students if s.seated_at is not None]
    m = summarize(len(students), len(served), occupancy, seats)
    m["abandoned"] = sum(s.state == "abandoned" for s in students)
    m["avg_wait_min"] = np.mean([s.seated_at - s.arrival for s in served]) if served else 0.0
    m["avg_queue"] = queue_len.mean()
    return m, occupancy


def run_abm_frames(lam, dur, seats=SEATS, hours=SIMULATION_HOURS, step=TIME_STEP,
                   max_patience=15, seed=SEED):
    """Run the ABM once and record every time step (who sits where, who waits) so it can be replayed."""
    rng = np.random.default_rng(seed)
    lib = Library(seats)
    students, seat_of, free = [], {}, list(range(seats))
    served = lost = 0
    frames = []
    for i in range(int(hours * 60 / step)):
        t = i * step
        lib.release_finished(t)
        active = {s.id for s in lib.occupied}
        for sid in [k for k in seat_of if k not in active]:
            free.append(seat_of.pop(sid))                     # seat becomes free
        new = []
        for _ in range(rng.poisson(lam / 60 * step)):
            s = Student(len(students), t, rng.triangular(*dur), rng.uniform(0, max_patience))
            students.append(s)
            lib.queue.append(s)
            new.append(s)
        q_before = len(lib.queue)
        lib.seat_students(t)
        served += q_before - len(lib.queue)
        free.sort()
        for s in lib.occupied:
            if s.id not in seat_of:
                seat_of[s.id] = free.pop(0)                   # student picks lowest free seat
        q_before = len(lib.queue)
        lib.drop_impatient(t)
        lost += q_before - len(lib.queue)
        rejected = sum(1 for s in new if s.state == "abandoned")   # arrived and left immediately
        slots = [None] * seats
        for s in lib.occupied:
            slots[seat_of[s.id]] = max(0.0, (s.leave_at - t) / s.duration)   # fraction of study time left
        frames.append({
            "t": t, "seats": slots,
            "queue": [min(1.0, (t - s.arrival) / s.patience) if s.patience > 0 else 1.0 for s in lib.queue],
            "arrivals": len(students), "served": served, "lost": lost, "occupied": len(lib.occupied),
            # compact per-student data for the animated view: [id, seat, time left] / [id, patience used]
            "s": [[s.id, seat_of[s.id], round(max(0.0, (s.leave_at - t) / s.duration), 3)] for s in lib.occupied],
            "q": [[s.id, round(min(1.0, (t - s.arrival) / s.patience) if s.patience > 0 else 1.0, 3)] for s in lib.queue],
            "rej": rejected,
        })
    return frames


import json
import math

SCENE_HTML = r"""<div class="libsim">
<style>
.libsim{font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:linear-gradient(180deg,#0f172a,#111827);color:#e2e8f0;border-radius:16px;padding:16px 18px;border:1px solid rgba(255,255,255,.08);box-sizing:border-box;max-width:980px}
.libsim *{box-sizing:border-box}
.libsim .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.libsim .title{font-weight:700;font-size:16px}
.libsim .clock{font-variant-numeric:tabular-nums;font-weight:700;font-size:20px;background:rgba(255,255,255,.08);padding:4px 14px;border-radius:999px}
.libsim .legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:#94a3b8;margin-bottom:12px}
.libsim .legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.libsim .viewport{width:100%;overflow:hidden;position:relative}
.libsim .scene{position:relative;transform-origin:0 0;--dur:500ms}
.libsim .band{position:absolute;border-radius:14px;background:rgba(255,255,255,.035)}
.libsim .tile{position:absolute;width:58px;height:58px;border-radius:12px;background:rgba(255,255,255,.05);border:1.5px solid rgba(255,255,255,.12);transition:border-color .4s,box-shadow .4s,background .4s}
.libsim .tile .bar{position:absolute;left:0;right:0;bottom:-9px;height:4px;border-radius:2px;background:rgba(255,255,255,.08);overflow:hidden}
.libsim .tile .bar i{display:block;height:100%;width:0;transition:width .4s linear}
.libsim .tile.pop{animation:pop .45s ease-out}
@keyframes pop{0%{transform:scale(.88)}60%{transform:scale(1.06)}100%{transform:scale(1)}}
.libsim .door{position:absolute;display:flex;align-items:center;justify-content:center;font-size:10px;letter-spacing:1.5px;color:#94a3b8;border:1.5px dashed rgba(255,255,255,.22);border-radius:10px}
.libsim .door.v{writing-mode:vertical-rl;letter-spacing:3px}
.libsim .lane{position:absolute;height:44px;border-radius:22px;border:1.5px dashed rgba(255,255,255,.14);background:rgba(255,255,255,.02)}
.libsim .lane-label{position:absolute;font-size:10px;letter-spacing:2px;color:#64748b}
.libsim .more{position:absolute;font-weight:700;font-size:13px;color:#fbbf24}
.libsim .stu{position:absolute;left:0;top:0;width:30px;height:40px;z-index:5;opacity:0;transition:transform var(--dur) cubic-bezier(.4,0,.2,1),opacity var(--dur) ease}
.libsim .stu .body{position:relative;width:30px;height:40px}
.libsim .stu .head{position:absolute;top:0;left:8px;width:14px;height:14px;border-radius:50%;background:#fde0c2;display:block}
.libsim .stu .torso{position:absolute;bottom:0;left:2px;width:26px;height:24px;border-radius:13px 13px 5px 5px;background:var(--c);display:block}
.libsim .stu.mad .torso{background:#f87171}
.libsim .stu.walk .body{animation:bob .32s infinite ease-in-out}
@keyframes bob{50%{transform:translateY(-3px)}}
.libsim .stu .pbar{position:absolute;top:-8px;left:3px;width:24px;height:4px;border-radius:2px;background:rgba(255,255,255,.15);opacity:0;overflow:hidden}
.libsim .stu.wait .pbar{opacity:1}
.libsim .stu .pbar i{display:block;height:100%;width:100%}
.libsim .badge{position:absolute;top:-22px;left:-6px;background:#f87171;color:#fff;font-size:10px;font-weight:700;padding:2px 6px;border-radius:8px;white-space:nowrap}
.libsim .stats{display:flex;gap:8px;margin:14px 0 8px;flex-wrap:wrap}
.libsim .stat{flex:1;min-width:110px;padding:8px 12px;border-radius:10px;background:rgba(255,255,255,.06)}
.libsim .stat small{display:block;font-size:11px;color:#94a3b8}
.libsim .stat b{font-size:20px;font-variant-numeric:tabular-nums}
.libsim svg.spark{width:100%;height:64px;display:block;background:rgba(255,255,255,.03);border-radius:10px}
.libsim .note{font-size:11px;color:#64748b;margin:4px 0 10px}
.libsim .controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-size:12px;color:#94a3b8}
.libsim .btn{background:#3b82f6;color:#fff;border:0;border-radius:8px;padding:7px 14px;font-weight:600;cursor:pointer;font-size:13px}
.libsim .btn.alt{background:rgba(255,255,255,.1)}
.libsim .scrub{flex:1;min-width:140px}
.libsim select{background:#1e293b;color:#e2e8f0;border:1px solid rgba(255,255,255,.15);border-radius:6px;padding:3px 6px}
</style>
<div class="top"><div class="title">📚 Library live view</div><div class="clock v-time">0:00</div></div>
<div class="legend">
<span><i style="background:#34d399"></i>just sat down</span><span><i style="background:#fbbf24"></i>halfway through</span>
<span><i style="background:#f87171"></i>leaving soon</span><span><i style="background:#60a5fa;border-radius:50%"></i>waiting (bar = patience left)</span>
</div>
<div class="viewport"><div class="scene"></div></div>
<div class="stats">
<div class="stat"><small>Seated</small><b class="v-seat">0</b></div>
<div class="stat"><small>Waiting</small><b class="v-wait">0</b></div>
<div class="stat"><small>Arrived</small><b class="v-arr">0</b></div>
<div class="stat"><small>Served</small><b class="v-srv">0</b></div>
<div class="stat"><small>Left without a seat</small><b class="v-lost">0</b></div>
</div>
<svg class="spark" viewBox="0 0 880 64" preserveAspectRatio="none">
<line class="cap" x1="0" x2="880" stroke="#f87171" stroke-dasharray="5 4" stroke-width="1" vector-effect="non-scaling-stroke"/>
<polyline class="p-q" fill="none" stroke="#fbbf24" stroke-width="2" vector-effect="non-scaling-stroke"/>
<polyline class="p-occ" fill="none" stroke="#60a5fa" stroke-width="2" vector-effect="non-scaling-stroke"/>
</svg>
<div class="note">Seats occupied (blue), waiting line (amber), capacity (red dashed)</div>
<div class="controls">
<button class="btn play">⏸ Pause</button><button class="btn alt restart">⟲ Restart</button>
<input type="range" class="scrub" min="0" max="0" value="0">
<label>Speed <input type="range" class="fps" min="1" max="20" value="8" style="width:90px"></label>
<label>Min per frame <select class="per"><option>1</option><option selected>2</option><option>5</option><option>10</option></select></label>
</div>
<script>
(function(){
const root=document.currentScript.parentElement;
const $=function(s){return root.querySelector(s);};
const F=__DATA__, SEATS=__SEATS__, n=F.length;
const COLS=10,TW=58,PX=72,PY=82,X0=140,Y0=26,MAXQ=22;
const rows=Math.ceil(SEATS/COLS), QY=Y0+rows*PY+16, W=930, H=QY+70;
const ENT=[14,QY+2], EXITX=884;
const step=n>1?(F[1].t-F[0].t):1;
const scene=$('.scene'), viewport=$('.viewport');
scene.style.width=W+'px'; scene.style.height=H+'px';
let durMs=500, k=0, playing=false, timer=null;

function add(cls,css,html){const d=document.createElement('div');d.className=cls;Object.assign(d.style,css);if(html)d.innerHTML=html;scene.appendChild(d);return d;}
function seatXY(i){return [X0+(i%COLS)*PX, Y0+Math.floor(i/COLS)*PY];}

for(let r=0;r<rows;r++) add('band',{left:(X0-12)+'px',top:(Y0+r*PY-9)+'px',width:((COLS-1)*PX+TW+24)+'px',height:(TW+28)+'px'});
const tiles=[];
for(let i=0;i<SEATS;i++){const p=seatXY(i);const t=add('tile',{left:p[0]+'px',top:p[1]+'px'},'<div class="bar"><i></i></div>');tiles.push({t:t,bar:t.querySelector('i'),occ:false});}
add('door',{left:'6px',top:(QY-8)+'px',width:'44px',height:'62px'},'ENTER');
add('door v',{left:'874px',top:(Y0-6)+'px',width:'44px',height:(rows*PY-6)+'px'},'EXIT');
add('lane',{left:'64px',top:QY+'px',width:'772px'});
add('lane-label',{left:'74px',top:(QY+50)+'px'},'WAITING LINE');
const more=add('more',{left:'806px',top:(QY+12)+'px'});

const students=new Map();
function makeStudent(id){
  const e=document.createElement('div');e.className='stu';
  e.style.setProperty('--c','hsl('+((((id*47+20)%360)+360)%360)+' 65% 60%)');
  e.innerHTML='<div class="pbar"><i></i></div><div class="body"><b class="head"></b><b class="torso"></b></div>';
  scene.appendChild(e);return e;
}
function setPos(e,x,y){e.style.transform='translate('+x+'px,'+y+'px)';}

function place(id,x,y,state,val,animate,hidden){
  let st=students.get(id);
  if(!st){
    const e=makeStudent(id);st={e:e,state:null,x:null,y:null,wt:null};students.set(id,st);
    if(animate){e.style.transition='none';setPos(e,ENT[0],ENT[1]);e.style.opacity=0;void e.offsetWidth;e.style.transition='';}
  }
  const e=st.e, moved=(st.x!==x||st.y!==y);
  e.style.transitionDelay=(animate&&st.state==='q'&&state==='s')?'180ms':'0ms';
  if(animate&&moved){e.classList.add('walk');clearTimeout(st.wt);st.wt=setTimeout(function(){e.classList.remove('walk');},durMs+300);}
  setPos(e,x,y);e.style.opacity=hidden?0:1;
  if(state==='q'){
    e.classList.add('wait');
    const bar=e.querySelector('.pbar i');bar.style.width=((1-val)*100)+'%';bar.style.background='hsl('+Math.round((1-val)*120)+' 75% 55%)';
  } else {e.classList.remove('wait');}
  st.state=state;st.x=x;st.y=y;
}
function leave(id,st,animate){
  students.delete(id);
  const e=st.e;
  if(!animate){e.remove();return;}
  e.style.transition='transform '+durMs+'ms cubic-bezier(.4,0,.2,1),opacity '+(durMs*0.5)+'ms ease '+(durMs*0.5)+'ms';
  e.style.transitionDelay='0ms';
  e.classList.add('walk');e.classList.remove('wait');
  if(st.state==='s'){setPos(e,EXITX,st.y);}
  else{e.classList.add('mad');setPos(e,ENT[0],ENT[1]);}
  e.style.opacity=0;
  setTimeout(function(){e.remove();},durMs+700);
}
function ghost(cnt){
  for(let i=0;i<Math.min(cnt,3);i++){
    const e=makeStudent(Math.floor(Math.random()*1e5));e.classList.add('mad');
    e.insertAdjacentHTML('beforeend','<span class="badge">Full!</span>');
    e.style.transition='none';setPos(e,ENT[0],ENT[1]);e.style.opacity=0;void e.offsetWidth;e.style.transition='';
    setTimeout(function(){e.classList.add('walk');e.style.opacity=1;setPos(e,ENT[0]+46,ENT[1]);},i*160+20);
    setTimeout(function(){e.style.opacity=0;setPos(e,ENT[0],ENT[1]);},i*160+durMs+350);
    setTimeout(function(){e.remove();},i*160+2*durMs+1000);
  }
}
function setTile(i,frac){
  const T=tiles[i];
  if(frac===null){if(T.occ){T.occ=false;T.t.style.borderColor='';T.t.style.boxShadow='';T.t.style.background='';T.bar.style.width='0';}return;}
  const h=Math.round(frac*125);
  if(!T.occ){T.occ=true;T.t.classList.remove('pop');void T.t.offsetWidth;T.t.classList.add('pop');}
  const c='hsl('+h+' 75% 55%)';
  T.t.style.borderColor=c;T.t.style.boxShadow='0 0 16px hsla('+h+',75%,55%,.35)';T.t.style.background='hsla('+h+',75%,55%,.10)';
  T.bar.style.width=(frac*100)+'%';T.bar.style.background=c;
}
let maxQ=1;for(let i=0;i<n;i++)maxQ=Math.max(maxQ,F[i].q.length);
const top=Math.max(SEATS,maxQ);
$('.cap').setAttribute('y1',(60-(SEATS/top)*56).toFixed(1));$('.cap').setAttribute('y2',(60-(SEATS/top)*56).toFixed(1));
function spark(kk){
  const stride=Math.max(1,Math.floor(n/300));let po=[],pq=[];
  function pt(i){const x=(i/Math.max(1,n-1))*880;po.push(x.toFixed(1)+','+(60-(F[i].o/top)*56).toFixed(1));pq.push(x.toFixed(1)+','+(60-(F[i].q.length/top)*56).toFixed(1));}
  for(let i=0;i<=kk;i+=stride)pt(i);
  if(kk%stride!==0)pt(kk);
  $('.p-occ').setAttribute('points',po.join(' '));$('.p-q').setAttribute('points',pq.join(' '));
}
function render(kk,animate,prev){
  const f=F[kk];
  scene.style.setProperty('--dur',(animate?durMs:0)+'ms');
  const live=new Set(), occ=new Array(SEATS).fill(null);
  f.s.forEach(function(a){live.add(a[0]);occ[a[1]]=a[2];const p=seatXY(a[1]);place(a[0],p[0]+14,p[1]+9,'s',a[2],animate,false);});
  f.q.forEach(function(a,i){live.add(a[0]);const j=Math.min(i,MAXQ-1);place(a[0],76+j*33,QY+2,'q',a[1],animate,i>=MAXQ);});
  Array.from(students.entries()).forEach(function(en){if(!live.has(en[0]))leave(en[0],en[1],animate);});
  for(let i=0;i<SEATS;i++)setTile(i,occ[i]);
  more.textContent=f.q.length>MAXQ?('+'+(f.q.length-MAXQ)):'';
  if(animate&&prev>=0){let r=0;for(let j=prev+1;j<=kk;j++)r+=F[j].rej;if(r>0)ghost(r);}
  const hh=Math.floor(f.t/60),mm=Math.round(f.t%60);
  $('.v-time').textContent=hh+':'+(mm<10?'0':'')+mm;
  $('.v-seat').textContent=f.o+' / '+SEATS;$('.v-wait').textContent=f.q.length;
  $('.v-arr').textContent=f.a;$('.v-srv').textContent=f.v;$('.v-lost').textContent=f.l;
  $('.scrub').value=kk;spark(kk);
}
function interval(){return 1000/parseFloat($('.fps').value);}
function delta(){return Math.max(1,Math.round(parseInt($('.per').value)/step));}
function clearAll(){students.forEach(function(s){s.e.remove();});students.clear();}
function stop(){playing=false;clearInterval(timer);$('.play').textContent=(k>=n-1)?'↻ Replay':'▶ Play';}
function tick(){
  if(k>=n-1){stop();return;}
  const prev=k;k=Math.min(n-1,k+delta());
  durMs=Math.max(150,Math.min(650,interval()*1.15));
  render(k,true,prev);
  if(k>=n-1)stop();
}
function start(){
  if(k>=n-1){k=0;clearAll();render(0,false,-1);}
  playing=true;$('.play').textContent='⏸ Pause';clearInterval(timer);timer=setInterval(tick,interval());
}
$('.play').onclick=function(){playing?stop():start();};
$('.restart').onclick=function(){k=0;clearAll();render(0,false,-1);start();};
$('.scrub').max=n-1;
$('.scrub').oninput=function(){k=parseInt(this.value);render(k,false,-1);if(playing&&k>=n-1)stop();};
$('.fps').oninput=function(){if(playing){clearInterval(timer);timer=setInterval(tick,interval());}};
function fit(){const w=viewport.clientWidth;const s=w>50?Math.min(1,w/W):1;scene.style.transform='scale('+s+')';viewport.style.height=(H*s)+'px';}
if(window.ResizeObserver)new ResizeObserver(fit).observe(viewport);
window.addEventListener('resize',fit);fit();
durMs=Math.max(150,Math.min(650,interval()*1.15));
render(0,true,-1);start();
})();
</script>
</div>"""


def build_scene_html(frames, seats):
    """Self-contained animated HTML view (students walk in, queue, take seats, leave)."""
    slim = [{"t": f["t"], "s": f["s"], "q": f["q"], "rej": f["rej"], "a": f["arrivals"],
             "v": f["served"], "l": f["lost"], "o": f["occupied"]} for f in frames]
    return (SCENE_HTML.replace("__DATA__", json.dumps(slim, separators=(",", ":")))
                      .replace("__SEATS__", str(int(seats))))


def scene_height(seats, cols=10):
    return 26 + math.ceil(seats / cols) * 82 + 16 + 70 + 330


def plot_band(ax, curves, label, step=TIME_STEP):
    """Mean occupancy with 5th-95th percentile band."""
    x = np.arange(curves.shape[1]) * step / 60
    ax.plot(x, curves.mean(axis=0), label=label)
    ax.fill_between(x, np.percentile(curves, 5, axis=0), np.percentile(curves, 95, axis=0), alpha=0.2)


# ================= STREAMLIT UI =================
import streamlit as st

st.set_page_config(page_title="Library Seat Simulation", page_icon="📚", layout="wide")
st.title("📚 Library Seat Simulation")
st.caption("Monte Carlo vs Agent-Based Model under exam-season demand")


@st.cache_data(show_spinner=False)
def cached_many(model_name, lam, dur, n_runs, seed, seats, hours, patience):
    if model_name == "Monte Carlo":
        return run_many(simulate_once, lam, dur, n_runs, seed, seats=seats, hours=hours)
    return run_many(run_abm, lam, dur, n_runs, seed, seats=seats, hours=hours, max_patience=patience)


@st.cache_data(show_spinner=False)
def cached_frames(lam, dur, seats, hours, patience, seed):
    return run_abm_frames(lam, dur, seats=seats, hours=hours, max_patience=patience, seed=seed)


with st.sidebar:
    st.header("Settings")
    scen = st.selectbox("Scenario", list(SCENARIOS) + ["Custom"])
    base = SCENARIOS.get(scen, SCENARIOS["Moderate"])
    lam = st.slider("Arrivals per hour (λ)", 1, 60, base["lam"], key=f"lam_{scen}")
    d_min = st.number_input("Study min (min)", 5, 300, base["dur"][0], key=f"dmin_{scen}")
    d_mode = st.number_input("Study most likely (min)", 5, 300, base["dur"][1], key=f"dmode_{scen}")
    d_max = st.number_input("Study max (min)", 5, 300, base["dur"][2], key=f"dmax_{scen}")
    seats = st.slider("Seats", 5, 100, SEATS)
    hours = st.slider("Simulation hours", 1, 12, SIMULATION_HOURS)
    n_runs = st.slider("Monte Carlo / ABM runs", 50, 1000, 300, step=50)
    patience = st.slider("ABM max patience (min)", 0, 60, 15)
    seed = st.number_input("Random seed", 0, 99999, SEED)
    run = st.button("Run simulation", type="primary", use_container_width=True)

if not (d_min <= d_mode <= d_max):
    st.error("Durations must satisfy min ≤ most likely ≤ max.")
    st.stop()
dur = (d_min, d_mode, d_max)

if run:
    with st.spinner("Simulating..."):
        st.session_state["res"] = {
            "mc": cached_many("Monte Carlo", lam, dur, n_runs, seed, seats, hours, patience),
            "abm": cached_many("ABM", lam, dur, n_runs, seed, seats, hours, patience),
            "seats": seats, "label": scen,
        }
        rows = []
        for name, sc_ in SCENARIOS.items():
            for model in ["Monte Carlo", "ABM"]:
                df, _ = cached_many(model, sc_["lam"], sc_["dur"], min(n_runs, 300), seed, seats, hours, patience)
                rows.append({"Scenario": name, "Model": model,
                             "Rejection %": df["rejection_rate"].mean() * 100,
                             "Utilization %": df["utilization"].mean(),
                             "Time full %": df["pct_time_full"].mean()})
        st.session_state["scenarios"] = pd.DataFrame(rows).round(2)

tab0, tab1, tab2, tab3, tab4 = st.tabs(["🎬 Live simulation", "Monte Carlo", "Agent-Based Model", "MC vs ABM", "Scenario analysis"])

with tab0:
    model = st.radio("Model", ["ABM (students queue, then give up)", "Monte Carlo (turned away if full)"], horizontal=True)
    pat = patience if model.startswith("ABM") else 0
    frames = cached_frames(lam, dur, seats, hours, pat, seed)
    page = "<meta charset='utf-8'><style>body{margin:0}</style>" + build_scene_html(frames, seats)
    if hasattr(st, "iframe"):                       # newer Streamlit
        st.iframe(page, height=scene_height(seats))
    else:                                           # older Streamlit
        import streamlit.components.v1 as components
        components.html(page, height=scene_height(seats), scrolling=False)
    st.caption("The animation restarts whenever you change a setting. Change the random seed for a different run.")

if "res" not in st.session_state:
    for t_ in (tab1, tab2, tab3, tab4):
        with t_:
            st.info("Click **Run simulation** in the sidebar to see the results.")
    st.stop()

res = st.session_state["res"]
mc_df, mc_cur = res["mc"]
abm_df, abm_cur = res["abm"]
cap = res["seats"]


with tab1:
    c = st.columns(4)
    c[0].metric("Avg arrivals", f"{mc_df['arrivals'].mean():.0f}")
    c[1].metric("Turned away", f"{mc_df['rejection_rate'].mean() * 100:.1f}%")
    c[2].metric("Utilization", f"{mc_df['utilization'].mean():.1f}%")
    c[3].metric("Time full", f"{mc_df['pct_time_full'].mean():.1f}%")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(mc_df["rejection_rate"] * 100, bins=30, edgecolor="black")
    ax[0].set_xlabel("Students turned away (%)"); ax[0].set_ylabel("Runs")
    plot_band(ax[1], mc_cur, "Monte Carlo"); ax[1].axhline(cap, color="red", ls="--")
    ax[1].set_xlabel("Hour"); ax[1].set_ylabel("Seats occupied")
    plt.tight_layout(); st.pyplot(fig)
    st.dataframe(mc_df.describe().round(2))

with tab2:
    c = st.columns(4)
    c[0].metric("Avg wait", f"{abm_df['avg_wait_min'].mean():.1f} min")
    c[1].metric("Gave up waiting", f"{abm_df['abandoned'].sum() / abm_df['arrivals'].sum() * 100:.1f}%")
    c[2].metric("Avg queue", f"{abm_df['avg_queue'].mean():.1f}")
    c[3].metric("Utilization", f"{abm_df['utilization'].mean():.1f}%")
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_band(ax, abm_cur, "ABM"); ax.axhline(cap, color="red", ls="--")
    ax.set_xlabel("Hour"); ax.set_ylabel("Seats occupied"); ax.legend()
    st.pyplot(fig)
    st.dataframe(abm_df.describe().round(2))

with tab3:
    cols = ["arrivals", "served", "rejection_rate", "utilization", "pct_time_full"]
    st.dataframe(pd.DataFrame({"Monte Carlo": mc_df[cols].mean(), "ABM": abm_df[cols].mean()}).round(3))
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_band(ax, mc_cur, "Monte Carlo"); plot_band(ax, abm_cur, "ABM")
    ax.axhline(cap, color="red", ls="--"); ax.set_xlabel("Hour"); ax.set_ylabel("Seats occupied"); ax.legend()
    st.pyplot(fig)

with tab4:
    summ = st.session_state["scenarios"]
    st.dataframe(summ, hide_index=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    summ.pivot(index="Scenario", columns="Model", values="Rejection %").loc[list(SCENARIOS)].plot.bar(ax=ax, rot=0)
    ax.set_ylabel("Students turned away (%)")
    st.pyplot(fig)
