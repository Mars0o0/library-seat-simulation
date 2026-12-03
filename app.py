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
        for _ in range(rng.poisson(lam / 60 * step)):
            s = Student(len(students), t, rng.triangular(*dur), rng.uniform(0, max_patience))
            students.append(s)
            lib.queue.append(s)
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
        slots = [None] * seats
        for s in lib.occupied:
            slots[seat_of[s.id]] = max(0.0, (s.leave_at - t) / s.duration)   # fraction of study time left
        frames.append({
            "t": t, "seats": slots,
            "queue": [min(1.0, (t - s.arrival) / s.patience) if s.patience > 0 else 1.0 for s in lib.queue],
            "arrivals": len(students), "served": served, "lost": lost, "occupied": len(lib.occupied),
        })
    return frames


def plot_band(ax, curves, label, step=TIME_STEP):
    """Mean occupancy with 5th-95th percentile band."""
    x = np.arange(curves.shape[1]) * step / 60
    ax.plot(x, curves.mean(axis=0), label=label)
    ax.fill_between(x, np.percentile(curves, 5, axis=0), np.percentile(curves, 95, axis=0), alpha=0.2)


# ================= STREAMLIT UI =================
import time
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


def render_frame(frames, k, seats, cols=10):
    """One frame of the live view as HTML: seat grid, waiting line, counters, occupancy sparkline."""
    f = frames[k]
    hh, mm = divmod(int(f["t"]), 60)
    box = "width:44px;height:44px;border-radius:8px;"
    cells = []
    for r in f["seats"]:
        if r is None:
            cells.append(f'<div style="{box}background:rgba(128,128,128,0.25)"></div>')
        else:
            col = "#2ecc71" if r > 0.5 else "#f39c12" if r > 0.2 else "#e74c3c"
            cells.append(f'<div style="{box}background:{col};display:flex;align-items:center;justify-content:center;font-size:22px">🧑‍🎓</div>')
    grid = f'<div style="display:grid;grid-template-columns:repeat({cols},44px);gap:6px">{"".join(cells)}</div>'
    q = f["queue"]
    people = "".join(f'<span style="font-size:22px;opacity:{1 - 0.6 * w:.2f}">🚶</span>' for w in q[:20])
    more = f' <b>+{len(q) - 20}</b>' if len(q) > 20 else ""
    queue = f'<div style="min-height:34px;margin-top:10px">{people}{more}</div>'
    stat = lambda label, val: (f'<div style="flex:1;padding:8px 12px;border-radius:8px;background:rgba(128,128,128,0.15)">'
                               f'<div style="font-size:12px;opacity:0.7">{label}</div><div style="font-size:22px;font-weight:600">{val}</div></div>')
    stats = ('<div style="display:flex;gap:8px;margin:12px 0">'
             + stat("Time", f"{hh}:{mm:02d}") + stat("Seated", f'{f["occupied"]}/{seats}')
             + stat("Waiting", len(q)) + stat("Arrived", f["arrivals"]) + stat("Left w/o seat", f["lost"]) + "</div>")
    n = len(frames)
    stride = max(1, n // 200)
    pts = " ".join(f'{i * 440 / (n - 1):.1f},{58 - frames[i]["occupied"] / seats * 54:.1f}' for i in range(0, k + 1, stride))
    spark = (f'<svg width="440" height="60" style="margin-top:6px"><line x1="0" y1="4" x2="440" y2="4" stroke="#e74c3c" stroke-dasharray="4"/>'
             f'<polyline points="{pts}" fill="none" stroke="#3498db" stroke-width="2"/></svg>'
             f'<div style="font-size:12px;opacity:0.7">Occupancy so far (red line = capacity)</div>')
    legend = '<div style="font-size:12px;opacity:0.7;margin-bottom:8px">🟩 just sat down &nbsp; 🟧 halfway &nbsp; 🟥 leaving soon &nbsp; ⬜ empty &nbsp; 🚶 waiting (fades as patience runs out)</div>'
    return legend + grid + queue + stats + spark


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
    c1, c2 = st.columns(2)
    per_frame = c1.select_slider("Simulated minutes per frame", [1, 2, 5, 10], value=5)
    delay = c2.slider("Delay per frame (sec)", 0.0, 0.5, 0.05, 0.01)
    play = st.button("▶ Play live simulation", type="primary")
    view = st.empty()
    if play:
        for k in range(0, len(frames), per_frame):
            view.markdown(render_frame(frames, k, seats), unsafe_allow_html=True)
            time.sleep(delay)
        view.markdown(render_frame(frames, len(frames) - 1, seats), unsafe_allow_html=True)
    else:
        k = st.slider("Jump to minute", 0, len(frames) - 1, 0)
        view.markdown(render_frame(frames, k, seats), unsafe_allow_html=True)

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
