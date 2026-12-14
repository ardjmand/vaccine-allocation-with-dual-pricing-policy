"""
Extra numbers on trust-gated guidance for the revision text.

    python -B -m revision1.trust_extra pool-time      # run from code/; seconds
    python -B -m revision1.trust_extra train-facts    # seconds
    python -B -m revision1.trust_extra split          # about a minute (reads the second test set)
    python -B -m revision1.trust_extra intervals      # about a minute (exact permutation test, bootstrap)

pool-time writes eval/summary/label_time.json: the compute time of the label pool (30,000 pool seeds;
    per seed one episode each of all-free and of the network heuristic with H = 10 and H = 30, plus the
    features at s_0) from the job records jobs/trust_pool_c*/state.json and log.txt and the part-file times,
    and the pool split (trusted seeds per teacher) from trust/pool/pool.csv.
train-facts writes eval/summary/trust_train_facts.json: per trust-gated run (TGI30_s1-10; TGI10x_s1-10,
    exploratory) from train/checkpoints/ppo_<run>/trust_log.csv, trust_config.json and the jsonl training
    log: pool draws, the trusted share of the draws and of the transitions, agreement with the teacher on
    trusted transitions and the free share on untrusted transitions; pooled per arm.
split writes the key 'split' of eval/summary/trust_extra.json: on the second test set (U9, 704
    instances), the mean cost of Trust-gated PPO (TGI30), Guided PPO (G10) and Pure PPO (P10) on the
    instances where the H = 10 heuristic beat all-free on the gate episodes (T+) and on the others (T-), per
    view, with the subset sizes and the differences between these learners. No mean of the H = 10 heuristic
    or of all-free on a subset is written.
intervals writes the key 'intervals' of the same file: Trust-gated PPO against Guided PPO (H = 10
    teacher) on U9 in both views, with the statistics of revision1.trust_tests (exact permutation test of
    the seed values, wins/losses/ties, the sign test and two-level bootstrap intervals with 10,000 draws).
    Added after the results: descriptive, outside every test family.

Implementation choices (one per line):
- The pool jobs ran one thread each (torch threads 1) on a shared machine: wall-clock time bounds CPU time from above.
- A run of a chunk job starts at its '===== <time> start' line of log.txt; it ends at state.json 'finished' (last run).
- A run that wrote its part file while the launcher was down ends at the part file's modification time.
- A run cut by an outage has no recorded end: its seeds are counted from the 'chunk K: n/500 seeds' lines.
- Cut run, lower estimate: it ends at the last surviving file write in RUN/jobs or RUN/trust before the restart.
- Cut run, upper estimate: (seeds saved + 1) x the slowest seconds per seed of any chunk done in one run,
  at most the time to the restart. The upper bound of the pool is the recorded time plus these upper estimates.
- Draws: sum of episodes_started of trust_log.csv (every training episode draws its instance from the pool).
- Agreement: sum(trusted_agree) / sum(trusted_groups), whole run and rows with step > last step - 10,240,
  the definition of trust_tests.fam_desc; the free share on untrusted transitions: untrusted_free / untrusted_groups.
- split: T+ in view v is the gate-block (episodes 200-209) mean of network_heuristic below all_free's in view v,
  as trust_tests.fam_desc; a learner's subset mean is the mean over the subset of its instance means over seeds.
- split: learner differences give wins, losses and ties of the instance means (tie: |diff| <= 1e-6 x all-free).
- intervals: trust_tests.arm_test with the permutation test (all 184,756 splits of the 20 seed values).
"""

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1.guidance_tests import G10, GATE, P10, TEST, Refused, plain, seeds, tie_counts  # noqa: E402
from revision1.make_sets import U9_SIZES  # noqa: E402
from revision1.settings import EVAL_DIR, JOBS_DIR, RUNS_ROOT, SETS_DIR, TRAIN_DIR, atomic_write_text  # noqa: E402
from revision1.trust_pool import N_CHUNKS, N_POOL, POOL_DIR, POOL_FILE, META_FILE  # noqa: E402
from revision1.trust_tests import AF, CUTOFF, H10, LAST_STEPS, PERM, TGI30, U9Data, VIEWS, arm_test, labels_of  # noqa: E402

SUMMARY = EVAL_DIR / "summary"
TGI10X = seeds("TGI10x", 10)
TRAIN_ARMS = {"TGI30": TGI30, "TGI10x": TGI10X}
STATUS = {"TGI30": "trust-gated agents, H = 30 teacher (Trust-gated PPO)",
          "TGI10x": "exploratory: trust-gated agents, H = 10 teacher"}
LEARNERS = {"TGI30": TGI30, "G10": G10, "P10": P10}
ADDED = "added after the results (descriptive; outside every test family)"
U9_NOTE = "second test set (U9: 704 instances in 8 sets), built and opened after the analysis plan"


def write(path, obj):
    text = json.dumps(plain(obj), indent=1, default=lambda t: t.isoformat(timespec="seconds"))   # datetimes
    if not atomic_write_text(path, text):
        raise SystemExit(f"could not write {path}")
    print(f"wrote {path}")


def write_key(key, obj):
    """Store one key of eval/summary/trust_extra.json; the other keys stay."""
    out = SUMMARY / "trust_extra.json"
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    res[key] = plain(obj)
    write(out, res)


# ---------------------------------------------------------------- pool-time

def chunk_runs(k):
    """The runs of chunk job k: start, end (None if not recorded), end source, seeds saved, completed."""
    job = JOBS_DIR / f"trust_pool_c{k:03d}"
    state = json.loads((job / "state.json").read_text(encoding="utf-8"))
    lines = (job / "log.txt").read_text(encoding="utf-8").splitlines()
    heads = [(i, datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) for i, line in enumerate(lines)
             if (m := re.match(r"===== (\S+ \S+) start \(run \d+\)", line))]
    assert heads and state["status"] == "done", (k, state["status"])
    part_time = datetime.fromtimestamp((POOL_DIR / f"part_{k:03d}.csv").stat().st_mtime)
    runs = []
    for j, (i, start) in enumerate(heads):
        body = lines[i:heads[j + 1][0] if j + 1 < len(heads) else len(lines)]
        saved = sum(bool(re.fullmatch(rf"chunk {k}: \d+/500 seeds", x)) for x in body)
        done = f"chunk {k} complete" in body
        last = j + 1 == len(heads)
        if last:
            end, source = datetime.fromisoformat(state["finished"]), "state.json finished"
        elif done:
            end, source = part_time, "part file time (the launcher was down)"
        else:
            end, source = None, "not recorded (cut by an outage)"
        runs.append(dict(chunk=k, run=j + 1, start=start, end=end, end_source=source, seeds_saved=saved,
                         completed_chunk=done, next_start=heads[j + 1][1] if not last else None))
    assert sum(r["seeds_saved"] for r in runs) == 500, (k, [r["seeds_saved"] for r in runs])
    return runs


def last_write_before(t):
    """The latest modification time before t of the files that survive in RUN/jobs and RUN/trust."""
    times = [p.stat().st_mtime for top in (JOBS_DIR, RUNS_ROOT / "trust") for p in top.rglob("*") if p.is_file()]
    return datetime.fromtimestamp(max(x for x in times if x < t.timestamp()))


def pool_time():
    runs = [r for k in range(N_CHUNKS) for r in chunk_runs(k)]
    whole = [r for r in runs if r["run"] == 1 and r["completed_chunk"] and r["seeds_saved"] == 500]
    rate = [(r["end"] - r["start"]).total_seconds() / 500 for r in whole]   # wall seconds per seed
    slowest = max(rate)
    for r in runs:
        r["hours"] = (r["end"] - r["start"]).total_seconds() / 3600 if r["end"] else None
        if r["end"] is None:
            lw = last_write_before(r["next_start"])
            gap = (r["next_start"] - r["start"]).total_seconds()
            r["last_write_before_restart"] = lw
            r["hours_lower"] = max(0.0, (lw - r["start"]).total_seconds()) / 3600
            r["hours_upper"] = min(gap, (r["seeds_saved"] + 1) * slowest) / 3600
    cut = [r for r in runs if r["end"] is None]
    recorded = sum(r["hours"] for r in runs if r["hours"] is not None)
    lower, upper = recorded + sum(r["hours_lower"] for r in cut), recorded + sum(r["hours_upper"] for r in cut)
    starts, ends = [r["start"] for r in runs], [r["end"] for r in runs if r["end"]]
    asm = json.loads((JOBS_DIR / "trust_pool_assemble" / "state.json").read_text(encoding="utf-8"))

    pool = pd.read_csv(POOL_FILE, usecols=["seed", "w_H10", "w_H30", "episode_length_AF", "episode_length_H10",
                                           "episode_length_H30"])
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    assert len(pool) == N_POOL == meta["n"] and pool["seed"].is_unique
    split = {T: dict(trusted=int(pool[f"w_{T}"].sum()), untrusted=int((pool[f"w_{T}"] == 0).sum()),
                     trusted_share=float(pool[f"w_{T}"].mean())) for T in ("H30", "H10")}
    assert all(split[T]["trusted"] == meta[f"n_trusted_{T}"] for T in split)

    res = dict(
        what="compute time of the label pool (trust/pool): 30,000 pool seeds, each with one episode of all-free, "
             "of the network heuristic with H = 10 and with H = 30 (common random numbers) and the features at s_0",
        machine="shared machine (the launcher ran up to 12 CPU jobs at once); each chunk ran as one single-threaded "
                "process, so its wall-clock time bounds its CPU time from above. Not idle-machine time: the "
                "idle-machine time of the label pairs comes from revision1.timing.",
        n_seeds=N_POOL, n_chunks=N_CHUNKS, episodes=3 * N_POOL,
        label_pairs_trust_gated_H30=dict(pairs=N_POOL, episodes=2 * N_POOL,
                                         note="the all-free and H = 30 episodes of every pool seed; the H = 10 "
                                              "episodes and the s_0 features are the rest of the pool"),
        upper_bound_cpu_hours=upper,
        lower_estimate_hours=lower,
        recorded_hours=recorded,
        cut_runs=dict(n=len(cut), seeds_saved=sum(r["seeds_saved"] for r in cut),
                      hours_lower=sum(r["hours_lower"] for r in cut), hours_upper=sum(r["hours_upper"] for r in cut),
                      note="runs cut by an outage on 2026-12-08: the launcher restarted them, and each resumed from "
                           "its last saved seed; the seed in progress at the outage was computed again"),
        seconds_per_seed_whole_runs=dict(n_runs=len(rate), median=float(np.median(rate)), min=min(rate), max=slowest),
        wall_clock_span=dict(first_start=min(starts), last_end=max(ends),
                             hours=(max(ends) - min(starts)).total_seconds() / 3600),
        assemble_job_seconds=(datetime.fromisoformat(asm["finished"]) - datetime.fromisoformat(asm["started"])).total_seconds(),
        pool_split=dict(rule="trusted (w_T = 1) if the teacher T is cheaper than all-free on the planner's net cost and "
                             "under the provision view in the paired pool episode", **split),
        episode_epochs=dict(note="sum over the 30,000 pool seeds of the episode length in decision epochs (at most 50)",
                            **{p: int(pool[f"episode_length_{p}"].sum()) for p in ("AF", "H10", "H30")}),
        runs=runs,
        sources=["RUN/jobs/trust_pool_c000-c059/state.json and log.txt", "RUN/trust/pool/part_*.csv (times)",
                 "RUN/trust/pool/pool.csv", "RUN/trust/pool/pool_meta.json"],
        created=datetime.now().isoformat(timespec="seconds"))
    write(SUMMARY / "label_time.json", res)
    print(f"label pool: upper bound {upper:.2f} CPU-h (recorded {recorded:.2f} h; {len(cut)} cut runs "
          f"{res['cut_runs']['hours_lower']:.2f}-{res['cut_runs']['hours_upper']:.2f} h); trusted H30 "
          f"{split['H30']['trusted']} ({split['H30']['trusted_share']:.4f})")


# ---------------------------------------------------------------- train-facts

def run_facts(label):
    ck = TRAIN_DIR / "checkpoints" / f"ppo_{label}"
    with open(ck / "trust_log.csv", newline="") as f:
        log = pd.DataFrame([{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)])
    assert log["step"].is_monotonic_increasing and log["step"].is_unique, label
    cfg = json.loads((ck / "trust_config.json").read_text(encoding="utf-8"))
    jl = sorted((TRAIN_DIR / "logs" / f"ppo_{label}").glob("training_*.jsonl"))
    rows = [json.loads(x) for f in jl for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    tail = log["step"] > log["step"].max() - LAST_STEPS
    s = log.sum()
    return dict(
        teacher=cfg["label"], mode=cfg["mode"], omega=cfg["omega"], last_step=int(log["step"].max()),
        updates=len(log), draws=int(s["episodes_started"]), trusted_draws=int(s["trusted_started"]),
        trusted_share_of_draws=s["trusted_started"] / s["episodes_started"],
        transitions=int(s["trusted_transitions"] + s["untrusted_transitions"]),
        trusted_share_of_transitions=s["trusted_transitions"] / (s["trusted_transitions"] + s["untrusted_transitions"]),
        agreement_whole_run=s["trusted_agree"] / s["trusted_groups"],
        **{f"agreement_last_{LAST_STEPS}_steps": log.loc[tail, "trusted_agree"].sum() / log.loc[tail, "trusted_groups"].sum()},
        untrusted_free_share=s["untrusted_free"] / s["untrusted_groups"],
        sums={c: int(s[c]) for c in log.columns if c != "step"},
        **{f"sums_last_{LAST_STEPS}_steps": {c: int(log.loc[tail, c].sum()) for c in ("trusted_groups", "trusted_agree")}},
        jsonl_files=len(jl), jsonl_last_timesteps=rows[-1]["timesteps"] if rows else None,
        wall_clock_hours_shared_machine=sum(max(json.loads(x)["time_elapsed"] for x in f.read_text(encoding="utf-8").splitlines()
                                                if x.strip()) for f in jl) / 3600)


def pooled(runs):
    s = {c: sum(r["sums"][c] for r in runs.values()) for c in next(iter(runs.values()))["sums"]}
    t = {c: sum(r[f"sums_last_{LAST_STEPS}_steps"][c] for r in runs.values()) for c in ("trusted_groups", "trusted_agree")}
    vals = lambda k: [r[k] for r in runs.values()]  # noqa: E731
    return dict(
        runs=len(runs), draws=s["episodes_started"], trusted_draws=s["trusted_started"],
        trusted_share_of_draws=s["trusted_started"] / s["episodes_started"],
        trusted_share_of_transitions=s["trusted_transitions"] / (s["trusted_transitions"] + s["untrusted_transitions"]),
        agreement_whole_run=s["trusted_agree"] / s["trusted_groups"],
        **{f"agreement_last_{LAST_STEPS}_steps": t["trusted_agree"] / t["trusted_groups"]},
        untrusted_free_share=s["untrusted_free"] / s["untrusted_groups"],
        range_over_runs={k: [min(vals(k)), max(vals(k))] for k in
                         ("draws", "trusted_share_of_draws", "agreement_whole_run", f"agreement_last_{LAST_STEPS}_steps",
                          "untrusted_free_share", "last_step")})


def train_facts():
    out = dict(source="training data: one row per PPO update in trust_log.csv (revision1.trust_train); agreement is "
                      "measured on the eval-mode greedy policy before each update",
               definitions={
                   "draws": "training episodes started; each draws its instance seed from the 30,000-seed pool",
                   "trusted_share_of_draws": "share of the draws whose pool label is 1 (trusted)",
                   "agreement": "share of the group designations on trusted transitions that equal the teacher's "
                                f"(whole run, and the rows with step > the run's last step - {LAST_STEPS:,})",
                   "untrusted_free_share": "share of the group designations on untrusted transitions that are free",
                   "wall_clock_hours_shared_machine": "time_elapsed of the jsonl log; shared machine, not for timing tables"},
               arms={})
    for arm, labels in TRAIN_ARMS.items():
        runs = {lab: run_facts(lab) for lab in labels}
        out["arms"][arm] = dict(status=STATUS[arm], pooled=pooled(runs), runs=runs)
    out["created"] = datetime.now().isoformat(timespec="seconds")
    write(SUMMARY / "trust_train_facts.json", out)
    for arm, a in out["arms"].items():
        p = a["pooled"]
        print(f"{arm}: {p['runs']} runs, draws {p['draws']:,}, trusted share {p['trusted_share_of_draws']:.4f}, "
              f"agreement {p['agreement_whole_run']:.4f} (last {LAST_STEPS:,} steps "
              f"{p[f'agreement_last_{LAST_STEPS}_steps']:.4f})")


# ---------------------------------------------------------------- split and intervals

def u9_data():
    root = SimpleNamespace(eval=EVAL_DIR, sets=SETS_DIR, train=TRAIN_DIR, sizes=U9_SIZES)
    return U9Data(root, CUTOFF, datetime.now() >= CUTOFF)


def split():
    d = u9_data()
    use, _ = d.arms({**LEARNERS, AF: [AF]})
    guse, _ = d.arms({H10: [H10], AF: [AF]}, GATE)
    short = [a for a, x in {**use, **guse}.items() if x is None]
    if short:
        raise Refused(f"Refused: too few files at the cutoff for {short}; nothing was written.")
    d.read(labels_of(use))
    d.read(labels_of(guse), GATE)
    views = {}
    for v in VIEWS:
        tplus = d.v[(GATE, H10)][v] < d.v[(GATE, AF)][v]
        af = d.v[(TEST, AF)][v]
        x = {arm: d.mat(use[arm], v).mean(1) for arm in LEARNERS}
        subsets = {}
        for name, m in (("t_plus", tplus), ("t_minus", ~tplus)):
            diffs = {}
            for a, b in (("TGI30", "G10"), ("TGI30", "P10"), ("G10", "P10")):
                w, l, t = tie_counts(x[a][m], x[b][m], af[m])
                diffs[f"{a} - {b}"] = dict(mean_diff=(x[a][m] - x[b][m]).mean(), wins=w, losses=l, ties=t)
            subsets[name] = dict(n=int(m.sum()), mean={arm: x[arm][m].mean() for arm in LEARNERS},
                                 learner_differences=diffs)
        views[v] = subsets
    write_key("split", dict(
        data=U9_NOTE, status="descriptive",
        rule="T+ in view v: gate-block (episodes 200-209) mean of network_heuristic < that of all_free in view v "
             "(as revision1.trust_tests.fam_desc); T- the other instances",
        learners={a: dict(labels=use[a]) for a in LEARNERS},
        guard="learners only: no mean of the H = 10 heuristic or of all-free on T+ or T-",
        views=views, created=datetime.now().isoformat(timespec="seconds")))
    for v, s in views.items():
        print(f"{v}: |T+| = {s['t_plus']['n']}, |T-| = {s['t_minus']['n']}")


def intervals():
    d = u9_data()
    use, _ = d.arms({"TGI30": TGI30, "G10": G10, AF: [AF]})
    d.read(labels_of(use))
    tests = [dict(arm_test(d, use, f"TGI30 vs G10 ({v})", v, "TGI30", "G10", PERM), status=ADDED) for v in VIEWS]
    write_key("intervals", dict(
        data=U9_NOTE, status=ADDED,
        what="Trust-gated PPO (TGI30, H = 30 teacher) against Guided PPO (G10, decaying-weight design, H = 10 teacher)",
        statistics="revision1.trust_tests.compare: exact permutation test of the seed values (all splits), wins/losses/"
                   "ties of the instance means (tie: |diff| <= 1e-6 x all-free), exact sign test, two-level bootstrap "
                   "(seeds within each arm, then instances within each set), 10,000 draws from default_rng(0); "
                   "relative numbers are shares of the mean all-free cost",
        tests=tests, created=datetime.now().isoformat(timespec="seconds")))
    for t in tests:
        if t["completed"]:
            print(f"{t['id']}: diff {t['mean_diff']:.1f} ({100 * t['rel_diff']:.2f}% of AF), CI "
                  f"[{100 * t['ci_rel'][0]:.2f}%, {100 * t['ci_rel'][1]:.2f}%], W/L/T {t['wins']}/{t['losses']}/{t['ties']}, "
                  f"p {t['p']:.4g}")
        else:
            print(f"{t['id']}: not completed: {t['reason']}")


COMMANDS = {"pool-time": pool_time, "train-facts": train_facts, "split": split, "intervals": intervals}


def main():
    ap = argparse.ArgumentParser(description="Extra numbers on trust-gated guidance (T5, T7, T10)")
    ap.add_argument("command", choices=list(COMMANDS))
    args = ap.parse_args()
    try:
        COMMANDS[args.command]()
    except Refused as e:
        print(e)
        sys.exit(2)


if __name__ == "__main__":
    main()
