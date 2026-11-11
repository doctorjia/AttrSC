#!/usr/bin/env python3
"""Stage A: reconstruct completed default-gate traces; no inference or policy replay.

Run from any directory. Outputs are confined to this analysis folder (or --out).
All online labels/decisions are preserved; incomplete and nondefault runs are
inventoried but excluded. Requires numpy, pandas, pyarrow and matplotlib.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
MIN_REAL = 4
SERIES = {
    "vcache_historical": "vCache historical / 30,983 queries x 3 seeds",
    "mvr_frozen": "MVR frozen / 30,285 queries x 3 seeds",
    "vcache_full": "vCache streaming-v2 / 42,580 queries x 1 seed",
}
TRACK = ROOT / "results/attrsc_lmarena_track_b_global"
MVR = ROOT / "results/attrsc_lmarena_track_b_decontaminated_v1"
V2 = ROOT / "results/attrsc_lmarena_streaming_v2"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


class Sources:
    def __init__(self):
        self.files = {}

    def add(self, path):
        path = Path(path).resolve()
        if str(path) not in self.files:
            st = path.stat()
            self.files[str(path)] = {"sha256": sha(path), "bytes": st.st_size,
                                     "mtime_ns": st.st_mtime_ns}
        return path

    def json(self, path):
        return json.loads(self.add(path).read_text())

    def array(self, path):
        return np.load(self.add(path), allow_pickle=False, mmap_mode="r")

    def verify_unchanged(self):
        for path, old in self.files.items():
            st = Path(path).stat()
            assert st.st_size == old["bytes"] and st.st_mtime_ns == old["mtime_ns"], path
            assert sha(path) == old["sha256"], path


def ratio(n, d):
    return float(n / d) if d else None


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def bin_count(n):
    if n < 4:
        return str(n)
    if n < 8:
        return "4-7"
    if n < 16:
        return "8-15"
    return "16+"


def reconstruct(records, series, seed, schema, expected_order):
    """Use pre-decision counts, then MISS feedback, then conditional insertion."""
    n = len(records)
    assert n == len(expected_order)
    state, events = {}, []
    feedback_calls = 0
    for offset, row in enumerate(records):
        event = offset + 1
        qid = int(row["query_id"])
        assert qid == int(expected_order[offset]), (series, seed, event, "order")
        if schema == "historical_vcache":
            assert row["event_index"] == event
            cid = row["candidate_query_id"]
            cid = None if cid is None else str(cid)
            hit, positive = row["predicted_hit"], row["candidate_label"]
            size = row["cache_size_after"]
            admissions = size - len(state)
            inserted_key = str(qid)
            reported_prior = row["observations_before"] if cid is not None else None
            score = row["candidate_query_similarity"]
            cosine = row["candidate_answer_similarity"]
            graph_available = row["reusable_answer_available"]
            tokens = None
        elif schema == "historical_mvr":
            assert row["event"] == event
            cid = row["candidate_id"]
            cid = None if cid is None else str(cid)
            hit = row["hit"]
            cosine = row["candidate_answer_cosine"]
            positive = cosine is not None and cosine >= .8
            admissions = int(row["inserted"])
            size, inserted_key = row["cache_size"], str(qid)
            reported_prior = None
            score = row["maxsim_score"]
            graph_available = row["reusable_answer_available"]
            tokens = None
            assert row["feedback_calls"] == int(cid is not None and not hit)
        else:
            assert schema == "streaming_vcache" and row["position"] == offset
            cid, hit = row["candidate_entry_id"], row["kind"] == "hit"
            assert row["kind"] in ("hit", "miss")
            admissions = row["report"]["admissions"]
            size = row["report"]["memory"]["entries"]
            inserted_key = f"vcache:{len(state)}"
            # Durable v2 MISS scores describe the generated answer, NOT the
            # candidate. Recover its acquired label from conditional admission.
            positive = (row["score"]["equivalent"] if hit else
                        cid is not None and admissions == 0)
            reported_prior, score, cosine, graph_available = None, None, None, None
            tokens = sum(row["baseline_estimate"].values())
            assert row["real_observations"] == int(cid is not None and not hit)
            assert row["report"]["synthetic_anchors"] == 2 * admissions
            assert row["feedback_reason"] == (None if hit else "miss")
        assert type(hit) is bool and type(positive) is bool
        assert admissions in (0, 1)
        real_before, candidate_origin = None, None
        if cid is not None:
            assert cid in state, (series, seed, event, cid)
            entry = state[cid]
            candidate_origin, real_before = entry["origin_query_id"], entry["real_feedback"]
            if reported_prior is not None:
                assert reported_prior == real_before + 2
            entry["candidate_requests"] += 1
            entry["positive_candidate_requests"] += int(positive)
            entry["last_selected_event"] = event
            if real_before >= MIN_REAL:
                entry["eligible_candidate_requests"] += 1
                if entry["first_eligible_event"] is None:
                    entry["first_eligible_event"] = event
            if real_before < MIN_REAL:
                assert not hit, (series, seed, event, "cold HIT")
                entry["cold_positive_requests"] += int(positive)
            if hit:
                entry["hits"] += 1
                entry["correct_hits"] += int(positive)
                if entry["first_hit_event"] is None:
                    entry["first_hit_event"] = event
            else:
                feedback_calls += 1
                entry["real_feedback"] += 1
                entry["positive_feedback"] += int(positive)
                if entry["real_feedback"] == MIN_REAL:
                    entry["matured_at_event"] = event
        else:
            assert event == 1 and not hit and not positive
        assert admissions == int(not hit and (cid is None or not positive)), (series, seed, event)
        if schema != "streaming_vcache" and cid is not None:
            assert bool(cosine >= .8) == positive
            if hit:
                correct_field = "returned_correct" if schema == "historical_mvr" else "returned_answer_correct"
                assert row[correct_field] == positive
                if schema == "historical_mvr":
                    assert str(row["returned_id"]) == cid
        cold = cid is not None and real_before < MIN_REAL
        if cid is None:
            partition = "no_candidate"
        elif hit:
            partition = "correct_hit" if positive else "wrong_hit"
        elif cold:
            partition = "cold_correct_miss" if positive else "cold_incorrect_miss"
        else:
            partition = "eligible_correct_miss" if positive else "eligible_incorrect_miss"
        events.append(dict(series=series, seed=seed, event=event, query_id=qid,
                           candidate_entry_id=cid, candidate_query_id=candidate_origin,
                           real_observations_before=real_before, hit=hit, candidate_correct=positive,
                           cold=cold, partition=partition, admitted=bool(admissions),
                           candidate_score=score, candidate_answer_cosine=cosine,
                           graph_reusable_available=graph_available, baseline_tokens=tokens,
                           cache_size_after=size, decile=min(10, offset * 10 // n + 1),
                           observation_bin="no_candidate" if cid is None else bin_count(real_before)))
        if admissions:
            assert inserted_key not in state
            state[inserted_key] = dict(series=series, seed=seed, entry_id=inserted_key,
                origin_query_id=qid, inserted_event=event, insertion_decile=min(10, offset * 10 // n + 1),
                remaining_requests=n-event, real_feedback=0, positive_feedback=0,
                candidate_requests=0, positive_candidate_requests=0, cold_positive_requests=0,
                eligible_candidate_requests=0, hits=0, correct_hits=0,
                matured_at_event=None, first_eligible_event=None, first_hit_event=None,
                last_selected_event=None)
        assert len(state) == size, (series, seed, event, "cache size")
    entries = []
    for entry in state.values():
        maturity = entry["matured_at_event"]
        entry["mature"] = maturity is not None
        entry["requests_to_maturity"] = None if maturity is None else maturity-entry["inserted_event"]
        entry["real_feedback_bin"] = bin_count(entry["real_feedback"])
        entries.append(entry)
    assert feedback_calls == sum(e["real_feedback"] for e in entries)
    assert len(set(e["query_id"] for e in events)) == n
    return pd.DataFrame(events), pd.DataFrame(entries)


def event_metrics(events):
    counts = Counter(events.partition)
    n = len(events)
    nonempty = int(events.candidate_entry_id.notna().sum())
    positive = int(events.candidate_correct.sum())
    cold = int(events.cold.sum())
    hit = int(events.hit.sum())
    correct = counts["correct_hit"]
    wrong = counts["wrong_hit"]
    eligible = nonempty-cold
    return dict(requests=n, nonempty_requests=nonempty, hits=hit, correct_hits=correct, wrong_hits=wrong,
        cold_requests=cold, eligible_requests=eligible, candidate_correct_requests=positive,
        cold_correct_requests=counts["cold_correct_miss"], eligible_correct_misses=counts["eligible_correct_miss"],
        real_feedback_calls=nonempty-hit, backend_answer_requests=n-hit,
        hit_rate=ratio(hit,n), correct_hit_rate=ratio(correct,n), wrong_hits_per_request=ratio(wrong,n),
        wrong_fraction_among_hits=ratio(wrong,hit), hit_precision=ratio(correct,hit),
        cold_fraction_all_requests=ratio(cold,n), cold_fraction_nonempty=ratio(cold,nonempty),
        correct_candidate_blocked_fraction=ratio(counts["cold_correct_miss"],positive),
        cold_candidate_correct_fraction=ratio(counts["cold_correct_miss"],cold),
        eligible_hit_rate=ratio(hit,eligible),
        eligible_correct_candidate_hit_rate=ratio(correct,positive-counts["cold_correct_miss"]),
        correct_candidate_realization_rate=ratio(correct,positive))


def entry_metrics(entries):
    n = len(entries)
    mature = entries.mature.astype(bool)
    early = entries[entries.insertion_decile <= 2]
    observed_delays = entries.loc[mature, "requests_to_maturity"]
    result = dict(entries=n, mature_entries=int(mature.sum()), immature_entries=int((~mature).sum()),
        immature_entry_fraction=ratio((~mature).sum(),n),
        never_selected_entries=int((entries.candidate_requests == 0).sum()),
        never_selected_fraction=float((entries.candidate_requests == 0).mean()),
        mean_real_feedback=float(entries.real_feedback.mean()), median_real_feedback=float(entries.real_feedback.median()),
        p90_real_feedback=float(entries.real_feedback.quantile(.9)),
        mature_without_later_candidate=int((mature & (entries.eligible_candidate_requests == 0)).sum()),
        mature_without_any_hit=int((mature & (entries.hits == 0)).sum()),
        entries_ever_hit=int((entries.hits > 0).sum()),
        entries_ever_correct_hit=int((entries.correct_hits > 0).sum()),
        early_entries=len(early), early_immature_fraction=ratio((~early.mature).sum(),len(early)),
        median_requests_to_maturity_among_mature=float(observed_delays.median()) if len(observed_delays) else None)
    for horizon in (1000, 5000):
        cohort = entries[entries.remaining_requests >= horizon]
        successes = ((cohort.requests_to_maturity.notna()) & (cohort.requests_to_maturity <= horizon)).sum()
        result[f"entries_with_{horizon}_request_followup"] = len(cohort)
        result[f"matured_within_{horizon}_requests_fraction"] = ratio(successes,len(cohort))
    return result


def verify_answer_vectors(events, shared, sources):
    ids = sources.array(shared / "query_ids.npy")
    vec = sources.array(shared / "answer_vectors.npy")
    position = {int(q): i for i,q in enumerate(ids)}
    selected = events[events.candidate_entry_id.notna()]
    left = np.array([position[q] for q in selected.query_id], dtype=int)
    right = np.array([position[q] for q in selected.candidate_query_id], dtype=int)
    computed = np.empty(len(left),dtype=np.float32)
    for start in range(0,len(left),256):
        end = start+256
        computed[start:end] = np.einsum("ij,ij->i", vec[left[start:end]],vec[right[start:end]])
    error = float(np.max(np.abs(computed-selected.candidate_answer_cosine.to_numpy())))
    assert error < 1e-5, error
    assert np.array_equal(computed >= .8, selected.candidate_correct.to_numpy())
    return dict(checked_pairs=len(selected), max_abs_cosine_error=error, label_mismatches=0)


def self_check():
    rows = []
    for i,(cid,positive,hit,admit,size,prior) in enumerate([
        (None,False,False,1,1,0),(0,True,False,0,1,2),(0,False,False,1,2,3),
        (0,True,False,0,2,4),(0,True,False,0,2,5),(0,True,True,0,2,6)]):
        rows.append(dict(event_index=i+1,query_id=i,candidate_query_id=cid,predicted_hit=hit,
            candidate_label=positive,cache_size_after=size,observations_before=prior,
            candidate_query_similarity=None if cid is None else .9,
            candidate_answer_similarity=None if cid is None else (.9 if positive else .2),
            reusable_answer_available=positive,returned_answer_correct=positive if hit else None))
    e,c = reconstruct(rows,"fixture",0,"historical_vcache",np.arange(6))
    assert e.cold.tolist() == [False,True,True,True,True,False]
    assert c.iloc[0].matured_at_event == 5 and c.iloc[0].first_eligible_event == 6
    assert c.iloc[1].real_feedback == 0 and not c.iloc[1].mature
    assert event_metrics(e)["correct_candidate_blocked_fraction"] == .75
    assert ratio(0,0) is None
    corrupted = [dict(r) for r in rows]
    corrupted[4]["predicted_hit"] = True
    try:
        reconstruct(corrupted,"fixture",0,"historical_vcache",np.arange(6))
    except AssertionError:
        pass
    else:
        raise AssertionError("cold HIT corruption was not rejected")


def make_figures(out, events, entries, deciles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig,axes = plt.subplots(2,3,figsize=(15,8.2),layout="constrained")
    for column,series in enumerate(SERIES):
        entry = entries[entries.series == series]
        ev = events[events.series == series]
        ax=axes[0,column]
        x=np.arange(0,17)
        pooled=np.array([(entry.real_feedback <= k).mean() for k in x])
        ax.step(x,pooled,where="post",color="#176a9c",lw=2)
        for seed,g in entry.groupby("seed"):
            ax.step(x,[(g.real_feedback <= k).mean() for k in x],where="post",color="#176a9c",alpha=.22)
        ax.axvline(4,color="#c15a19",ls="--",lw=1.4)
        ax.annotate(f"Fewer than 4: {(entry.real_feedback<4).mean():.1%}",xy=(3,(entry.real_feedback<=3).mean()),
                    xytext=(6,.55),arrowprops={"arrowstyle":"->","color":"#555"})
        ax.set(xlim=(0,16),ylim=(0,1.02),xlabel="Real feedback per entry at stream end",
               ylabel="Cumulative fraction of entries",title=SERIES[series].replace(" / ","\n"))
        ax.set_xticks([0,2,4,8,12,16]);ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y",alpha=.18)
        ax=axes[1,column]
        for seed,g in deciles[deciles.series==series].groupby("seed"):
            ax.plot(g.decile,g.cold_fraction_all_requests,color="#176a9c",alpha=.35,lw=1)
        pooled_deciles=ev.groupby("decile").cold.mean()
        ax.plot(pooled_deciles.index,pooled_deciles.values,color="#176a9c",marker="o",lw=2,label="All requests below gate")
        positive=ev[ev.candidate_correct].groupby("decile").cold.mean()
        ax.plot(positive.index,positive.values,color="#c15a19",marker="s",ls="--",lw=1.8,label="Correct candidates below gate")
        ax.set(xlim=(1,10),ylim=(0,1.02),xlabel="Stream decile",ylabel="Fraction of requests / candidates")
        ax.set_xticks([1,2,4,6,8,10]);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="y",alpha=.18)
        if column==0:ax.legend(loc="lower left",fontsize=8)
    fig.suptitle("Stage A: per-entry feedback scarcity persists across completed streams\n"
                 "Distinct populations and protocols; panels are not a method ranking. Gate: 4 real + 2 synthetic observations.",fontsize=13)
    for suffix in ("png","pdf"):
        fig.savefig(out/f"feedback_scarcity.{suffix}",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout="constrained")
    for ax,series in zip(axes,SERIES):
        e=events[(events.series==series)&events.candidate_correct]
        counts=[int(e.cold.sum()),int(((~e.cold)&(~e.hit)).sum()),int(e.hit.sum())]
        values=np.array(counts)/len(e)
        ax.barh([2,1,0],values,color=["#b85826","#707b8b","#167f79"])
        for y,v,c in zip([2,1,0],values,counts):
            ax.text(min(v+.015,.87),y,f"{v:.1%} ({c:,})",va="center",fontsize=9)
        ax.set_yticks([2,1,0],["Below gate: MISS","Gate satisfied: MISS","Correct HIT"])
        ax.set(xlim=(0,1.08),xlabel="Fraction of requests with a correct selected candidate",
               title=SERIES[series].replace(" / ","\n"))
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    fig.suptitle("Observed correct-candidate opportunities\nBelow-gate counts are not counterfactual hits recoverable by lowering the gate.",fontsize=13)
    for suffix in ("png","pdf"):
        fig.savefig(out/f"correct_candidate_partition.{suffix}",dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    out=args.out.resolve()
    assert out == HERE or not out.is_relative_to(ROOT/"results"), "Do not overwrite experimental results"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():
        raise FileExistsError("Use a fresh --out directory to preserve an existing diagnostic")
    try:os.nice(10)
    except OSError:pass
    started=time.perf_counter();self_check();sources=Sources()
    for path in [Path(__file__), ROOT/"benchmarks/lmarena_stream/adapters/vcache.py",
                 ROOT/"scripts/eval_attrsc_lmarena_track_b_native.py",ROOT/"scripts/eval_mvr_cache_attrsc_lmarena.py"]:
        sources.add(path)
    sources.json(TRACK/"vcache/run_manifest.json")
    sources.json(MVR/"mvr_cache/manifest.json")
    specs=[];inventory=[]
    for seed in SEEDS:
        specs.extend([
            ("vcache_historical",seed,"historical_vcache",TRACK/"vcache"/f"seed_{seed}",TRACK/"shared"),
            ("mvr_frozen",seed,"historical_mvr",MVR/"mvr_cache"/f"seed_{seed}",MVR/"shared")])
    base=V2/"p5_formal/runs"
    for method in ("vcache","mvr_cache_online"):
        for path in sorted((base/method).glob("*/seed_*/result.json")):
            d=sources.json(path);p=d["parameters"];s=d["summary"]
            selected=(method=="vcache" and d["status"]=="complete" and s["requests"]==42580
                      and p["min_real_observations"]==4 and p["delta"]==.02)
            inventory.append(dict(run_id=d["id"],method=method,status=d["status"],requests=s["requests"],
                min_real_observations=p["min_real_observations"],delta=p["delta"],selected=selected,
                reason="completed default" if selected else "incomplete and/or nondefault; excluded from Stage A totals"))
            if selected:specs.append(("vcache_full",d["seed"],"streaming_vcache",path.parent,V2/"shared"))
    frames=[];entry_frames=[];checks=[];summaries=[];populations={}
    for series,seed,schema,folder,shared in specs:
        summary_path=folder/("result.json" if schema=="streaming_vcache" else "summary.json")
        d=sources.json(summary_path)
        s=d["summary"] if schema=="streaming_vcache" else d
        if schema=="historical_vcache":
            assert s["complete"] and s["settings"]["minimum_observations_to_exploit"]==6
            assert s["settings"]["delta"]==.02 and s["settings"]["policy"]=="verified"
        elif schema=="historical_mvr":assert s["complete"] and s["delta"]==.02
        else:assert d["status"]=="complete" and d["accounting_complete"]
        sources.json(shared/"manifest.json")
        order=sources.array(shared/f"order_seed_{seed}.npy")
        trace=sources.add(folder/("events.jsonl" if schema=="streaming_vcache" else "trace.jsonl"))
        with trace.open() as handle:records=[json.loads(line) for line in handle]
        events,entries=reconstruct(records,series,seed,schema,order)
        em=event_metrics(events);cm=entry_metrics(entries)
        if series in populations:assert populations[series] == set(order.tolist())
        populations[series]=set(order.tolist())
        check=dict(series=series,seed=seed,requests=len(events),trace_sha256=sha(trace),
            unique_ids=True,order_matches=True,cache_lifecycle_reconstructed=True,
            no_cold_hits=True,no_hit_feedback=True,counts_reconciled=True)
        confusion={"tp":em["correct_hits"],"fp":em["wrong_hits"],
                   "fn":em["candidate_correct_requests"]-em["correct_hits"],
                   "tn":len(events)-em["candidate_correct_requests"]-em["wrong_hits"]}
        if schema != "streaming_vcache":
            for k,v in confusion.items():assert v==s["actual_candidate_confusion"][k],(series,seed,k)
            check["answer_vector_verification"]=verify_answer_vectors(events,shared,sources)
            reported_feedback=s["native_diagnostics"]["oracle_feedback_calls"] if schema=="historical_vcache" else s["feedback_calls"]
            assert em["real_feedback_calls"]==reported_feedback
            if schema=="historical_vcache":assert cm["entries"]==s["native_diagnostics"]["cache_size"]
            inventory.append(dict(run_id=f"{series}/seed_{seed}",method=series,status="complete",requests=len(events),
                                  min_real_observations=4,delta=.02,selected=True,reason="completed default"))
        else:
            for k in ("requests","hits","correct_hits","wrong_hits"):
                assert em[k]==s[k],(series,k)
            assert em["real_feedback_calls"]==s["real_observations"]==d["diagnostics"]["real_observations"]
            assert cm["entries"]==s["entry_admissions"]==d["diagnostics"]["entries"]
            assert s["synthetic_anchors"]==2*cm["entries"]
            check["candidate_label_source"]="HIT: live output score; MISS: recovered from native conditional admission; no historical-vector relabeling"
        summaries.append(dict(series=series,seed=seed,**em,**cm));checks.append(check)
        frames.append(events);entry_frames.append(entries)
        print(json.dumps({"series":series,"seed":seed,"requests":len(events),"entries":len(entries),
                          "cold_fraction":em["cold_fraction_all_requests"],"verified":True}),flush=True)
    events=pd.concat(frames,ignore_index=True);entries=pd.concat(entry_frames,ignore_index=True)
    run_table=pd.DataFrame(summaries)
    totals=[]
    for series in SERIES:
        e=events[events.series==series];c=entries[entries.series==series]
        totals.append(dict(series=series,seeds=sorted(e.seed.unique().tolist()),
                           queries_per_seed=e.groupby("seed").size().iloc[0].item(),
                           **event_metrics(e),**entry_metrics(c)))
    deciles=[];bins=[];cohorts=[]
    for (series,seed,decile),g in events.groupby(["series","seed","decile"]):
        deciles.append(dict(series=series,seed=int(seed),decile=int(decile),**event_metrics(g)))
    for (series,seed,b),g in events.groupby(["series","seed","observation_bin"]):
        bins.append(dict(series=series,seed=int(seed),observation_bin=b,**event_metrics(g)))
    for (series,seed,cohort),g in entries.groupby(["series","seed","insertion_decile"]):
        cohorts.append(dict(series=series,seed=int(seed),insertion_decile=int(cohort),**entry_metrics(g)))
    deciles=pd.DataFrame(deciles)
    # Population selection is context, not a substitute for online observations.
    qpath=sources.add(ROOT/"data/attrsc_LMArena/train.parquet")
    ppath=sources.add(ROOT/"data/attrsc_LMArena/semantic_pairs.parquet")
    q=pd.read_parquet(qpath,columns=["id"])
    p=pd.read_parquet(ppath,columns=["query_id_1","query_id_2","is_equivalent"])
    context=[]
    for series,ids in populations.items():
        selected=p[p.query_id_1.isin(ids)&p.query_id_2.isin(ids)]
        degree=Counter(selected.query_id_1)+Counter(selected.query_id_2)
        context.append(dict(series=series,queries=len(ids),pairs=len(selected),
            equivalent_pairs=int(selected.is_equivalent.sum()),median_graph_degree=float(np.median([degree[i] for i in ids])),
            zero_graph_degree_queries=sum(degree[i]==0 for i in ids)))
    assert populations["mvr_frozen"] <= populations["vcache_historical"]
    assert populations["vcache_historical"] <= set(q.id)
    full_present="vcache_full" in populations
    if full_present:assert populations["vcache_full"]==set(q.id)
    label_notes={
        "historical":"Fixed canonical-answer Qwen3 cosine >= 0.8; recomputed against source arrays for all candidate events.",
        "streaming_v2":"Preserved online labels. HIT uses recorded returned-answer score; candidate correctness on MISS reconstructed from conditional insertion (no insertion iff candidate equivalent). Recorded MISS output score is not candidate correctness.",
        "scope":"Answer similarity is a proxy, not independent human judgment. Historical and streaming-v2 scoring numerics can differ.",
    }
    definitions={
        "cold":"Before this decision: selected entry has <4 real observations (<6 including anchors). No candidate is separate.",
        "correct_candidate_blocked_fraction":"cold_correct_requests / candidate_correct_requests, including both HIT and MISS in denominator.",
        "immature_entry_fraction":"entries with <4 real feedback at stream end / all inserted entries; includes never-selected entries.",
        "early_immature_fraction":"same rate for entries inserted in first 20% of the stream; all have >=80% stream remaining.",
        "matured_within_h_requests_fraction":"Among entries with >=h later requests, fraction that accumulated 4 real observations within h requests after insertion.",
        "mature_without_later_candidate":"Entry reached 4 real observations during an update but was never selected by a later request.",
        "aggregate":"Pooled event/entry counts per series; seeds are repeated orderings of the same dataset, not independent datasets. Per-seed CSV also provided.",
        "zero_denominator":"JSON null / blank CSV; not zero.",
    }
    limitations=[
        "Stage A is descriptive reconstruction of realized trajectories. Blocked opportunities are not counterfactual recovered hits.",
        "The three series have different populations and/or protocol. They are not a controlled head-to-head comparison.",
        "MVR frozen checkpoint results are not MVR online-training results. The incomplete online run is excluded.",
        "Finite stream end censors entry maturation. Early cohorts and fixed follow-up horizons are reported to assess this.",
        "No candidate means first-request compulsory MISS, not observation-gate failure.",
        "Eligibility means count gate satisfied; remaining probabilistic/fit checks can still produce MISS.",
        "Static graph degree is threshold-restricted and is not online candidate frequency or an exhaustive equivalence test.",
        "AttrSC_LMArena is selected and deduplicated real-query data, not an untouched production request-frequency distribution.",
        "No parameter sweep, logistic refit, new cache run, LLM call, GPU job or training was performed.",
    ]
    events.to_parquet(out/"events.parquet",index=False)
    entries.to_parquet(out/"entries.parquet",index=False)
    run_table.to_csv(out/"per_run.csv",index=False)
    pd.DataFrame(totals).to_csv(out/"pooled_summary.csv",index=False)
    deciles.to_csv(out/"stream_deciles.csv",index=False)
    pd.DataFrame(bins).to_csv(out/"observation_bins.csv",index=False)
    pd.DataFrame(cohorts).to_csv(out/"entry_cohorts.csv",index=False)
    pd.DataFrame(inventory).to_csv(out/"run_inventory.csv",index=False)
    pd.DataFrame(context).to_csv(out/"population_context.csv",index=False)
    hist=entries.groupby(["series","seed","real_feedback"]).size().rename("entries").reset_index()
    hist.to_csv(out/"entry_feedback_histogram.csv",index=False)
    partition=events.groupby(["series","seed","partition"]).size().rename("requests").reset_index()
    partition.to_csv(out/"request_partition.csv",index=False)
    # Deterministic compact source preview uses IDs and decision metadata only.
    events.groupby(["series","seed"],sort=False).head(3).to_csv(out/"source_preview.csv",index=False)
    make_figures(out,events,entries,deciles)
    sources.verify_unchanged()
    elapsed=time.perf_counter()-started
    result=dict(stage="A",created_at=datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(),
        real_observation_gate=4,synthetic_anchors=2,total_observation_gate=6,
        completed_runs=len(specs),total_analyzed_events=len(events),analysis_wall_seconds=elapsed,
        source_runs_modified=False,new_llm_calls=0,new_gpu_jobs=0,parameter_trials=0,
        totals=totals,population_context=context,definitions=definitions,label_notes=label_notes,
        limitations=limitations,validation=dict(passed=True,self_check_passed=True,
            source_hashes_unchanged=True,run_checks=checks))
    write_json(out/"summary.json",result)
    write_json(out/"source_manifest.json",dict(created_at=result["created_at"],files=sources.files))
    lines=["步骤 A：完整日志诊断",f"完成时间：{result['created_at']}",
           f"完整运行 {len(specs)} 次；请求记录 {len(events):,} 条；诊断耗时 {elapsed:.2f} 秒。",
           "门槛为 4 次真实反馈 + 2 个合成观测；限制复用，不限制初始写入。", ""]
    for t in totals:
        lines.extend([SERIES[t['series']],
            f"  观测不足请求：{t['cold_requests']:,}/{t['requests']:,} = {t['cold_fraction_all_requests']:.2%}",
            f"  正确候选受阻：{t['cold_correct_requests']:,}/{t['candidate_correct_requests']:,} = {t['correct_candidate_blocked_fraction']:.2%}",
            f"  最终未成熟条目：{t['immature_entries']:,}/{t['entries']:,} = {t['immature_entry_fraction']:.2%}",
            f"  前20%插入条目的最终未成熟比例：{t['early_immature_fraction']:.2%}",
            f"  平均/中位真实反馈：{t['mean_real_feedback']:.3f}/{t['median_real_feedback']:.1f}",
            f"  正确 HIT / 全部请求：{t['correct_hits']:,}/{t['requests']:,} = {t['correct_hit_rate']:.3%}",
            f"  命中内错误率：{t['wrong_fraction_among_hits']:.2%}；错误 HIT / 请求：{t['wrong_hits_per_request']:.3%}",""])
    lines.extend(["解释边界：", "这些是不同数据范围/协议的描述性诊断，不是方法排名。",
        "观测不足且候选正确不等于降低门槛后一定命中；尚未执行 B/C。",
        "新版 vCache MISS 的 score 是生成答案的评分，不能作为候选标签；本诊断由原生条件插入重建候选反馈。",
        "新版 MVR 在线训练及其他未完成/非默认运行仅列入 run_inventory.csv，不混入完整流统计。",
        "成熟时间对未成熟条目右删失；同时给出早期插入队列和固定1000/5000请求随访。",
        "答案等价性是向量阈值代理；delta 不是命中内错误率的直接上界。", "",
        "复现（使用新目录）：",f"python {Path(__file__).resolve()} --out /tmp/observation-gate-stage-a-rerun", "",
        "文件：summary.json（含口径、校验和限制）；per_run.csv；pooled_summary.csv；",
        "events.parquet（逐请求）；entries.parquet（逐条目）；stream_deciles.csv；entry_cohorts.csv；",
        "observation_bins.csv；entry_feedback_histogram.csv；request_partition.csv；population_context.csv；",
        "source_manifest.json（输入哈希）；source_preview.csv；两张图的PNG/PDF版本。"])
    (out/"report.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps({"complete":True,"runs":len(specs),"events":len(events),"seconds":elapsed,"out":str(out)}),flush=True)


if __name__=="__main__":
    main()
