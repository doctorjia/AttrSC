#!/usr/bin/env python3
"""Fixed-history observation-gate sensitivity; this is not an online rollout.

Only original MISS outcomes update the recorded history. Each decision uses
strictly prior observations. Thresholds mask the same fitted probability; no
counterfactual action is fed back. Run with the mvr-cache Python environment.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
from enum import Enum
from importlib.metadata import version
import io
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from typing import Dict, List, Tuple
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STAGE_A = ROOT / "analysis/observation_gate_stage_a_20261026"
NATIVE_PATHS = [Path("/tmp/vCache/vcache/vcache_policy/strategies/verified.py"),
    ROOT / "baseline/MVR-Cache/mvr-cache/vcache/vcache_policy/strategies/verified.py"]
M_VALUES = (0, 1, 2, 4, 8)
SERIES = {
    "vcache_historical": "vCache / 30,983 queries per seed",
    "mvr_frozen": "MVR frozen / 30,285 queries per seed",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    def clean(item):
        if isinstance(item, dict):
            return {k:clean(v) for k,v in item.items()}
        if isinstance(item, (list,tuple)):
            return [clean(v) for v in item]
        if isinstance(item, np.generic):
            return clean(item.item())
        if isinstance(item, float) and math.isnan(item):
            return None  # pandas represents intentionally undefined ratios as NaN.
        return item
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def ratio(a, b):
    return float(a / b) if b else None


def observation_bin(n):
    return str(n) if n < 4 else ("4-7" if n < 8 else ("8-15" if n < 16 else "16+"))


def load_native():
    """Compile the unmodified statistical classes without importing model code."""
    blocks = []
    receipts = []
    for path in NATIVE_PATHS:
        tree = ast.parse(path.read_text())
        selected = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("_Action", "_Algorithm")]
        assert len(selected) == 2
        canonical = ast.dump(ast.Module(body=selected, type_ignores=[]), include_attributes=False)
        blocks.append((selected, canonical))
        receipts.append({"path": str(path), "file_sha256": sha(path),
                         "statistical_classes_ast_sha256": hashlib.sha256(canonical.encode()).hexdigest()})
    assert blocks[0][1] == blocks[1][1], "vCache and MVR statistical implementations differ"
    env = dict(np=np, sm=sm, expit=expit, norm=norm, LogisticRegression=LogisticRegression,
               time=time, random=random, Dict=Dict, List=List, Tuple=Tuple, Enum=Enum,
               EmbeddingMetadataObj=SimpleNamespace)
    exec(compile(ast.Module(body=blocks[0][0], type_ignores=[]), str(NATIVE_PATHS[0]), "exec"), env)
    return env["_Algorithm"], receipts


class ReplayMath:
    def __init__(self, Native):
        self.Native = Native
        self.algorithm = Native(.02)
        self.control = Native(.02)
        # Explicit extension already used by streaming-v2. Never use the
        # native absent-key fallback (n=48) for newly enabled n=2..5.
        for n in range(2, 6):
            self.algorithm.variance_map[n] = self.algorithm.variance_map[6]
            self.control.variance_map[n] = self.control.variance_map[6]
        self.z = norm.ppf(1 - self.algorithm.epsilon_grid)
        self.algorithm._get_t_primes = lambda t_hat, var_t: np.clip(t_hat+self.z*np.sqrt(var_t), 0., 1.)
        self.fit_cache = {}
        self.fit_calls = 0
        self.cache_hits = 0
        self.fit_seconds = 0.
        self.fit_iterations = 0
        self.fit_failures = 0
        self.fit_messages = []
        self.warning_counts = Counter()
        self.parity = []

    def fit(self, history):
        key = tuple(history)
        if key in self.fit_cache:
            self.cache_hits += 1
            return self.fit_cache[key]
        array = np.asarray(history, dtype=float)
        regression = self.algorithm.logistic_regression
        if hasattr(regression, "n_iter_"):
            del regression.n_iter_
        capture = io.StringIO()
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught, redirect_stdout(capture):
            warnings.simplefilter("always")
            result = self.algorithm._estimate_parameters(array[:, 0], array[:, 1])
        self.fit_seconds += time.perf_counter()-start
        self.fit_calls += 1
        self.fit_iterations += int(np.sum(getattr(regression, "n_iter_", [0])))
        self.warning_counts.update(type(w.message).__name__ for w in caught)
        if capture.getvalue() and len(self.fit_messages) < 20:
            self.fit_messages.append(capture.getvalue().strip())
        valid = result[0] != -1
        if valid:
            assert all(math.isfinite(x) for x in result) and result[2] >= 0, result
        else:
            self.fit_failures += 1
        self.fit_cache[key] = (tuple(float(x) for x in result), valid)
        return self.fit_cache[key]

    def probability(self, history, similarity):
        parameters, valid = self.fit(history)
        if not valid:
            return 0., None, parameters, False
        t_hat, gamma, variance = parameters
        metadata = SimpleNamespace(gamma=gamma)
        tau = float(self.algorithm._get_tau(var_t=variance, s=round(similarity, 3),
                                           t_hat=t_hat, metadata=metadata))
        assert math.isfinite(tau)
        return float(1-np.clip(tau, 0., 1.)), tau, parameters, True

    def check_parity(self, history, score, parameters, tau, series, seed, event):
        array = np.asarray(history, dtype=float)
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            original = self.control._estimate_parameters(array[:, 0], array[:, 1])
        assert np.allclose(original, parameters, rtol=1e-12, atol=1e-12), (original, parameters)
        if original[0] != -1:
            # Unmodified scalar scipy normal-quantile calculation (50 calls).
            original_tau = self.control._get_tau(var_t=original[2], s=round(score, 3),
                t_hat=original[0], metadata=SimpleNamespace(gamma=original[1]))
            assert original_tau == tau, (original_tau, tau)
        self.parity.append(dict(series=series, seed=seed, event=event,
            real_observations=len(history)-2, parameters_match=True, rounded_tau_match=True))


def metrics(frame, minimum):
    p = frame[f"p_m{minimum}"].to_numpy()
    y = frame.candidate_correct.to_numpy(bool)
    c, w, h, n = float(p[y].sum()), float(p[~y].sum()), float(p.sum()), len(frame)
    eligible = frame.has_candidate & (frame.real_observations >= minimum)
    return dict(real_observation_gate=minimum, total_observation_gate=minimum+2,
        requests=n, gate_eligible_requests=int(eligible.sum()), gate_eligible_fraction=ratio(eligible.sum(),n),
        expected_hits=h, expected_correct_hits=c, expected_wrong_hits=w,
        expected_hit_rate=ratio(h,n), expected_correct_hit_rate=ratio(c,n),
        expected_wrong_hits_per_request=ratio(w,n), wrong_share_of_expected_hits=ratio(w,h),
        correct_share_of_expected_hits=ratio(c,h),
        expected_hits_with_zero_real_feedback=float(p[frame.real_observations.eq(0)].sum()),
        expected_hits_with_lt4_real_feedback=float(p[frame.real_observations.lt(4)].sum()),
        expected_correct_hits_with_lt4_real_feedback=float(p[y & frame.real_observations.lt(4).to_numpy()].sum()),
        expected_wrong_hits_with_lt4_real_feedback=float(p[(~y) & frame.real_observations.lt(4).to_numpy()].sum()))


def replay_run(frame, engine, old_mvr):
    series = str(frame.series.iloc[0]); seed = int(frame.seed.iloc[0])
    histories, output, parity_counts = {}, [], Counter()
    rng = random.Random(seed)
    mismatches = []; tau_checks = 0
    for row in frame.itertuples(index=False):
        if row.event % 5000 == 0:
            print(json.dumps({"progress":series,"seed":seed,"event":int(row.event),
                              "unique_fits":engine.fit_calls,"memo_hits":engine.cache_hits}),flush=True)
        cid = row.candidate_entry_id
        has_candidate = cid is not None
        n = -1; p = 0.; tau = None; parameters = (None, None, None); valid = False
        if has_candidate:
            history = histories[cid]
            n = len(history)-2
            assert n == int(row.real_observations_before)
            assert math.isfinite(row.candidate_score)
            p, tau, parameters, valid = engine.probability(history, row.candidate_score)
            bucket = observation_bin(n)
            if parity_counts[bucket] < 6:
                engine.check_parity(history, row.candidate_score, parameters, tau, series, seed, int(row.event))
                parity_counts[bucket] += 1
            if n < 4:
                assert not row.hit
            elif series == "mvr_frozen":
                expected = old_mvr[(seed, int(row.event))]
                assert valid and tau == expected["tau"]
                assert np.allclose(parameters, [expected[k] for k in ("t_hat", "gamma", "var_t")], rtol=1e-12, atol=1e-12)
                assert n+2 == expected["observations"] and bool(row.hit) == expected["hit"]
                tau_checks += 1
                if (rng.uniform(0,1) > tau) != row.hit:
                    mismatches.append(int(row.event))
            if row.hit:
                assert valid and p > 0
            elif n >= 4 and valid:
                assert p < 1, "Recorded MISS outside the native probability support"
        result = dict(series=series, seed=seed, event=int(row.event), query_id=int(row.query_id),
            candidate_entry_id=cid, has_candidate=has_candidate, real_observations=n,
            observation_bin="no_candidate" if not has_candidate else observation_bin(n),
            candidate_correct=bool(row.candidate_correct), original_hit=bool(row.hit),
            original_admitted=bool(row.admitted), candidate_score=None if not has_candidate else row.candidate_score,
            fit_valid=valid, t_hat=parameters[0], gamma=parameters[1], var_t=parameters[2],
            raw_tau_if_gate_open=tau, p_if_gate_open=p)
        for minimum in M_VALUES:
            result[f"p_m{minimum}"] = p if has_candidate and n >= minimum else 0.
        output.append(result)
        # Deliberately retain the recorded history, regardless of alternative p.
        if has_candidate and not row.hit:
            engine.algorithm.add_observation_to_metadata(similarity_score=row.candidate_score,
                is_correct=bool(row.candidate_correct), metadata=SimpleNamespace(observations=history))
        if row.admitted:
            histories[str(row.query_id)] = [(0.,0),(1.,1)]
    assert not mismatches, (series,seed,mismatches[:10])
    result = pd.DataFrame(output)
    probabilities = result[[f"p_m{m}" for m in M_VALUES]].to_numpy()
    assert np.all(np.isfinite(probabilities)) and np.all((probabilities>=0)&(probabilities<=1))
    assert np.all(np.diff(probabilities,axis=1) <= 0)
    assert result.p_m4.sum() > 0
    validation = dict(series=series,seed=seed,requests=len(result),
        observation_counts_match_stage_a=True,original_miss_only_updates=True,
        nested_gate_probability_monotonicity=True,native_scalar_parity_cases=sum(parity_counts.values()),
        mvr_saved_default_tau_checks=tau_checks,
        historical_action_replay="exact seeded RNG match" if series=="mvr_frozen" else "unavailable: original vCache RNG state/seed was not recorded",
        mvr_action_mismatches=0 if series=="mvr_frozen" else None)
    return result, validation


def self_check(engine):
    anchors=[(0.,0),(1.,1)]
    initial=list(anchors)
    p,tau,pars,valid=engine.probability(anchors,.9)
    assert anchors==initial and valid
    assert engine.algorithm.variance_map[2] == engine.algorithm.variance_map[6]
    assert engine.algorithm.variance_map[2] != engine.algorithm.variance_map[48]
    assert p == 1-np.clip(tau,0,1)
    engine.check_parity(anchors,.9,pars,tau,"fixture",0,0)
    assert ratio(0,0) is None
    assert 1-np.clip(-19999.,0,1)==1 and 1-np.clip(1.,0,1)==0
    # A two-anchor entry is eligible only for m=0, never for the native m=4.
    assert [p if 0>=m else 0. for m in M_VALUES] == [p,0.,0.,0.,0.]


def plot_results(out, pooled, per_run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for column,(series,label) in enumerate(SERIES.items()):
        d=pooled[pooled.series==series].sort_values("real_observation_gate")
        for row,(metric,color,ylabel) in enumerate([
            ("expected_correct_hit_rate","#137c78","Expected correct HITs / requests"),
            ("expected_wrong_hits_per_request","#b45524","Expected wrong HITs / requests")]):
            ax=axes[row,column]
            for seed,g in per_run[per_run.series==series].groupby("seed"):
                ax.plot(g.real_observation_gate,g[metric],color=color,alpha=.25,lw=1)
            ax.plot(d.real_observation_gate,d[metric],color=color,marker="o",lw=2)
            ax.axvline(4,color="#666",ls="--",lw=1)
            ax.set_xticks(M_VALUES)
            ax.set(xlabel="Minimum real feedback (total observations = m + 2)",ylabel=ylabel,
                   ylim=(0,max(pooled[metric])*1.17),title=label if row==0 else None)
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="y",alpha=.2)
            for x,y in zip(d.real_observation_gate,d[metric]):
                ax.annotate(f"{y:.2%}",(x,y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
    fig.suptitle("Stage B: observation-gate sensitivity on fixed historical states\n"
                 "Three seeds per method; distinct populations. Low-count variance extension: v(n=2..5) = v(6).",fontsize=12)
    for suffix in ("png","pdf"):fig.savefig(out/f"gate_sensitivity.{suffix}",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for ax,(series,label) in zip(axes,SERIES.items()):
        d=pooled[pooled.series==series]
        ax.plot(d.expected_correct_hit_rate,d.expected_wrong_hits_per_request,"o-",color="#176a9c")
        for r in d.itertuples():
            ax.annotate(f"m={r.real_observation_gate}",(r.expected_correct_hit_rate,r.expected_wrong_hits_per_request),
                        xytext=(6,5),textcoords="offset points",fontsize=9)
        ax.axhline(.02,color="#a55",ls=":",label="2% all-request reference (not a proof)")
        ax.set(xlim=(0,max(pooled.expected_correct_hit_rate)*1.25),
               ylim=(0,max(.022,max(pooled.expected_wrong_hits_per_request)*1.18)),title=label,
               xlabel="Expected correct HITs / requests",ylabel="Expected wrong HITs / requests")
        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc="upper left")
    fig.suptitle("Local benefit-risk trade-off; not an online policy performance estimate",fontsize=12)
    for suffix in ("png","pdf"):fig.savefig(out/f"benefit_risk.{suffix}",dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--max-events",type=int,default=0,help="Diagnostic prefix per run; 0 uses full histories")
    args=parser.parse_args();out=args.out.resolve()
    if out.is_relative_to(ROOT/"results") or out.is_relative_to(STAGE_A):
        raise ValueError("Output must be separate from source experiments and Stage A")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():raise FileExistsError("Choose a fresh output directory")
    try:os.nice(10)
    except OSError:pass
    started=time.perf_counter();sources={}
    def register(path,expected=None):
        path=Path(path).resolve();digest=sha(path)
        if expected is not None:assert digest==expected,(path,"hash mismatch")
        sources[str(path)]={"sha256":digest,"bytes":path.stat().st_size}
        return path
    register(Path(__file__))
    hashes=json.loads(register(STAGE_A/"artifact_hashes.json").read_text())
    for name in ("events.parquet","summary.json","source_manifest.json"):
        register(STAGE_A/name,hashes[name])
    a=json.loads((STAGE_A/"summary.json").read_text());assert a["validation"]["passed"]
    source_a=json.loads((STAGE_A/"source_manifest.json").read_text())["files"]
    for name,metadata in source_a.items():
        if ("/attrsc_lmarena_track_b_global/vcache/seed_" in name or
            "/attrsc_lmarena_track_b_decontaminated_v1/mvr_cache/seed_" in name):
            register(name,metadata["sha256"])
    Native,native_receipts=load_native()
    for path in NATIVE_PATHS:register(path)
    for path in [ROOT/"baseline/vcache/vcache_wrapper.py",
                 ROOT/"scripts/eval_attrsc_lmarena_track_b_native.py",
                 ROOT/"scripts/eval_mvr_cache_attrsc_lmarena.py",
                 ROOT/"benchmarks/lmarena_stream/adapters/vcache.py"]:register(path)
    native_audit_path=register(ROOT/"results/mvr_cache/diagnosis-20261020/native-decision-replay.parquet")
    old=pd.read_parquet(native_audit_path)
    old_mvr={(int(r["seed"]),int(r["event"])):r for r in old.to_dict("records")}
    events=pd.read_parquet(STAGE_A/"events.parquet")
    skipped=[]
    for series,g in events.groupby("series"):
        if series not in SERIES:
            skipped.append(dict(series=series,requests=len(g),reason="candidate similarity was not recorded; native fixed-state replay is not identifiable"))
    events=events[events.series.isin(SERIES)]
    assert events[events.candidate_entry_id.notna()].candidate_score.notna().all()
    if args.max_events:events=events[events.event<=args.max_events]
    engine=ReplayMath(Native);self_check(engine)
    tables=[];validation=[];per_run=[]
    for series in SERIES:
        for seed in (42,43,44):
            frame=events[(events.series==series)&(events.seed==seed)].sort_values("event")
            assert frame.event.tolist()==list(range(1,len(frame)+1))
            r,v=replay_run(frame,engine,old_mvr)
            tables.append(r);validation.append(v)
            for minimum in M_VALUES:per_run.append(dict(series=series,seed=seed,**metrics(r,minimum)))
            print(json.dumps({"finished_run":series,"seed":seed,"requests":len(r),
                  "expected_default_hits":float(r.p_m4.sum()),"observed_hits":int(r.original_hit.sum()),
                  "unique_fits":engine.fit_calls,"elapsed_seconds":time.perf_counter()-started}),flush=True)
    replay=pd.concat(tables,ignore_index=True)
    pooled=[];marginals=[];observed=[]
    for series in SERIES:
        frame=replay[replay.series==series]
        reference=metrics(frame,4)
        for minimum in M_VALUES:
            m=metrics(frame,minimum)
            pooled.append(dict(series=series,seeds=3,**m))
            dh=m["expected_hits"]-reference["expected_hits"]
            dc=m["expected_correct_hits"]-reference["expected_correct_hits"]
            dw=m["expected_wrong_hits"]-reference["expected_wrong_hits"]
            marginals.append(dict(series=series,real_observation_gate=minimum,total_observation_gate=minimum+2,
                delta_expected_hits=dh,delta_expected_correct_hits=dc,delta_expected_wrong_hits=dw,
                delta_correct_hit_rate_pp=100*dc/len(frame),delta_wrong_hits_per_request_pp=100*dw/len(frame),
                correct_fraction_of_added_expected_hits=ratio(dc,dh) if dh>0 else None))
        observed.append(dict(series=series,requests=len(frame),observed_hits=int(frame.original_hit.sum()),
            observed_correct_hits=int((frame.original_hit&frame.candidate_correct).sum()),
            observed_wrong_hits=int((frame.original_hit&~frame.candidate_correct).sum()),
            expected_default_hits=reference["expected_hits"],expected_default_correct_hits=reference["expected_correct_hits"],
            expected_default_wrong_hits=reference["expected_wrong_hits"]))
    pooled=pd.DataFrame(pooled);per_run=pd.DataFrame(per_run);marginals=pd.DataFrame(marginals)
    strata=[]
    for (series,seed,b),g in replay.groupby(["series","seed","observation_bin"]):
        for minimum in M_VALUES:
            strata.append(dict(series=series,seed=int(seed),observation_bin=b,**metrics(g,minimum)))
    # Seed variation is descriptive; these are reorderings of one corpus, not IID datasets.
    seed_summary=per_run.groupby(["series","real_observation_gate"])[[
        "expected_hit_rate","expected_correct_hit_rate","expected_wrong_hits_per_request","wrong_share_of_expected_hits"
    ]].agg(["mean","std"])
    seed_summary.columns=["_".join(k) for k in seed_summary.columns]
    replay.to_parquet(out/"event_probabilities.parquet",index=False)
    pooled.to_csv(out/"pooled_metrics.csv",index=False)
    per_run.to_csv(out/"per_seed_metrics.csv",index=False)
    marginals.to_csv(out/"changes_from_default.csv",index=False)
    pd.DataFrame(strata).to_csv(out/"observation_strata.csv",index=False)
    pd.DataFrame(observed).to_csv(out/"observed_vs_default_expected.csv",index=False)
    seed_summary.reset_index().to_csv(out/"seed_mean_std.csv",index=False)
    pd.DataFrame(validation).to_csv(out/"default_validation.csv",index=False)
    pd.DataFrame(engine.parity).to_csv(out/"native_scalar_parity.csv",index=False)
    plot_results(out,pooled,per_run)
    for path,receipt in sources.items():assert sha(path)==receipt["sha256"],(path,"source changed")
    total_events=len(replay)
    if not args.max_events:
        assert total_events==183804
        assert sum(v["mvr_saved_default_tau_checks"] for v in validation)==15035
    notes=[
        "Fixed-state local sensitivity, not an online counterfactual rollout or an unbiased target-policy value estimate.",
        "At each event, history contains only the original trajectory's earlier acquired MISS labels. No current/future label enters its fit.",
        "Changing m does not change later recorded candidates, scores, insertions or observations. Policies would diverge online.",
        "Only the count prerequisite is varied, holding delta=.02, two anchors, native fit and native probability formula fixed.",
        "For total n=2..5, the perfect-separation variance is extended using v(6)=0.035445. Low-count adaptations have no claimed upstream guarantee.",
        "Expected counts sum per-event probabilities; wrong_share_of_expected_hits is ratio of expected counts, not expectation of a random ratio.",
        "vCache historical RNG state was not recorded: no exact historical HIT/MISS replay is claimed. Native math is checked against unmodified scalar functions.",
        "MVR native default tau/parameters are checked against all eligible saved native-replay rows; seeded actions must match every nonempty request.",
        "vCache and MVR histories use distinct populations/encoders. This diagnoses each method; it is not a head-to-head ranking.",
        "Correctness retains the answer-cosine proxy checked in Stage A, not independent human judgment.",
        "The 42,580-query streaming-v2 vCache run lacks recorded candidate scores and is excluded instead of silently substituting new scores.",
        "No newly inferred query/answer embeddings, LLM calls, GPU jobs, MVR training or fresh cache runs.",
    ]
    result=dict(stage="B",mode="pilot_prefix" if args.max_events else "complete_fixed_history_replay",
        created_at=datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(),analysis_wall_seconds=time.perf_counter()-started,
        complete_runs=0 if args.max_events else 6,prefix_limit=args.max_events or None,
        events=total_events,settings_per_method=len(M_VALUES),real_observation_gates=list(M_VALUES),delta=.02,
        synthetic_anchors=2,low_n_variance=engine.algorithm.variance_map[6],
        probability_definition="p=1-clip(native rounded tau,0,1) if a candidate exists, fit succeeds and n_real >= m; else 0",
        pooled_metrics=pooled.to_dict("records"),changes_from_default=marginals.to_dict("records"),
        observed_default=observed,excluded=skipped,limitations=notes,native_source_receipts=native_receipts,
        computation=dict(fit_calls=engine.fit_calls,fit_cache_hits=engine.cache_hits,fit_seconds=engine.fit_seconds,
            optimizer_iterations=engine.fit_iterations,failed_unique_fits=engine.fit_failures,
            warnings=dict(engine.warning_counts),sample_fit_messages=engine.fit_messages),
        validation=dict(passed=True,self_check=True,statistical_class_ast_identical=True,
            scalar_parity_cases=len(engine.parity),runs=validation,source_hashes_unchanged=True),
        new_llm_calls=0,new_gpu_jobs=0,online_rollouts=0)
    write_json(out/"summary.json",result)
    write_json(out/"source_manifest.json",sources)
    write_json(out/"environment.json",dict(python=sys.executable,python_version=sys.version,
        packages={p:version(p) for p in ("numpy","pandas","pyarrow","scipy","scikit-learn","statsmodels","matplotlib")},
        command=[sys.executable,str(Path(__file__).resolve()),"--out","/tmp/observation-gate-stage-b-rerun"],
        environment={"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}))
    lines=["步骤 B：门槛敏感性回放",f"完成时间：{result['created_at']}",
        f"范围：{'前缀预检' if args.max_events else '6 个完整历史流'}，共 {total_events:,} 个请求。",
        f"运行耗时：{result['analysis_wall_seconds']:.2f} 秒。",
        "固定原历史状态、候选、分数及反馈；只改变真实反馈门槛 m。总观测门槛=m+2。",
        "下面为概率加权的局部预期比例，不是重新运行缓存得到的命中率。", ""]
    for series in SERIES:
        lines.extend([SERIES[series],"m / 总观测数 | 预期 HIT/请求 | 预期正确 HIT/请求 | 预期错误 HIT/请求 | 错误占预期 HIT"])
        for r in pooled[pooled.series==series].itertuples():
            lines.append(f"{r.real_observation_gate} / {r.total_observation_gate} | {r.expected_hit_rate:.3%} | {r.expected_correct_hit_rate:.3%} | {r.expected_wrong_hits_per_request:.3%} | {r.wrong_share_of_expected_hits:.2%}")
        change=marginals[(marginals.series==series)&(marginals.real_observation_gate==2)].iloc[0]
        lines.extend([f"默认 m=4 改为 m=2：正确 HIT/请求 +{change.delta_correct_hit_rate_pp:.3f} 个百分点，错误 HIT/请求 +{change.delta_wrong_hits_per_request_pp:.3f} 个百分点。",
                      f"新增预期命中的正确比例：{change.correct_fraction_of_added_expected_hits:.2%}。",""])
    lines.extend(["验证与解释边界："]+notes+["", "复现（使用新目录）：",
        f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 {sys.executable} {Path(__file__).resolve()} --out /tmp/observation-gate-stage-b-rerun"])
    (out/"report.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps({"complete":True,"mode":result['mode'],"events":total_events,
                      "seconds":result["analysis_wall_seconds"],"out":str(out)}),flush=True)


if __name__=="__main__":main()

