#!/usr/bin/env python3
"""Time-budgeted numerical study of sample complexity in portfolio optimization.

Compare regularized sample-average approximations (RSAA) using three norm
exponents and Gaussian or Student-t(6) returns. The default study uses 20
replications at dimensions 100 and 1000, and one illustrative replication at
dimension 5000. Compatible checkpoints may be reused if available.

The time budget limits new computation and reserves time for partial reports.
Incomplete runs can be resumed using the same experiment settings.
"""
import os
import time as _budget_clock
_BUDGET_STARTED = _budget_clock.monotonic()
import tempfile
THREADS = int(os.environ.get("PORTFOLIO_THREADS", "4"))
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = str(THREADS)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "theorem34_matplotlib"))

import argparse
import csv
from fractions import Fraction
import gc
import hashlib
import json
from pathlib import Path
import time
import warnings
import numpy as np
from scipy.linalg import solve
from scipy.linalg.blas import dsyrk, dsyr
from scipy.signal import lfilter
import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VERSION = "reference_recovery_three_norms_budget_v1"
Q_VALUES = [1.01, 1.5, 2.0]
LAWS = ["gaussian", "student_t6"]


def say(message):
    print(message, flush=True)


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def atomic_npz(path, **values):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **values)
    temporary.replace(path)


def norm(x, q):
    a = np.abs(x)
    largest = float(a.max(initial=0.0))
    return 0.0 if largest == 0 else largest * float(np.sum((a / largest) ** q)) ** (1 / q)


def radius(d, q):
    # Convex V_q reaches its maximum on a simplex vertex.
    return 0.5 * ((1 - 1 / d) ** q + (d - 1) / d**q) ** (2 / q)


def population(d, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 104729]))
    mu = rng.permutation(np.linspace(0.04, 0.12, d))
    i = np.arange(d)
    covariance = 0.04 * 0.30 ** np.abs(i[:, None] - i[None, :])
    return mu, covariance


def cost(w, mu, covariance, gamma):
    return float(-mu @ w + gamma / 2 * w @ covariance @ w)


def qp(H, b, tolerance, initial=None):
    """Simplex active-set quadratic solver; sparse initial working set."""
    d = len(b)
    if initial is None:
        w = np.zeros(d)
        w[int(np.argmin(b + 0.5 * np.diag(H)))] = 1
    else:
        w = np.maximum(initial, 0).copy()
        w /= w.sum()
    active = list(np.flatnonzero(w > 0))
    for iteration in range(100 * d + 100):
        ix = np.asarray(active)
        A = H[np.ix_(ix, ix)]
        uv = solve(A, np.column_stack((-b[ix], np.ones(len(ix)))), assume_a="pos", check_finite=False)
        u, v = uv[:, 0], uv[:, 1]
        z = u + ((1 - u.sum()) / v.sum()) * v
        if z.min() < -1e-13:
            direction = z - w[ix]
            negative = direction < 0
            step = min(1.0, float(np.min(-w[ix][negative] / direction[negative])))
            w[ix] += step * direction
            w[np.abs(w) < 1e-14] = 0
            active = [j for j in active if w[j] > 0]
            continue
        w[:] = 0
        w[ix] = np.maximum(z, 0)
        w /= w.sum()
        gradient = H @ w + b
        gap = max(0.0, float(w @ gradient - gradient.min()))
        guard = 512 * np.finfo(float).eps * d * max(1.0, float(np.max(np.abs(gradient))))
        if gap + guard <= tolerance:
            return dict(weights=w, certificate=gap + guard, solver="active_set_QP", iterations=iteration + 1)
        j = int(np.argmin(gradient))
        if j in active:
            raise RuntimeError(f"QP numerical stall: certificate={gap+guard:g}")
        active.append(j)
    raise RuntimeError("QP exhausted its iteration budget; checkpoints retained.")


def evaluate_certificate(w, H, mean, q, lam, duals):
    d = len(w)
    shift = w - 1 / d
    r = norm(shift, q)
    primal = float(-mean @ w + 0.5 * w @ H @ w + 0.5 * lam * r*r)
    exact_gradient = np.zeros(d) if r == 0 else lam * r * np.sign(shift) * (np.abs(shift) / r) ** (q - 1)
    candidates = [np.zeros(d), exact_gradient] + duals
    lower = -np.inf
    Hw = H @ w
    for s in candidates:
        if s is None or np.shape(s) != (d,) or not np.isfinite(s).all():
            continue
        dual_norm = norm(s, q / (q - 1))
        bound = float(np.min(Hw - mean + s) - 0.5 * w @ Hw - np.mean(s) - dual_norm**2 / (2 * lam))
        lower = max(lower, bound)
    guard = 512 * np.finfo(float).eps * d * max(1.0, abs(primal), abs(lower), float(np.max(np.abs(mean))))
    if lower > primal + guard:
        raise RuntimeError("Numerical lower bound exceeds the primal objective.")
    return max(0.0, primal - lower) + guard, primal, lower - guard


def solve_rsaa(H, mean, q, lam, tolerance, initial=None):
    d = len(mean)
    if q == 2:
        shifted = H.copy()
        shifted.flat[::d + 1] += lam
        result = qp(shifted, -mean - lam / d, tolerance, initial)
        result["objective"] = float(-mean @ result["weights"] + 0.5 * result["weights"] @ H @ result["weights"]
                                    + 0.5 * lam * norm(result["weights"] - 1/d, q)**2)
        return result
    attempts = []
    # Both models represent the requested q exactly, without smoothing it.
    for model in ("native_power", "exact_rational_soc"):
        w, shift = cp.Variable(d), cp.Variable(d)
        equality = w - 1 / d == shift
        constraints = [w >= 0, cp.sum(w) == 1, equality]
        if model == "native_power":
            r, t = cp.Variable(nonneg=True), cp.Variable(d, nonneg=True)
            constraints += [cp.sum(t) <= r, cp.PowCone3D(cp.multiply(np.ones(d), r), t, shift,
                                                        np.full(d, 1 - 1/q))]
            penalty = 0.5 * lam * cp.square(r)
        else:
            requested = Fraction(str(q))
            pnorm = cp.pnorm(shift, p=requested, max_denom=max(1024, requested.numerator, requested.denominator))
            if Fraction(pnorm.p) != requested:
                raise RuntimeError("CVXPY changed the requested norm exponent.")
            penalty = 0.5 * lam * cp.square(pnorm)
        problem = cp.Problem(cp.Minimize(-mean @ w + 0.5 * cp.quad_form(w, cp.psd_wrap(H)) + penalty), constraints)
        profiles = [(1e-9, {}), (1e-11, {"static_regularization_constant": 1e-10}),
                    (1e-12, {"static_regularization_enable": False})]
        for requested, options in profiles:
            try:
                problem.solve(solver="CLARABEL", max_iter=500, warm_start=False,
                              tol_gap_abs=requested, tol_gap_rel=requested, tol_feas=requested,
                              verbose=False, **options)
                if w.value is None or problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                    attempts.append(f"{model}: {problem.status}")
                    continue
                raw = np.asarray(w.value).ravel()
                if not np.isfinite(raw).all() or raw.min() < -1e-5 or abs(raw.sum()-1) > 1e-5:
                    attempts.append(f"{model}: infeasible solver point")
                    continue
                weights = np.maximum(raw, 0)
                weights /= weights.sum()
                duals = []
                if equality.dual_value is not None:
                    s = np.asarray(equality.dual_value).ravel()
                    duals = [s, -s]
                certificate, objective, lower = evaluate_certificate(weights, H, mean, q, lam, duals)
                if certificate <= tolerance:
                    return dict(weights=weights, certificate=certificate, objective=objective,
                                lower_bound=lower, solver="CLARABEL_" + model,
                                iterations=int(problem.solver_stats.num_iters or 0))
                attempts.append(f"{model}: certificate={certificate:g}")
            except (cp.error.SolverError, RuntimeError, FloatingPointError) as error:
                attempts.append(f"{model}: {error}")
        say(f"q={q}: retrying with equivalent norm representation; completed checkpoints retained.")
    raise RuntimeError(f"q={q} missed the unchanged {tolerance:g} target: " + "; ".join(attempts))


def new_state(d, law, rep, seed):
    # Separate innovation and radial streams permit checkpoints between chunks.
    index = LAWS.index(law)
    normal = np.random.default_rng(np.random.SeedSequence([seed, 2027, d, index, rep, 0]))
    radial = np.random.default_rng(np.random.SeedSequence([seed, 2027, d, index, rep, 1]))
    return dict(n=0, mean=np.zeros(d), M2=np.zeros((d,d), order="F"), normal=normal, radial=radial)


def save_state(path, state):
    atomic_npz(path, n=np.array(state["n"]), mean=state["mean"], M2=state["M2"],
               normal=np.array(json.dumps(state["normal"].bit_generator.state)),
               radial=np.array(json.dumps(state["radial"].bit_generator.state)))


def load_state(path, d, law, rep, seed):
    state = new_state(d, law, rep, seed)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            state.update(n=int(z["n"]), mean=z["mean"].copy(), M2=np.array(z["M2"], order="F"))
            state["normal"].bit_generator.state = json.loads(str(z["normal"].item()))
            state["radial"].bit_generator.state = json.loads(str(z["radial"].item()))
    return state


def accumulate(state, target, mu, law, cfg, path):
    last_save = last_message = time.perf_counter()
    while state["n"] < target:
        m = min(cfg["chunk_size"], target - state["n"])
        x = state["normal"].standard_normal((m, len(mu)))
        # Spatial AR(1), stationary at its first coordinate: O(N*d), rather
        # than multiplying each row by a dense population Cholesky factor.
        x[:, 0] /= np.sqrt(1 - 0.30**2)
        x = lfilter([np.sqrt(1-0.30**2)], [1, -0.30], x, axis=1)
        if law == "student_t6":
            x *= np.sqrt(4 / state["radial"].chisquare(6, m))[:, None]
        x *= 0.20 / np.sqrt(252)
        x += mu / 252
        mean = x.mean(axis=0)
        x -= mean
        # Only the lower covariance triangle is accumulated. No covariance
        # approximation: these are the exact ordinary empirical moments.
        state["M2"] = dsyrk(1.0, x.T, beta=1.0, c=state["M2"], lower=1, overwrite_c=1)
        difference = mean - state["mean"]
        total = state["n"] + m
        state["M2"] = dsyr(state["n"] * m / total, difference,
                           a=state["M2"], lower=1, overwrite_a=1)
        state["mean"] += difference * (m / total)
        state["n"] = total
        now = time.perf_counter()
        if now - last_message >= 30:
            say(f"  moments: {total:,}/{target:,} observations accumulated")
            last_message = now
        if now - last_save >= 120:
            save_state(path, state)
            last_save = now
    save_state(path, state)


def load_rows(out):
    rows = []
    for file in sorted((out / "fits").glob("*.npz")):
        with np.load(file, allow_pickle=False) as z:
            rows.append(json.loads(str(z["metadata"].item())))
    return rows


def write_reports(out, dimensions, rows=None):
    if rows is None:
        rows = load_rows(out)
    if not rows:
        return []
    for filename, data in [("raw_results.csv", rows)]:
        with (out / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
    groups = {}
    for row in rows:
        key = (row["dimension"], row["distribution"], row["N"], row["q"])
        groups.setdefault(key, []).append(row)
    summary = []
    for key, values in sorted(groups.items()):
        d, law, n, q = key
        first = values[0]
        average = float(np.mean([v["population_cost"] for v in values]))
        summary.append(dict(dimension=d, distribution=law, N=n, q=q, replications=len(values),
                            mean_population_cost=average, F0=first["F0"], Fstar=first["Fstar"], G0=first["G0"],
                            mean_gap=average-first["Fstar"], improvement_over_EW=first["F0"]-average,
                            recovered_fraction=(first["F0"]-average)/first["G0"],
                            epsilon=first["epsilon"], lambda0=first["lambda0"],
                            max_certificate=max(v["certificate"] for v in values)))
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    return summary


def figures(summary, dimensions, out):
    colors, styles = ["#176b96", "#bb5833", "#348054"], ["o-", "s--", "^-"]
    for gap in [False, True]:
        fig, axes = plt.subplots(len(dimensions), 2, figsize=(11, 3.4*len(dimensions)),
                                 squeeze=False, constrained_layout=True)
        for i, d in enumerate(dimensions):
            for j, law in enumerate(LAWS):
                ax = axes[i,j]
                group = [r for r in summary if r["dimension"] == d and r["distribution"] == law]
                if not group:
                    ax.set_visible(False); continue
                offset = group[0]["Fstar"] if gap else 0
                for q, color, style in zip(Q_VALUES, colors, styles):
                    curve = sorted([r for r in group if r["q"] == q], key=lambda r:r["N"])
                    ax.plot([r["N"] for r in curve], [r["mean_population_cost"]-offset for r in curve],
                            style, color=color, lw=1.5, ms=3.5, label=f"RSAA (q={q:g})")
                ax.axhline(group[0]["F0"]-offset, color="#b88711", ls=":", lw=1.8,
                           label=r"$G_0$ (equal-weight gap)" if gap else r"$F(w_0)$ (equal weighting)")
                ax.axhline(group[0]["Fstar"]-offset, color="#222222", lw=1.4,
                           label="Population optimum (zero gap)" if gap else r"$F(w^*)$ (population optimum)")
                ax.set(xscale="log", xlabel="Number of training observations N",
                       ylabel="Population optimality gap" if gap else "Population mean-variance cost",
                       title=f"{'Gaussian' if law=='gaussian' else 'Student-t (6)'}; d={d}"
                       + ('; single replication' if d==5000 and all(r['replications']==1 for r in group) else ''))
                ax.grid(alpha=.18)
        for ax in axes.flat:
            handles, labels = ax.get_legend_handles_labels()
            if handles: break
        fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
        name = "population_gap_vs_N" if gap else "population_cost_vs_N"
        for extension in ["png", "pdf"]:
            fig.savefig(out / f"{name}.{extension}", dpi=180)
        plt.close(fig)



import shutil
import re

FAST_GRIDS = {
    100: [20,50,100,200,500,1000,2000,5000,10000,50000,100000,500000,1000000],
    1000: [20,50,100,200,500,1000,2000,5000,10000,50000,100000,500000,1000000],
    5000: [20,2000,50000],
}
LEGACY_GRID = [20,50,100,200,500,1000,2000,5000,10000,50000,100000,500000,1000000]
LEGACY_VERSION = "reference_recovery_three_norms_v1"
FIT_PATTERN = re.compile(r"(gaussian|student_t6)_d(\d+)_rep(\d+)_N(\d+)_q([\d.]+)\.npz$")


def fast_population_mean(d, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed,104729]))
    return rng.permutation(np.linspace(.04,.12,d))


def fast_population_product(w):
    return .04*(lfilter([1.],[1.,-.30],w) + lfilter([1.],[1.,-.30],w[::-1])[::-1] - w)


def fast_cost(w, mu, gamma):
    return float(-mu@w + gamma/2*w@fast_population_product(w))


def fits_path(out, law, d, rep, n, q):
    return out/"fits"/f"{law}_d{d}_rep{rep+1:03}_N{n}_q{q:g}.npz"


def sources_for(args, out, cfg):
    roots = list(args.reuse_from or [])
    if args.reuse_from is None:
        for base in [Path(__file__).resolve().parent, Path.cwd()]:
            for folder in ["results_theorem34_full","results_theorem34_fast","results_theorem34_30min","results_theorem34_budget"]:
                roots.append(base/folder)
    paths = set()
    for root in roots:
        root=Path(root).expanduser().resolve()
        if (root/'configuration.json').is_file(): paths.add(root)
        if root.is_dir():
            paths.update(p.parent for p in root.glob('*/configuration.json'))
    compatible, excluded = [], []
    fields=['seed','epsilon_at_reference','reference_N','risk_aversion','chunk_size']
    for path in sorted(paths):
        if path==out: continue
        try:
            old=json.loads((path/'configuration.json').read_text())
            if old.get('version') not in [LEGACY_VERSION,'reference_recovery_three_norms_fast_v1',VERSION]:
                raise ValueError('unrecognized generator/objective version')
            if old.get('q_values')!=Q_VALUES or old.get('distributions')!=LAWS:
                raise ValueError('different norms or return distributions')
            for field in fields:
                if old.get(field)!=cfg[field]: raise ValueError('different '+field)
            compatible.append((path,old))
        except (OSError,ValueError,KeyError) as error:
            excluded.append(dict(path=str(path),reason=str(error)))
    return compatible,excluded


def checked_reference(path,d,cfg):
    with np.load(path,allow_pickle=False) as z:
        w=z['weights'].copy()
        if 'population_mean' in z and not np.array_equal(z['population_mean'],fast_population_mean(d,cfg['seed'])):
            raise ValueError('reference mean mismatch')
    if w.shape!=(d,) or not np.isfinite(w).all() or w.min()<-1e-12 or abs(w.sum()-1)>1e-10:
        raise ValueError('reference feasibility mismatch')
    mu=fast_population_mean(d,cfg['seed'])
    gradient=cfg['risk_aversion']*fast_population_product(w)-mu
    gap=max(0.,float(w@gradient-gradient.min()))
    guard=512*np.finfo(float).eps*d*max(1.,float(np.max(np.abs(gradient))))
    if gap+guard>cfg['reference_tolerance']: raise ValueError('reference objective certificate failed')
    return fast_cost(w,mu,cfg['risk_aversion']),gap+guard


def checked_fit(path,key,cfg,ref):
    law,d,rep,n,q=key
    with np.load(path,allow_pickle=False) as z:
        w=z['weights'].copy(); row=json.loads(str(z['metadata'].item()))
    actual=(row['distribution'],row['dimension'],row['replication']-1,row['N'],row['q'])
    if actual!=key: raise ValueError('filename/metadata mismatch')
    if w.shape!=(d,) or not np.isfinite(w).all() or w.min()<-1e-12 or abs(w.sum()-1)>1e-10:
        raise ValueError('portfolio feasibility mismatch')
    if not np.isfinite(row['certificate']) or not 0<=row['certificate']<=cfg['solver_tolerance']:
        raise ValueError('stored original objective-error certificate is insufficient')
    R=radius(d,q); epsilon=min(1.,cfg['epsilon_at_reference']*np.sqrt(cfg['reference_N']/n))
    mu=fast_population_mean(d,cfg['seed']); F0=fast_cost(np.full(d,1/d),mu,cfg['risk_aversion'])
    expected=dict(R_V=R,epsilon=epsilon,lambda0=epsilon/(2*R),F0=F0,Fstar=ref,
                  G0=F0-ref,population_cost=fast_cost(w,mu,cfg['risk_aversion']))
    for field,value in expected.items():
        tolerance=max(2e-11,cfg['reference_tolerance']) if field in ['Fstar','G0'] else 2e-11
        if not np.isfinite(row[field]) or abs(row[field]-value)>tolerance:
            raise ValueError('different '+field)
    return row


def import_completed(out,cfg,sources):
    audit=dict(imported_fits=0,already_present=0,rejected=[],sources={},references=[])
    # Independently recheck numerical population references before using them.
    references={}
    for d in cfg['dimensions']:
        destination=out/'references'/f'd{d}.npz'
        if destination.exists():
            references[d]=checked_reference(destination,d,cfg)[0]; continue
        for source,old in sources:
            candidate=source/'references'/f'd{d}.npz'
            if not candidate.exists(): continue
            try:
                value,certificate=checked_reference(candidate,d,cfg)
                shutil.copy2(candidate,destination); references[d]=value
                audit['references'].append(dict(dimension=d,source=str(candidate),certificate=certificate))
                break
            except (OSError,ValueError,KeyError) as error:
                audit['rejected'].append(dict(path=str(candidate),reason=str(error)))
    for source,old in sources:
        count=0
        for candidate in sorted((source/'fits').glob('*.npz')):
            match=FIT_PATTERN.fullmatch(candidate.name)
            if not match: continue
            law,ds,reps,ns,qs=match.groups(); d,rep,n,q=int(ds),int(reps)-1,int(ns),float(qs)
            if d not in cfg['dimensions'] or n not in cfg['sample_sizes_by_dimension'][str(d)] or rep>=cfg['replications_by_dimension'][str(d)]:
                continue
            if rep<0 or law not in LAWS or q not in Q_VALUES or d not in references: continue
            destination=fits_path(out,law,d,rep,n,q)
            if destination.exists(): audit['already_present']+=1; continue
            try:
                checked_fit(candidate,(law,d,rep,n,q),cfg,references[d])
                temporary=destination.with_suffix('.importing')
                shutil.copy2(candidate,temporary); temporary.replace(destination)
                count+=1
            except (OSError,ValueError,KeyError) as error:
                audit['rejected'].append(dict(path=str(candidate),reason=str(error)))
        audit['sources'][str(source)]=count
        audit['imported_fits']+=count
        say(f"Imported {count} compatible completed fits from {source}")
    return audit


def best_state(own_path,sources,d,law,rep,target,cfg,audit):
    best_count=-1; best=None
    candidates=[own_path]+[p/'working'/own_path.name for p,old in sources]
    for path in candidates:
        if not path.exists(): continue
        try:
            with np.load(path,allow_pickle=False) as z: n=int(z['n'])
            if 0<=n<=target and n>best_count: best_count,best=n,path
        except (OSError,ValueError,KeyError): continue
    if best is None: return new_state(d,law,rep,cfg['seed'])
    state=load_state(best,d,law,rep,cfg['seed'])
    # Source files are atomically replaced, but the old run might still have
    # advanced between discovery and reading. Never use a future sample here.
    if state['n']>target: return new_state(d,law,rep,cfg['seed'])
    if state['mean'].shape!=(d,) or state['M2'].shape!=(d,d) or not np.isfinite(state['mean']).all() or not np.isfinite(state['M2']).all():
        raise RuntimeError('Invalid covariance checkpoint: '+str(best))
    if best!=own_path:
        save_state(own_path,state)
        audit.append(dict(source=str(best),dimension=d,distribution=law,replication=rep+1,N=state['n']))
        say(f"Reused covariance/RNG checkpoint at N={state['n']:,} for {law}, d={d}, rep={rep+1}")
    return state


def advance_preserving_boundaries(state,target,mu,law,cfg,path):
    # Preserve the earlier runner's intermediate merge boundaries even where
    # its corresponding portfolios are no longer requested in the fast grid.
    stops=[n for n in LEGACY_GRID if state['n']<n<target]+[target]
    for stop in stops: accumulate(state,stop,mu,law,cfg,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimensions',nargs='+',type=int,default=[100,1000,5000])
    parser.add_argument('--replications',type=int,default=20)
    parser.add_argument('--high-dimensional-replications',type=int,default=1)
    parser.add_argument('--time-limit-minutes',type=float,default=30.)
    parser.add_argument('--sample-sizes',nargs='+',type=int,default=None,help='Optional common override for testing.')
    parser.add_argument('--epsilon-at-reference',type=float,default=.02)
    parser.add_argument('--reference-N',type=int,default=1000)
    parser.add_argument('--risk-aversion',type=float,default=5.)
    parser.add_argument('--chunk-size',type=int,default=1024)
    parser.add_argument('--seed',type=int,default=340034)
    parser.add_argument('--solver-tolerance',type=float,default=1e-7)
    parser.add_argument('--reference-tolerance',type=float,default=1e-9)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results_theorem34_budget')
    parser.add_argument('--reuse-from',nargs='+',type=Path,default=None,help='Optional old output folder; otherwise found automatically.')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--prepare-only',action='store_true',help='Import checked results and write partial plots, without any new fitting.')
    args=parser.parse_args()
    if min(args.dimensions)<2 or args.replications<1 or args.high_dimensional_replications<1: parser.error('Use d>=2 and replications>=1.')
    if min(args.epsilon_at_reference,args.reference_N,args.risk_aversion,args.chunk_size,args.solver_tolerance,args.reference_tolerance,args.time_limit_minutes)<=0:
        parser.error('All numerical scales and tolerances must be positive.')
    grid={}
    for d in sorted(set(args.dimensions)):
        if args.sample_sizes is None and d not in FAST_GRIDS: parser.error('Use --sample-sizes for custom dimensions.')
        grid[str(d)]=sorted(set(args.sample_sizes if args.sample_sizes is not None else FAST_GRIDS[d]))
    if min(min(v) for v in grid.values())<2: parser.error('Use N>=2.')
    cfg={k:v for k,v in vars(args).items() if k not in ['output','reuse_from','dry_run','prepare_only','sample_sizes']}
    cfg.update(dimensions=sorted(set(args.dimensions)),sample_sizes_by_dimension=grid,
               q_values=Q_VALUES,distributions=LAWS,version=VERSION,generation_boundaries=LEGACY_GRID)
    cfg['replications_by_dimension']={str(d):(args.high_dimensional_replications if d==5000 else args.replications) for d in cfg['dimensions']}
    cfg.pop('time_limit_minutes',None)
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
    out=args.output.expanduser().resolve()/key
    total=sum(len(v)*cfg['replications_by_dimension'][d] for d,v in grid.items())*len(LAWS)*len(Q_VALUES)
    sources,excluded=sources_for(args,out,cfg)
    say(json.dumps(dict(configuration=cfg,total_planned_fits=total,output=str(out),
                        compatible_previous_runs=[str(p) for p,c in sources],excluded_sources=excluded),indent=2))
    handoff=os.environ.get('THEOREM34_BUDGET_HANDOFF')
    if handoff: atomic_json(Path(handoff),dict(output=str(out),configuration=cfg,total=total))
    if args.dry_run: return
    if 'CLARABEL' not in cp.installed_solvers(): raise RuntimeError('This script requires numpy scipy matplotlib cvxpy clarabel.')
    for name in ['fits','references','working']: (out/name).mkdir(parents=True,exist_ok=True)
    atomic_json(out/'configuration.json',cfg)
    reuse=import_completed(out,cfg,sources)
    reuse.update(excluded_sources=excluded,moment_states=[])
    reuse['validation']='Recognized original generator and parameters; feasibility; original stored empirical certificate; recalculated population objective, reference, radius, epsilon and lambda. Original empirical solves are not rerun.'
    atomic_json(out/'reuse_manifest.json',reuse)
    rows=load_rows(out)
    own_references={}
    for d in cfg['dimensions']:
        ref_path=out/'references'/f'd{d}.npz'
        if ref_path.exists(): own_references[d]=checked_reference(ref_path,d,cfg)[0]
    for path in (out/'fits').glob('*.npz'):
        m=FIT_PATTERN.fullmatch(path.name)
        if not m: raise RuntimeError('Unrecognized checkpoint in output folder: '+str(path))
        law,ds,rs,ns,qs=m.groups();d=int(ds)
        checked_fit(path,(law,d,int(rs)-1,int(ns),float(qs)),cfg,own_references[d])
    summary=write_reports(out,cfg['dimensions'],rows)
    if summary: figures(summary,cfg['dimensions'],out)
    say(f"FAST PLAN: {len(rows)} completed fits available; {total-len(rows)} new fits remain.")
    available_at_start=len(rows)
    if args.prepare_only:
        say(f"Preparation complete; no new fits performed. {out}"); return
    start=time.perf_counter()
    try:
        for d in cfg['dimensions']:
            sizes=grid[str(d)]
            if all(fits_path(out,law,d,rep,n,q).exists() for law in LAWS for rep in range(cfg['replications_by_dimension'][str(d)]) for n in sizes for q in Q_VALUES):
                say(f"d={d}: all requested results reused; no sampling or fitting."); continue
            mu,covariance=population(d,args.seed); w0=np.full(d,1/d)
            F0=fast_cost(w0,mu,args.risk_aversion)
            ref_path=out/'references'/f'd{d}.npz'
            if not ref_path.exists():
                reference=qp(args.risk_aversion*covariance,-mu,args.reference_tolerance)
                atomic_npz(ref_path,**reference,population_mean=mu)
            Fstar=checked_reference(ref_path,d,cfg)[0]; G0=F0-Fstar
            if G0<=100*args.reference_tolerance: raise RuntimeError('Unresolved population improvement.')
            for law in LAWS:
                for rep in range(cfg['replications_by_dimension'][str(d)]):
                    needed=[n for n in sizes if any(not fits_path(out,law,d,rep,n,q).exists() for q in Q_VALUES)]
                    if not needed:
                        say(f"Reused all {law}, d={d}, rep={rep+1}/{cfg['replications_by_dimension'][str(d)]}"); continue
                    state_path=out/'working'/f'{law}_d{d}_rep{rep+1:03}.npz'
                    state=best_state(state_path,sources,d,law,rep,needed[0],cfg,reuse['moment_states'])
                    atomic_json(out/'reuse_manifest.json',reuse)
                    for n in needed:
                        t0=time.perf_counter()
                        # A later saved old state can avoid regenerating a
                        # large prefix after filling an earlier new grid point.
                        if state['n']<n:
                            for source,old in sources:
                                candidate=source/'working'/state_path.name
                                if not candidate.exists(): continue
                                with np.load(candidate,allow_pickle=False) as z: count=int(z['n'])
                                if state['n']<count<=n:
                                    save_state(state_path,state)
                                    del state
                                    state=best_state(state_path,sources,d,law,rep,n,cfg,reuse['moment_states'])
                                    break
                        advance_preserving_boundaries(state,n,mu,law,cfg,state_path)
                        lower=np.tril(state['M2']); C=lower+lower.T; C.flat[::d+1]*=.5; C*=252/n
                        del lower
                        H=args.risk_aversion*C; sample_mean=252*state['mean']
                        epsilon=min(1.,args.epsilon_at_reference*np.sqrt(args.reference_N/n))
                        for q in Q_VALUES:
                            path=fits_path(out,law,d,rep,n,q)
                            if path.exists(): continue
                            R=radius(d,q); lam=epsilon/(2*R); ts=time.perf_counter()
                            fit=solve_rsaa(H,sample_mean,q,lam,args.solver_tolerance); w=fit.pop('weights')
                            if not np.isfinite(w).all() or w.min()<-1e-12 or abs(w.sum()-1)>1e-10:
                                raise RuntimeError('Infeasible portfolio.')
                            value=fast_cost(w,mu,args.risk_aversion)
                            if value<Fstar-args.reference_tolerance: raise RuntimeError('Portfolio below numerical reference.')
                            row=dict(dimension=d,distribution=law,replication=rep+1,N=n,q=q,population_cost=value,
                                     F0=F0,Fstar=Fstar,G0=G0,epsilon=epsilon,lambda0=lam,R_V=R,
                                     certificate=fit['certificate'],solver=fit['solver'],iterations=fit['iterations'],
                                     solve_seconds=time.perf_counter()-ts,theorem_base_condition_met=n>=512/(q-1))
                            atomic_npz(path,weights=w,metadata=np.array(json.dumps(row))); rows.append(row)
                            say(f"{law}, d={d}, rep={rep+1}/{cfg['replications_by_dimension'][str(d)]}, N={n:,}, q={q:g}: "
                                f"{row['solve_seconds']:.1f}s; certificate={row['certificate']:.2g}; saved")
                        summary=write_reports(out,cfg['dimensions'],rows)
                        atomic_json(out/'reuse_manifest.json',reuse)
                        say(f"  N={n:,} block: {time.perf_counter()-t0:.1f}s; {len(rows)}/{total} total fits available")
                        del C,H;gc.collect()
                    state_path.unlink(missing_ok=True); del state;gc.collect()
            del covariance;gc.collect()
        summary=write_reports(out,cfg['dimensions'],rows)
        if sum(r['replications'] for r in summary)!=total: raise RuntimeError('Incomplete final grid.')
        figures(summary,cfg['dimensions'],out)
        atomic_json(out/'completion.json',dict(total_fits=total,reused_at_start=available_at_start,new_fits=total-available_at_start,
                    runtime_seconds=time.perf_counter()-start,maximum_certificate=max(r['max_certificate'] for r in summary)))
        say(f"COMPLETE: {out}")
    except BaseException:
        summary=write_reports(out,cfg['dimensions'])
        if summary: figures(summary,cfg['dimensions'],out)
        atomic_json(out/'reuse_manifest.json',reuse)
        say(f"Stopped. Completed fits and covariance/RNG checkpoints retained. Rerun this same file/settings: {out}")
        raise


def budget_entry():
    import subprocess
    import sys
    if '--budget-worker' in sys.argv:
        sys.argv.remove('--budget-worker')
        main()
        return
    control=argparse.ArgumentParser(add_help=False)
    control.add_argument('--time-limit-minutes',type=float,default=30.)
    budget,_=control.parse_known_args()
    if budget.time_limit_minutes<=0: raise ValueError('Time limit must be positive.')
    marker=Path(tempfile.mkdtemp(prefix='theorem34_budget_'))/'handoff.json'
    environment=os.environ.copy();environment['THEOREM34_BUDGET_HANDOFF']=str(marker)
    command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--budget-worker']
    child=subprocess.Popen(command,env=environment)
    # Reserve up to one minute to terminate a solver and export partial plots.
    seconds=budget.time_limit_minutes*60
    reserve=min(60.,seconds*.20)
    remaining=max(.1,seconds-reserve-(_budget_clock.monotonic()-_BUDGET_STARTED))
    interrupted=False
    try:
        returncode=child.wait(timeout=remaining)
    except (subprocess.TimeoutExpired,KeyboardInterrupt):
        interrupted=True
        say('Time budget reached or interrupted: stopping new work; retaining completed checkpoints.')
        child.terminate()
        try: child.wait(timeout=5)
        except subprocess.TimeoutExpired: child.kill();child.wait()
        returncode=None
    if marker.exists():
        handoff=json.loads(marker.read_text());out=Path(handoff['output']);cfg=handoff['configuration']
        if interrupted and (out/'fits').is_dir():
            summary=write_reports(out,cfg['dimensions'])
            if summary: figures(summary,cfg['dimensions'],out)
            completed=sum(r['replications'] for r in summary)
            atomic_json(out/'time_budget_status.json',dict(completed_fits=completed,planned_fits=handoff['total'],
                        elapsed_seconds=_budget_clock.monotonic()-_BUDGET_STARTED,
                        complete=completed==handoff['total'],note='Completed fits retained; rerun to resume.'))
            say(f'Budget stopped: {completed}/{handoff["total"]} fits available. Partial plots: {out}')
    if returncode not in (None,0):
        raise SystemExit(returncode)


if __name__=='__main__': budget_entry()
