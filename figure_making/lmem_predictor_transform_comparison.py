"""
Model comparison for the Fig. 3 DA LMEM (elife_fig3.fit_DA_LMEM) and, with main(signal='TD'), for the Fig. 4
TD-error LMEM (elife_fig4.fit_TD_LMEM).

Two things are varied:

1. How NRI (reward time from entry) and IRI (time from prior reward) enter the model - every combination of
       log      : log(x)
       linear   : x
       Emax     : x / (EC50 + x)      (Emax is the fixed-effect coefficient of this term)
       exp_sat  : 1 - exp(-x / tau)   (exponential saturation, = 1 - c*exp(-b*x) with b = 1/tau and c absorbed into
                                       the fixed-effect coefficient; the shape a converged TD agent predicts for the
                                       TD error at a reward, 1 - p(NRI), with p decaying exponentially)
   for NRI and IRI (4 x 4 = 16 combinations). Nothing is scaled; every predictor column is mean-centered, which
   leaves the likelihood unchanged but makes main effects describe a typical reward (as in elife_fig3).

2. How between-session variation is handled:
       session_RE : session as a random variance component (current Fig. 3 model)
       day_FE     : no session random effect; instead two fixed effects,
                    day of training (days since day_0 of that cohort, linear) and
                    second session of the day (0 = first session that day, 1 = any later session that day)

   Fixed effects : DA ~ (f(NRI) + g(IRI) + context + side)**2 + hemisphere [+ day + second session]
   Random effects: by animal, intercept + f(NRI) + g(IRI) + context; variance components: site [+ session]

Plus one additive Emax model: Emax(NRI) + Emax(IRI) + context + side + hemisphere + day + second session, i.e. the
Emax terms plus a plain linear combination of the other predictors, with no interactions (day_FE structure).

Shape parameters (EC50 for Emax, tau for exp_sat) are handled identically and stored in the EC50_NRI / EC50_IRI
columns (for exp_sat models those columns hold tau, in s).
Emax fitting: for fixed EC50s the model is an ordinary LMEM, so EC50s are estimated by profiling the likelihood:
a coarse grid first, then (for Emax models whose OFV is within `refine_within` of the best model) a bounded 1-D
optimization of each log-EC50 in turn. Each EC50 counts as one extra parameter in AIC/BIC.

All models are fit by maximum likelihood (reml=False) to the same rows, so OFV (-2LL), AIC and BIC are comparable.
The best model is selected by `select_by` (default 'OFV', as requested; note that OFV does not penalize the extra
parameters of the day_FE, Emax and interaction models, so AIC/BIC are also reported). For that model a parameter
table is saved: fixed effects with Wald 95% CIs (conditional on the EC50s), variance components (point estimates),
and EC50s with profile-likelihood 95% CIs (dOFV = 3.84, other EC50 held at its estimate).

TD error (signal='TD'): one row per reward from tde_reward_features (loaded with elife_fig4.load_td_reward_features),
same row filter as the DA model. The outcome is td_error z-scored across all rows ('td_error_z'; an affine rescaling
shifts every model's OFV by the same constant, so the ranking is unchanged and the optimizer is better conditioned).
There is no side / hemisphere / recording site for the model, so those terms are dropped. TD sessions are integer
indices without dates, so the day_FE structure needs a `session_map` (animal, session, day_relative, session_of_day);
without one, TD runs the session_RE structure only. OFV/AIC/BIC compare models within a signal, never across signals.

Outputs (elife_tables_and_figures):
    lmem_model_comparison.csv          one row per model, sorted by the selection metric
    lmem_emax_ec50_grid.csv            every individual fit (all grid points of every model)
    lmem_best_model_parameters.csv     parameter table of the selected model
    (signal='TD' writes the same three files with a '_TD' suffix)
"""
import os
import sys
import time
import warnings
from itertools import product
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, brentq
import statsmodels.formula.api as smf

import config
import data_loader

TRANSFORM_KINDS = ['log', 'linear', 'emax', 'exp_sat']
PROFILED_KINDS = ('emax', 'exp_sat')  # transforms with a shape parameter (EC50 or tau) found by profiling
STRUCTURES = ['session_RE', 'day_FE']
OUTCOME_COL = {'DA': 'DA', 'TD': 'td_error_z'}
CHI2_1DF_95 = 3.841  # dOFV for a 95% profile-likelihood CI on one parameter


# ======================================================================================================================
# model specifications
# ======================================================================================================================
def _spec(nri, iri, structure, interactions=True, signal='DA'):
    label = {'log': 'log', 'linear': 'linear', 'emax': 'Emax', 'exp_sat': 'ExpSat'}
    name = f"NRI {label[nri]} + IRI {label[iri]} | {structure}"
    if not interactions:
        name += ' | additive (no interactions)'
    return dict(name=name, nri=nri, iri=iri, structure=structure, interactions=interactions, signal=signal)


def build_model_specs(transforms=TRANSFORM_KINDS, structures=STRUCTURES, include_additive_emax=True, signal='DA'):
    specs = [_spec(n, i, s, signal=signal) for s in structures for n, i in product(transforms, transforms)]
    if include_additive_emax and 'day_FE' in structures:
        specs.append(_spec('emax', 'emax', 'day_FE', interactions=False, signal=signal))
    return specs


def _formulas(spec):
    signal = spec.get('signal', 'DA')
    y = OUTCOME_COL[signal]
    if signal == 'DA':
        core = "xN + xI + C(block, Treatment('0.8')) + C(side_relative, Treatment('ipsi'))"
    else:  # TD: no side / hemisphere / recording site for the model
        core = "xN + xI + C(block, Treatment('0.8'))"
    fixed = f"{y} ~ ({core})**2" if spec['interactions'] else f"{y} ~ {core}"
    vc = {}
    if signal == 'DA':
        fixed += " + C(hemisphere, Treatment('right'))"
        vc["site"] = "0 + C(animal_hemisphere)"
    if spec['structure'] == 'session_RE':
        vc["session"] = "0 + C(session)"
    elif spec['structure'] == 'day_FE':
        fixed += " + day_c + second_session"
    else:
        raise ValueError(spec['structure'])
    re = "1 + xN + xI + C(block, Treatment(reference='0.8'))"
    return fixed, re, vc


def _n_profiled(spec):
    """Number of profiled shape parameters (EC50 for Emax, tau for exp_sat); each counts as one parameter in AIC/BIC."""
    return int(spec['nri'] in PROFILED_KINDS) + int(spec['iri'] in PROFILED_KINDS)


# ======================================================================================================================
# data
# ======================================================================================================================
def load_lmem_data():
    """Same animals, QC and row filter as elife_fig3.fit_DA_LMEM, plus day / session-of-day covariates."""
    df1 = data_loader.load_dataframes_for_animal_summary(["SZ036", "SZ037", "SZ038", "SZ039", "SZ042", "SZ043"],
                                                         'DA_vs_features', day_0='2023-11-30', hemisphere_qc=1)
    df2 = data_loader.load_dataframes_for_animal_summary(["RK007", "RK008"], 'DA_vs_features',
                                                         day_0='2025-06-17', hemisphere_qc=1)
    df = pd.concat([df1, df2], ignore_index=True)
    df = df[(df['IRI'] > 1) & (df['NRI'] > df['IRI'])].copy()
    df['animal_hemisphere'] = df['animal'].astype(str) + '_' + df['hemisphere'].astype(str)
    df['second_session'] = (df['session_of_day'] >= 2).astype(int)
    df['day_c'] = df['day_relative'] - df['day_relative'].mean()  # centered; slope = change per day
    counts = df.drop_duplicates(['animal', 'session'])['session_of_day'].value_counts().sort_index().to_dict()
    print(f"sessions by session_of_day: {counts}")
    return df.reset_index(drop=True)


def load_td_lmem_data(session_map=None):
    """
    TD errors at investment-port rewards (elife_fig4.load_td_reward_features: NRI, IRI, block, td_error, animal,
    session), same row filter as load_lmem_data. Imported here, not at module top, so the parallel workers do not
    load the plotting modules.
    session_map (optional DataFrame: animal, session [same integer index as tde_reward_features], day_relative,
    session_of_day) adds the day_FE covariates; without it only the session_RE structure can be fit.
    """
    import elife_fig4 as fig4
    df = fig4.load_td_reward_features()
    df = df[(df['IRI'] > 1) & (df['NRI'] > df['IRI'])].copy()
    df['td_error_z'] = (df['td_error'] - df['td_error'].mean()) / df['td_error'].std()
    if session_map is not None:
        df = df.merge(session_map[['animal', 'session', 'day_relative', 'session_of_day']],
                      on=['animal', 'session'], how='left', validate='many_to_one')
        n_missing = df['day_relative'].isna().sum()
        if n_missing:
            raise ValueError(f'{n_missing} TD rows have no entry in session_map.')
        df['second_session'] = (df['session_of_day'] >= 2).astype(int)
        df['day_c'] = df['day_relative'] - df['day_relative'].mean()
    return df.reset_index(drop=True)


def _transform(x, kind, ec50=None):
    x = np.asarray(x, dtype=float)
    if kind == 'log':
        v = np.log(x)
    elif kind == 'linear':
        v = x
    elif kind == 'emax':
        v = x / (ec50 + x)
    elif kind == 'exp_sat':  # here `ec50` holds tau (s)
        v = 1 - np.exp(-x / ec50)
    else:
        raise ValueError(kind)
    return v - v.mean()  # centering does not change the likelihood


# ======================================================================================================================
# fitting
# ======================================================================================================================
def fit_spec(df, spec, ec50_N=None, ec50_I=None, method='powell'):
    d = df.copy()
    d['xN'] = _transform(d['NRI'], spec['nri'], ec50_N)
    d['xI'] = _transform(d['IRI'], spec['iri'], ec50_I)
    fixed, re, vc = _formulas(spec)
    model = smf.mixedlm(fixed, data=d, groups=d['animal'], re_formula=re, vc_formula=vc)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = model.fit(method=method, reml=False)
    n_warn = sum(any(key in str(w.message).lower() for key in ('converge', 'singular', 'boundary', 'hessian'))
                 for w in caught)
    return res, n_warn


def _fit_row(args):
    """Worker: fit one (spec, EC50) combination and return summary numbers only (results objects are large)."""
    df, spec, ec50_N, ec50_I, method = args
    row = dict(model=spec['name'], EC50_NRI=ec50_N, EC50_IRI=ec50_I)
    try:
        res, n_warn = fit_spec(df, spec, ec50_N, ec50_I, method)
        row.update(llf=res.llf, k=len(res.params) + _n_profiled(spec), n=int(res.nobs),
                   converged=bool(res.converged), fit_warnings=n_warn)
    except Exception as e:  # a failed fit is recorded, not fatal
        row.update(llf=np.nan, k=np.nan, n=len(df), converged=False, fit_warnings=np.nan, error=str(e))
    return row


def default_ec50_grid(x, n=5):
    """Log-spaced EC50 candidates from 1/4 to 4x the median of x."""
    med = np.median(x)
    return np.round(np.geomspace(med / 4, med * 4, n), 3)


def _jobs_for_spec(df, spec, grid_N, grid_I, method):
    gN = grid_N if spec['nri'] in PROFILED_KINDS else [None]
    gI = grid_I if spec['iri'] in PROFILED_KINDS else [None]
    return [(df, spec, eN, eI, method) for eN in gN for eI in gI]


def _ofv_at(df, spec, ec50_N, ec50_I, method):
    row = _fit_row((df, spec, ec50_N, ec50_I, method))
    return -2 * row['llf'] if np.isfinite(row['llf']) else np.inf


def refine_ec50(df, spec, ec50_N, ec50_I, grid_N, grid_I, method='powell', rounds=1):
    """Coordinate-wise bounded optimization of log-EC50, starting from the best grid point."""
    for _ in range(rounds):
        if spec['nri'] in PROFILED_KINDS:
            r = minimize_scalar(lambda le: _ofv_at(df, spec, np.exp(le), ec50_I, method), method='bounded',
                                bounds=(np.log(min(grid_N) / 2), np.log(max(grid_N) * 2)),
                                options=dict(xatol=0.05))
            ec50_N = float(np.exp(r.x))
        if spec['iri'] in PROFILED_KINDS:
            r = minimize_scalar(lambda le: _ofv_at(df, spec, ec50_N, np.exp(le), method), method='bounded',
                                bounds=(np.log(min(grid_I) / 2), np.log(max(grid_I) * 2)),
                                options=dict(xatol=0.05))
            ec50_I = float(np.exp(r.x))
    return ec50_N, ec50_I


# ======================================================================================================================
# comparison
# ======================================================================================================================
def compare_models(df, specs, grid_N, grid_I, n_jobs=None, method='powell', select_by='OFV',
                   refine_within=10.0, refine_rounds=1):
    jobs = [j for spec in specs for j in _jobs_for_spec(df, spec, grid_N, grid_I, method)]
    n_jobs = max(1, (os.cpu_count() or 2) - 1) if n_jobs is None else n_jobs
    print(f'{len(specs)} models, {len(jobs)} fits (EC50 grids: NRI {list(grid_N)}, IRI {list(grid_I)}) '
          f'on {n_jobs} process(es) ...')
    tic = time.time()
    if n_jobs == 1:
        fits = [_fit_row(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            fits = list(ex.map(_fit_row, jobs))
    print(f'grid done in {(time.time() - tic) / 60:.1f} min')
    fits = pd.DataFrame(fits)

    # best grid point per model
    spec_by_name = {s['name']: s for s in specs}
    best_idx = fits.dropna(subset=['llf']).groupby('model')['llf'].idxmax()
    table = fits.loc[best_idx].copy()
    table['refined'] = False
    table['EC50_on_grid_edge'] = False
    for idx, row in table.iterrows():
        spec = spec_by_name[row['model']]
        table.loc[idx, 'EC50_on_grid_edge'] = bool(
            (spec['nri'] in PROFILED_KINDS and row['EC50_NRI'] in (grid_N.min(), grid_N.max())) or
            (spec['iri'] in PROFILED_KINDS and row['EC50_IRI'] in (grid_I.min(), grid_I.max())))

    # optimize the EC50s of Emax models that are competitive with the best model
    best_ofv = (-2 * table['llf']).min()
    for idx, row in table.iterrows():
        spec = spec_by_name[row['model']]
        if _n_profiled(spec) and -2 * row['llf'] - best_ofv <= refine_within:
            print(f"refining EC50s: {spec['name']}")
            eN, eI = refine_ec50(df, spec, row['EC50_NRI'], row['EC50_IRI'], grid_N, grid_I, method, refine_rounds)
            new = _fit_row((df, spec, eN, eI, method))
            if np.isfinite(new['llf']) and new['llf'] > row['llf']:
                for key in ['EC50_NRI', 'EC50_IRI', 'llf', 'k', 'converged', 'fit_warnings']:
                    table.loc[idx, key] = new[key]
                table.loc[idx, 'refined'] = True
                table.loc[idx, 'EC50_on_grid_edge'] = False

    table['OFV'] = -2 * table['llf']
    table['AIC'] = table['OFV'] + 2 * table['k']
    table['BIC'] = table['OFV'] + np.log(table['n']) * table['k']
    converged = table['converged'].astype(bool)
    for m in ['OFV', 'AIC', 'BIC']:
        table[f'd{m}'] = table[m] - table.loc[converged, m].min()
    table = table.rename(columns={'k': 'n_params', 'n': 'n_obs'})
    cols = ['model', 'n_params', 'OFV', 'dOFV', 'AIC', 'dAIC', 'BIC', 'dBIC', 'EC50_NRI', 'EC50_IRI',
            'EC50_on_grid_edge', 'refined', 'converged', 'fit_warnings', 'n_obs']
    table = table[cols].sort_values(select_by).reset_index(drop=True)
    return table, fits


# ======================================================================================================================
# parameter table of the selected model
# ======================================================================================================================
def _readable_term(term, spec):
    labels = {'log': 'log {}', 'linear': '{}', 'emax': 'Emax {}', 'exp_sat': 'ExpSat {}'}
    term = term.replace('xN', labels[spec['nri']].format('NRI')).replace('xI', labels[spec['iri']].format('IRI'))
    for old, new in [("C(block, Treatment('0.8'))[T.0.4]", 'context (low vs. high)'),
                     ("C(block, Treatment(reference='0.8'))[T.0.4]", 'context (low vs. high)'),
                     ("C(side_relative, Treatment('ipsi'))[T.contra]", 'side (contra vs. ipsi)'),
                     ("C(hemisphere, Treatment('right'))[T.left]", 'hemisphere (left vs. right)'),
                     ('day_c', 'day of training (per day)'),
                     ('second_session', 'second session of day'),
                     (':', ' x ')]:
        term = term.replace(old, new)
    return term


def _profile_ci_ec50(df, spec, ec50_N, ec50_I, which, ofv_min, method, span=20.0):
    """95% profile-likelihood CI for one EC50 (other EC50 held at its estimate). NaN if not reached within span."""
    est = ec50_N if which == 'NRI' else ec50_I

    def dofv(log_ec50):
        e = np.exp(log_ec50)
        args = (e, ec50_I) if which == 'NRI' else (ec50_N, e)
        return _ofv_at(df, spec, *args, method) - ofv_min - CHI2_1DF_95

    bounds = []
    for edge in (np.log(est / span), np.log(est * span)):
        lo, hi = sorted((edge, np.log(est)))
        try:
            bounds.append(float(np.exp(brentq(dofv, lo, hi, xtol=0.02))))
        except ValueError:  # no sign change: the CI extends beyond the searched span
            bounds.append(np.nan)
    return bounds


def parameter_table(df, spec, ec50_N=None, ec50_I=None, method='powell', profile_ci=True):
    res, _ = fit_spec(df, spec, ec50_N, ec50_I, method)
    print(res.summary())
    ci = res.conf_int()
    rows = []
    for term in res.fe_params.index:
        rows.append(dict(parameter=_readable_term(term, spec), type='fixed effect', estimate=res.fe_params[term],
                         SE=res.bse_fe[term], CI_lower=ci.loc[term, 0], CI_upper=ci.loc[term, 1],
                         p_value=res.pvalues[term], term=term))
    # random-effect (co)variances and variance components: point estimates only
    cov_re = res.cov_re
    for i, a in enumerate(cov_re.index):
        for b in cov_re.columns[:i + 1]:
            kind = 'random-effect variance (animal)' if a == b else 'random-effect covariance (animal)'
            name = _readable_term(a if a == b else f'{a}, {b}', spec)
            rows.append(dict(parameter=name, type=kind, estimate=cov_re.loc[a, b], term=f'{a}|{b}'))
    for name, val in zip(res.model.exog_vc.names, np.atleast_1d(res.vcomp)):
        rows.append(dict(parameter=f'{name} variance', type='variance component', estimate=val, term=name))
    rows.append(dict(parameter='residual variance', type='residual', estimate=res.scale, term='scale'))
    # EC50s
    if _n_profiled(spec):
        ofv_min = -2 * res.llf
        for which, est, kind in [('NRI', ec50_N, spec['nri']), ('IRI', ec50_I, spec['iri'])]:
            if est is None:
                continue
            lo, hi = (_profile_ci_ec50(df, spec, ec50_N, ec50_I, which, ofv_min, method) if profile_ci
                      else (np.nan, np.nan))
            pname, ptype = (('EC50', 'Emax EC50 (profile likelihood)') if kind == 'emax'
                            else ('tau', 'exp_sat tau (profile likelihood)'))
            rows.append(dict(parameter=f'{pname} {which} (s)', type=ptype, estimate=est,
                             CI_lower=lo, CI_upper=hi, term=f'EC50_{which}'))
    table = pd.DataFrame(rows)
    return table[['parameter', 'type', 'estimate', 'SE', 'CI_lower', 'CI_upper', 'p_value', 'term']]


# ======================================================================================================================
def main(signal='DA', select_by='OFV', n_jobs=None, n_grid=5, transforms=TRANSFORM_KINDS, structures=None,
         include_additive_emax=True, refine_within=10.0, profile_ci=True, save=True, session_map=None):
    """
    signal        : 'DA' (DA peak amplitude, Fig. 3) or 'TD' (model TD error, Fig. 4).
    structures    : default STRUCTURES for DA; for TD, ['session_RE'] unless a session_map is given (see
                    load_td_lmem_data).
    select_by     : 'OFV' (default), 'AIC' or 'BIC'; only converged models are eligible.
    n_grid        : grid points per profiled shape parameter (EC50 / tau); fits per model: n_grid for one profiled
                    term, n_grid**2 for two.
    transforms / structures / include_additive_emax : subset the model set for a quicker run.
    refine_within : Emax models whose grid OFV is within this of the best model get their EC50s optimized.
    """
    if signal == 'DA':
        df = load_lmem_data()
        structures = STRUCTURES if structures is None else structures
    elif signal == 'TD':
        df = load_td_lmem_data(session_map)
        if structures is None:
            structures = STRUCTURES if session_map is not None else ['session_RE']
        if 'day_FE' in structures and session_map is None:
            raise ValueError("day_FE needs day covariates for TD; pass session_map or structures=['session_RE'].")
    else:
        raise ValueError(signal)
    n_sessions = len(df.drop_duplicates(['animal', 'session']))
    print(f'[{signal}] {len(df)} rewards, {df["animal"].nunique()} animals, {n_sessions} sessions')
    specs = build_model_specs(transforms, structures, include_additive_emax, signal=signal)
    grid_N, grid_I = default_ec50_grid(df['NRI'], n_grid), default_ec50_grid(df['IRI'], n_grid)
    table, fits = compare_models(df, specs, grid_N, grid_I, n_jobs=n_jobs, select_by=select_by,
                                 refine_within=refine_within)

    with pd.option_context('display.max_colwidth', 70, 'display.width', 250, 'display.float_format', '{:.2f}'.format):
        print(table.to_string(index=False))
    if table['EC50_on_grid_edge'].astype(bool).any():
        print('Warning: some Emax / exp_sat models have their best EC50 / tau on the grid edge; '
              'consider a larger n_grid / wider grid.')

    best = table[table['converged'].astype(bool)].iloc[0]
    spec = {s['name']: s for s in specs}[best['model']]
    print(f'\nSelected by {select_by}: {best["model"]}')
    eN = None if pd.isna(best['EC50_NRI']) else float(best['EC50_NRI'])
    eI = None if pd.isna(best['EC50_IRI']) else float(best['EC50_IRI'])
    params = parameter_table(df, spec, eN, eI, profile_ci=profile_ci)
    params.insert(0, 'model', best['model'])
    with pd.option_context('display.max_colwidth', 70, 'display.width', 250, 'display.float_format', '{:.4g}'.format):
        print(params.drop(columns=['model', 'term']).to_string(index=False))

    if save:
        out_dir = os.path.join(config.MAIN_DATA_ROOT, config.PAPER_OUTPUT_SUBDIR)
        os.makedirs(out_dir, exist_ok=True)
        suffix = '' if signal == 'DA' else f'_{signal}'  # DA file names unchanged
        table.to_csv(os.path.join(out_dir, f'lmem_model_comparison{suffix}.csv'), index=False)
        fits.to_csv(os.path.join(out_dir, f'lmem_emax_ec50_grid{suffix}.csv'), index=False)
        params.to_csv(os.path.join(out_dir, f'lmem_best_model_parameters{suffix}.csv'), index=False)
        print(f'saved to {out_dir}')
    return table, fits, params


if __name__ == '__main__':  # required on Windows for the parallel fits
    for signal in ['DA', 'TD']:
        main(signal=signal, select_by='OFV', n_jobs=5, n_grid=5, save=False)
