"""
eLife Figure 4: a TD-learning agent fit to the mice's behavior reproduces leave times, and its reward TD errors
depend on reward time, context and IRI the same way DA does (Fig. 3).

Layout (see setup_axes):
    Row 1:     A observed vs. predicted leave time, example target session | B predicted vs. observed, all trials
    Rows 2-5:  left  -> C state-space diagram, G TD-error LMEM main effects, H TD-error LMEM interactions
               right -> D TD error vs. reward time from entry, E same split by context, F TD error vs. IRI

All model outputs come from the reinforcement-learning-models repo (experiment RL_EXP_FOLDER, frozen test alpha):
    3_evaluation_metrics/master_leave_time_predictions.json   (A, B)
    3_evaluation_metrics/tde_reward_features_<animal>.parquet (D-H; one row per reward)
The diagram (C) is 'state space structure.png' in elife_tables_and_figures.
Panels D-H reuse the format and the LMEM of elife_fig3 (D/F/H and I/J there).
"""
import json
import os
import time

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib import lines
from matplotlib.transforms import ScaledTranslation

import config
import elife_fig3 as fig3

mpl.rcParams['figure.dpi'] = 300

# --- shared colors / styles: same as elife_fig1-3 ---
BLOCK_PALETTE = fig3.BLOCK_PALETTE  # {'0.4': low (Set2[0]), '0.8': high (Set2[1])}
BLOCK_LABELS = fig3.BLOCK_LABELS
SUMMARY_COLOR = fig3.SUMMARY_COLOR
QUANTILE_COLOR = fig3.QUANTILE_COLOR
STYLE = fig3.STYLE
# the RL data codes context as 0 (low) / 1 (high)
CONTEXT_TO_BLOCK = {0: '0.4', 1: '0.8'}
OBSERVED_COLOR = 'black'
PREDICTED_COLOR = '#D62728'

# --- where the model outputs live ---
RL_REPO_ROOT = os.path.normpath(os.path.join("C:\\", "Users", "shich", "PycharmProjects",
                                             "reinforcement-learning-models"))
RL_EXP_FOLDER = 'exp_06_mixed_50_percent_uniform'
ANIMALS = ['SZ036', 'SZ037', 'SZ038', 'SZ039', 'SZ042', 'SZ043', 'RK007', 'RK008']
EXAMPLE_SESSION = ('SZ043', 58)  # panel A


def _eval_dir():
    return os.path.join(RL_REPO_ROOT, 'outputs', RL_EXP_FOLDER, '3_evaluation_metrics')


def load_leave_time_predictions():
    with open(os.path.join(_eval_dir(), 'master_leave_time_predictions.json')) as f:
        df = pd.DataFrame(json.load(f))
    df = df.dropna(subset=['actual', 'predicted'])
    df['context'] = df['context'].astype(int)
    return df


def load_td_reward_features(animals=ANIMALS):
    """One row per reward on the target sessions: time_in_port (NRI), event_timer (IRI; = NRI for the first reward
    of a visit), context (0 low / 1 high), td_error. Columns are renamed to match the DA master_df of elife_fig3."""
    frames = []
    for animal in animals:
        df = pd.read_parquet(os.path.join(_eval_dir(), f'tde_reward_features_{animal}.parquet'))
        df['animal'] = animal
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df['context'] = df['context'].astype(int)
    df['block'] = df['context'].map(CONTEXT_TO_BLOCK)
    df = df.rename(columns={'time_in_port': 'NRI', 'event_timer': 'IRI'})
    return df


# ======================================================================================================================
# A: observed vs. predicted leave time across the trials of one target session
# ======================================================================================================================
def figa_leave_time_trial_series(pred_df, animal=EXAMPLE_SESSION[0], session=EXAMPLE_SESSION[1], ax=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 2))
        return_handle = True
    else:
        fig = None
        return_handle = False
    s = pred_df[(pred_df['animal_id'] == animal) & (pred_df['session_id'] == session)].reset_index(drop=True)
    x = np.arange(len(s))

    # context shading: one band per run of consecutive trials in the same context
    ctx = s['context'].to_numpy()
    run_starts = np.r_[0, np.flatnonzero(np.diff(ctx)) + 1]
    run_ends = np.r_[run_starts[1:], len(ctx)]
    for start, end in zip(run_starts, run_ends):
        ax.axvspan(start - 0.5, end - 0.5, facecolor=BLOCK_PALETTE[CONTEXT_TO_BLOCK[ctx[start]]], alpha=0.25,
                   edgecolor='none', zorder=0)

    ax.plot(x, s['actual'], 'o-', color=OBSERVED_COLOR, alpha=0.5, markersize=STYLE['marker_size'],
            linewidth=STYLE['lw'], label='Observed', zorder=2)
    ax.plot(x, s['predicted'], 's-', color=PREDICTED_COLOR, markersize=STYLE['marker_size'],
            linewidth=STYLE['lw'], label='Predicted', zorder=3)
    ax.set_xlim(-0.5, len(s) - 0.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Trial')
    ax.set_ylabel('Leave Time (s)')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    handles = [lines.Line2D([], [], color=OBSERVED_COLOR, alpha=0.5, marker='o', markersize=STYLE['marker_size'],
                            linewidth=STYLE['lw'], label='Observed'),
               lines.Line2D([], [], color=PREDICTED_COLOR, marker='s', markersize=STYLE['marker_size'],
                            linewidth=STYLE['lw'], label='Predicted'),
               mpatches.Patch(facecolor=BLOCK_PALETTE['0.4'], alpha=0.25, edgecolor='none', label='low'),
               mpatches.Patch(facecolor=BLOCK_PALETTE['0.8'], alpha=0.25, edgecolor='none', label='high')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize='small',
              handlelength=1.5, columnspacing=1.2, frameon=False)
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, ax


# ======================================================================================================================
# B: predicted vs. observed leave time, all target-session trials of all animals
# ======================================================================================================================
def figb_predicted_vs_observed(pred_df, jitter=0.04, ax=None, seed=0):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(3, 3))
        return_handle = True
    else:
        fig = None
        return_handle = False
    rng = np.random.default_rng(seed)
    obs = pred_df['actual'].to_numpy()
    pred = pred_df['predicted'].to_numpy()
    ctx = pred_df['context'].to_numpy()
    lim = np.percentile(np.r_[obs, pred], 99) + 1.0

    for c in [1, 0]:  # high underneath, low on top (same order as the earlier version)
        m = ctx == c
        color = BLOCK_PALETTE[CONTEXT_TO_BLOCK[c]]
        ax.plot(obs[m] + rng.uniform(-jitter, jitter, m.sum()), pred[m] + rng.uniform(-jitter, jitter, m.sum()),
                'o', color=color, alpha=0.35, markersize=1.5, markeredgewidth=0, rasterized=True, zorder=1)
    for c in [0, 1]:
        m = ctx == c
        color = BLOCK_PALETTE[CONTEXT_TO_BLOCK[c]]
        slope, intercept = np.polyfit(obs[m], pred[m], 1)
        r2 = np.corrcoef(obs[m], pred[m])[0, 1] ** 2
        x_line = np.array([obs[m].min(), min(obs[m].max(), lim)])
        ax.plot(x_line, slope * x_line + intercept, color=fig3._darken(color, 0.85), linewidth=1.5, zorder=3,
                label=f'{BLOCK_LABELS[CONTEXT_TO_BLOCK[c]]} ($R^2$ = {r2:.2f})')
    ax.plot([0, lim], [0, lim], color='grey', linestyle=':', linewidth=STYLE['lw'], zorder=2, label='y = x')

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Observed Leave Time (s)')
    ax.set_ylabel('Predicted Leave Time (s)')
    ax.legend(title='Context Reward Rate', loc='upper left', fontsize='x-small', title_fontsize='x-small',
              handlelength=1.2, labelspacing=0.25, frameon=False)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, ax


# ======================================================================================================================
# C: state-space diagram
# ======================================================================================================================
def figc_state_space_diagram(file_name='state space structure.png', ax=None, white_threshold=0.98):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    path = file_name if os.path.isabs(file_name) else os.path.join(config.MAIN_DATA_ROOT, config.PAPER_OUTPUT_SUBDIR,
                                                                     file_name)
    img = mpimg.imread(path)
    # crop the white margin around the diagram
    rgb = img[..., :3]
    content = np.any(rgb < white_threshold, axis=2)
    if img.shape[2] == 4:
        content &= img[..., 3] > 0
    rows, cols = np.flatnonzero(content.any(axis=1)), np.flatnonzero(content.any(axis=0))
    if rows.size and cols.size:
        img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    ax.imshow(img)
    ax.axis('off')
    return ax


# ======================================================================================================================
# D, E, F: TD error summaries, same format as elife_fig3 D, F, H
# ======================================================================================================================
def _sliding_window_curve(df, x, y='td_error', **kwargs):
    """elife_fig3._sliding_window_curve with y = td_error (that function averages a column named 'DA')."""
    return fig3._sliding_window_curve(df.rename(columns={y: 'DA'}), x, y='DA', **kwargs)


def _plot_curve(ax, df, x, color, label=None, window_s=0.5, min_units=15, x_range=None):
    curve = _sliding_window_curve(df, x, window_s=window_s, min_units=min_units)
    if x_range is not None:
        curve = curve[(curve['x'] >= x_range[0]) & (curve['x'] <= x_range[1])]
    ax.plot(curve['x'], curve['mean'], color=color, linewidth=STYLE['lw'], label=label, zorder=2)
    ax.fill_between(curve['x'], curve['mean'] - curve['sem'], curve['mean'] + curve['sem'],
                    color=color, alpha=0.3, edgecolor='none', zorder=1)
    return curve


def _plot_quantiles(ax, df, x, **kwargs):
    return fig3._plot_quantiles(ax, df.rename(columns={'td_error': 'DA'}), x, **kwargs)


def _set_axes_for_summary_curve(ax, xlabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel('TD Error')
    ax.set_xlim(left=0)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)


def figd_TD_vs_NRI_curve(td_df, window_s=0.5, min_units=15, axes=None):
    """D: TD error vs. reward time from entry, pooled across contexts (same filter as Fig. 3D: IRI > 1 s)."""
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(4, 3))
    data = td_df[td_df['IRI'] > 1]
    _plot_curve(axes, data, 'NRI', color=SUMMARY_COLOR, window_s=window_s, min_units=min_units)
    _plot_quantiles(axes, data, 'NRI')
    _set_axes_for_summary_curve(axes, 'Reward Time from Entry (s)')
    return axes


def fige_TD_vs_NRI_block_split_curve(td_df, window_s=0.5, min_units=15, axes=None):
    """E: D split by context; drawn over the reward times covered by both contexts (as Fig. 3F)."""
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(4, 3))
    data = td_df[td_df['IRI'] > 1]
    blocks = ['0.4', '0.8']
    full_curves = [_sliding_window_curve(data[data['block'] == b], 'NRI', window_s=window_s, min_units=min_units)
                   for b in blocks]
    shared_range = (max(c['x'].min() for c in full_curves), min(c['x'].max() for c in full_curves))
    for block in blocks:
        _plot_curve(axes, data[data['block'] == block], 'NRI', color=BLOCK_PALETTE[block],
                    label=BLOCK_LABELS[block], window_s=window_s, min_units=min_units, x_range=shared_range)
    for block in blocks:
        _plot_quantiles(axes, data[data['block'] == block], 'NRI', color=fig3._darken(BLOCK_PALETTE[block]),
                        bar_color='black', edge_color='black', marker_size=STYLE['marker_size'] + 1,
                        edge_width=0.3, x_range=shared_range)
    axes.relim()
    axes.autoscale_view()
    _set_axes_for_summary_curve(axes, 'Reward Time from Entry (s)')
    axes.legend(title='Context\nReward Rate', fontsize='small', title_fontsize='small', loc='lower right',
                handlelength=1.2, labelspacing=0.25, frameon=False)
    return axes


def figf_TD_vs_IRI_curve(td_df, window_s=0.25, min_units=15, axes=None):
    """F: TD error vs. time from the prior reward; rewards after another reward in the same visit and IRI > 1 s
    (as Fig. 3H and the LMEM)."""
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(4, 3))
    data = td_df[(td_df['IRI'] > 1) & (td_df['NRI'] > td_df['IRI'])]
    _plot_curve(axes, data, 'IRI', color=SUMMARY_COLOR, window_s=window_s, min_units=min_units)
    _plot_quantiles(axes, data, 'IRI')
    _set_axes_for_summary_curve(axes, 'IRI (s)')
    axes.set_xlim(left=1)
    return axes


# ======================================================================================================================
# G, H: TD-error LMEM, built the same way as the DA LMEM of Fig. 3 (I, J)
# ======================================================================================================================
TD_LMEM_NAME_MAP = {
    'emaxNRI_c': 'time',
    'emaxIRI_c': 'IRI',
    'C(context, Treatment(1))[T.0]': 'context',
    'emaxNRI_c:emaxIRI_c': 'time * IRI',
    'emaxNRI_c:C(context, Treatment(1))[T.0]': 'time * context',
    'emaxIRI_c:C(context, Treatment(1))[T.0]': 'IRI * context',
}


def fit_TD_LMEM(td_df, ec50=None):
    """
    Same model as elife_fig3.fit_DA_LMEM, minus the recording terms (side, hemisphere, recording-site variance)
    that do not exist for the model:
        td_error ~ (emaxNRI_c + emaxIRI_c + context)**2,  animal random intercept + slopes, session variance component.
    Emax terms use the same EC50s as the DA model (fig3.LMEM_EC50), so the two sets of coefficients are directly
    comparable; terms are mean-centered, context reference = high (as in Fig. 3).
    """
    ec50 = fig3.LMEM_EC50 if ec50 is None else ec50
    df = td_df[(td_df['IRI'] > 1) & (td_df['NRI'] > td_df['IRI'])].copy()
    for col, src in [('emaxNRI', 'NRI'), ('emaxIRI', 'IRI')]:
        x = df[src] / (ec50[src] + df[src])
        df[f'{col}_c'] = x - x.mean()
    model_formula = "td_error ~ (emaxNRI_c + emaxIRI_c + C(context, Treatment(1)))**2"
    random_slopes = "1 + emaxNRI_c + emaxIRI_c + C(context, Treatment(1))"
    model = smf.mixedlm(model_formula, data=df, groups=df['animal'], re_formula=random_slopes,
                        vc_formula={'session': '0 + C(session)'})
    model_results = model.fit(method='powell', reml=False)
    print(model_results.summary())
    return model_results


def _coefficient_table(model_results, terms):
    conf = model_results.conf_int()
    conf.columns = ['lower', 'upper']
    conf['estimate'] = model_results.params
    conf = conf.rename(index=TD_LMEM_NAME_MAP)
    return conf.reindex([name for name in terms if name in conf.index])


def figgh_TD_LMEM_coefficients(td_df, model_results=None, axes=None):
    """G: main effects, H: interactions (regressors along x, as the bottom-row version of Fig. 3 I/J)."""
    if model_results is None:
        model_results = fit_TD_LMEM(td_df)
    for ax, terms, title in zip(axes, [fig3.LMEM_MAIN_TERMS, fig3.LMEM_INTERACTION_TERMS],
                                ['Main Effects', 'Interactions']):
        conf = _coefficient_table(model_results, terms)
        pos = np.arange(len(conf))
        err = [conf['estimate'] - conf['lower'], conf['upper'] - conf['estimate']]
        ax.errorbar(x=pos, y=conf['estimate'], yerr=err, fmt='o', color='black', capsize=STYLE['capsize'],
                    linewidth=STYLE['lw'], linestyle='None', markersize=STYLE['marker_size'], ecolor='red')
        ax.axhline(y=0, color='grey', linestyle='--')
        ax.set_xticks(pos, conf.index)
        ax.set_xlim(-0.5, len(conf) - 0.5)
        ax.set_ylabel('Coefficient\n(95% CI)')
        ax.set_title(title, fontsize='medium')
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
    return model_results


def save_TD_LMEM_table(model_results, save_dir):
    conf = model_results.conf_int()
    conf.columns = ['ci_lower', 'ci_upper']
    table = pd.DataFrame({'term': model_results.params.index.map(lambda t: TD_LMEM_NAME_MAP.get(t, t)),
                          'estimate': model_results.params.values, 'se': model_results.bse.values,
                          'p_value': model_results.pvalues.values,
                          'ci_lower': conf['ci_lower'].values, 'ci_upper': conf['ci_upper'].values})
    path = os.path.join(save_dir, 'elife_fig4_td_lmem_coefficients.csv')
    table.to_csv(path, index=False)
    print(f'saved {path}')


# ======================================================================================================================
# layout
# ======================================================================================================================
def setup_axes(fig_width=9):
    """
    Same approach as elife_fig3.setup_axes_v4: every size is in inches and the figure height is their sum, so text and
    lines keep their physical size and match Figs. 1-3.
        Row 1:     A trial series                               | B scatter
        Rows 2-5:  C diagram, G main effects, H interactions     | D, E, F TD-error summaries
    """
    right = 0.12
    # --- row 1 ---
    top = 0.40  # room for the A/B letters + A's legend
    row1_h = 2.3
    a_x, a_w = 0.55, 5.25
    b_w = row1_h
    b_x = fig_width - right - b_w
    gap_after_row1 = 0.80

    # --- rows 2-5 ---
    curve_h, curve_gap = 1.85, 0.80  # same as the D/F/H rows of Fig. 3
    block_h = 3 * curve_h + 2 * curve_gap
    x_curve = 5.75
    curve_w = fig_width - right - x_curve
    lmem_x, lmem_w = 1.0, 3.9
    lmem_h, lmem_title_gap, lmem_gap = 1.3, 0.55, 0.85  # gaps: G title / x tick labels + H title
    diagram_h = block_h - lmem_title_gap - 2 * lmem_h - lmem_gap
    bottom = 0.55
    fig_height = top + row1_h + gap_after_row1 + block_h + bottom

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=300)

    def _add(x0, y_top, w, h):
        return fig.add_axes([x0 / fig_width, 1 - (y_top + h) / fig_height, w / fig_width, h / fig_height])

    axes = {'A': _add(a_x, top, a_w, row1_h), 'B': _add(b_x, top, b_w, row1_h)}
    y0 = top + row1_h + gap_after_row1
    axes['C'] = _add(0.35, y0, lmem_x + lmem_w - 0.35, diagram_h)
    axes['G'] = _add(lmem_x, y0 + diagram_h + lmem_title_gap, lmem_w, lmem_h)
    axes['H'] = _add(lmem_x, y0 + diagram_h + lmem_title_gap + lmem_h + lmem_gap, lmem_w, lmem_h)
    for i, key in enumerate(['D', 'E', 'F']):
        axes[key] = _add(x_curve, y0 + i * (curve_h + curve_gap), curve_w, curve_h)

    # lettering: same size / offset as elife_fig1-3
    offsets = {'B': -45, 'C': 0, 'G': -50, 'H': -50}
    for letter in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']:
        ax = axes[letter]
        y_off = 7 if letter != 'A' else 18  # A: above its legend
        ax.text(0.0, 1.0, letter, transform=(
                ax.transAxes + ScaledTranslation(offsets.get(letter, -20) / 72, y_off / 72, fig.dpi_scale_trans)),
                fontsize='large', va='bottom', fontfamily='sans-serif', weight='bold')
    return fig, axes


# ======================================================================================================================
def main(save_fig=True):
    pred_df = load_leave_time_predictions()
    td_df = load_td_reward_features()

    fig, axes = setup_axes()
    figa_leave_time_trial_series(pred_df, ax=axes['A'])
    figb_predicted_vs_observed(pred_df, ax=axes['B'])
    figc_state_space_diagram(ax=axes['C'])

    figd_TD_vs_NRI_curve(td_df, axes=axes['D'])
    fige_TD_vs_NRI_block_split_curve(td_df, axes=axes['E'])
    figf_TD_vs_IRI_curve(td_df, axes=axes['F'])
    fig3._share_ylim([axes['D'], axes['F']])  # E keeps its own range, as Fig. 3F

    tic = time.time()
    model_results = figgh_TD_LMEM_coefficients(td_df, axes=[axes['G'], axes['H']])
    print(f'TD LMEM took {time.time() - tic:.2f} seconds')

    if save_fig:
        save_dir = os.path.join(config.MAIN_DATA_ROOT, config.PAPER_OUTPUT_SUBDIR)
        os.makedirs(save_dir, exist_ok=True)
        for ext in ['png', 'pdf']:
            save_path = os.path.join(save_dir, f'elife_fig4.{ext}')
            fig.savefig(save_path, dpi=300)  # no bbox_inches='tight': keeps the figure exactly 9 in wide
            print(f'saved {save_path}')
        save_TD_LMEM_table(model_results, save_dir)
    plt.show()


if __name__ == '__main__':
    main(save_fig=False)
