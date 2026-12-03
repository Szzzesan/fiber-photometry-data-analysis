import os
import glob
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.gridspec as gridspec
from matplotlib.transforms import ScaledTranslation
import matplotlib.image as mpimg
from matplotlib.path import Path
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

import config
import quality_control as qc
from data_loader import load_session_dataframe, load_dataframes_for_animal_summary

# --- text / line styles ---
# STYLE_3COL: the original 12-in-wide 3-column layout (setup_axes_v3).
# STYLE_FIG1: matches elife_fig1.py (9 in wide, matplotlib default 10-pt text, 'large' bold panel letters,
#             1-pt data lines and medians), so Fig. 1 and Fig. 2 look the same when pasted at the same scale.
STYLE_3COL = dict(trace_lw=1.5, ref_lw=1, zero_lw=0.8, scalebar_lw=2, trial_fs=9, scalebar_fs=7, time_fs=9,
                  mean_lw=1.5, median_lw=2, box_lw=1, swarm_size=1.5, block_fs=9,
                  schem_fs=7, schem_title_fs=9)
STYLE_FIG1 = dict(trace_lw=1, ref_lw=1, zero_lw=0.8, scalebar_lw=1.5, trial_fs='medium', scalebar_fs='small',
                  time_fs='medium', mean_lw=1, median_lw=1, box_lw=1, swarm_size=1.5, block_fs='small',
                  schem_fs='small', schem_title_fs='medium')


def get_custom_palette(trans_type):
    """
    Creates a list of 6 colors following the user's specific gradient requirements.
    Low Block = Set2[0] (Greenish), High Block = Set2[1] (Salmon/Orange)
    """
    palette = sns.color_palette('Set2')
    green_base = palette[0]
    salmon_base = palette[1]

    if trans_type == 'LowToHigh':
        # Trials -2, -1 (Low): Light Green -> Dark Green
        # Trials 0, 1, 2, 3 (High): Dark Salmon -> Light Salmon
        colors = [
            sns.light_palette(green_base, n_colors=4)[-2],  # Light Green (-2)
            green_base,  # Dark Green (-1)
            salmon_base,  # Dark Salmon (0)
            sns.light_palette(salmon_base, n_colors=6, reverse=True)[1],
            sns.light_palette(salmon_base, n_colors=6, reverse=True)[2],
            sns.light_palette(salmon_base, n_colors=6, reverse=True)[3]  # Light Salmon (3)
        ]
    else:  # HighToLow
        # Trials -2, -1 (High): Light Salmon -> Dark Salmon
        # Trials 0, 1, 2, 3 (Low): Dark Green -> Light Green
        colors = [
            sns.light_palette(salmon_base, n_colors=4)[-2],  # Light Salmon (-2)
            salmon_base,  # Dark Salmon (-1)
            green_base,  # Dark Green (0)
            sns.light_palette(green_base, n_colors=6, reverse=True)[1],
            sns.light_palette(green_base, n_colors=6, reverse=True)[2],
            sns.light_palette(green_base, n_colors=6, reverse=True)[3]  # Light Green (3)
        ]
    return colors


def get_trial_metadata(pi_events):
    """Extracts trial-level info and identifies block transitions."""
    # Entry to background port (Port 2) is defined by 'trial' key starting (value 1)
    is_bg_entry = (pi_events['key'] == 'trial') & (pi_events['value'] == 1) & pi_events['is_valid']
    df_trials = pi_events[is_bg_entry][['trial', 'phase', 'time_recording']].copy()
    df_trials.columns = ['trial', 'block', 'entry_time']

    # Identify block changes
    df_trials['block_change'] = df_trials['block'] != df_trials['block'].shift()
    # Tag transition type: 1 for L->H, -1 for H->L
    df_trials['transition_type'] = np.where(
        (df_trials['block_change']) & (df_trials['block'] == '0.8'), 'LowToHigh',
        np.where((df_trials['block_change']) & (df_trials['block'] == '0.4'), 'HighToLow', None)
    )
    df_trials.reset_index(drop=True, inplace=True)
    return df_trials


def average_traces_block_reversal_example_session(zscore, pi_events, trans_type='LowToHigh', fs=40, ax=None):
    """
    Plots average dopamine traces for the left hemisphere (green_left) for a
    specific transition type over a 2.5s window.
    """
    rel_trial_labels = [-2, -1, 0, 1, 2, 3]
    # Window length: 2.5 seconds * 40 Hz = 100 samples
    n_samples = int(2.5 * fs)
    branch = 'green_left'

    # 1. Get trial metadata and transitions
    df_trials = get_trial_metadata(pi_events)

    # 2. Setup Figure
    if ax is None:
        fig, axes = plt.subplots(1, 1, figsize=(5, 6))
        return_handle = True
    else:
        fig = None
        return_handle = False
    colors = get_custom_palette(trans_type)

    # Filter for the specific transition type indices
    type_indices = df_trials[df_trials['transition_type'] == trans_type].index.tolist()

    if not type_indices:
        print(f"No {trans_type} transitions found in this session.")
        return

    # Accumulate traces for each relative trial
    trace_accumulator = {rel: [] for rel in rel_trial_labels}

    for switch_idx in type_indices:
        for rel in rel_trial_labels:
            idx = switch_idx + rel
            if 0 <= idx < len(df_trials):
                t_info = df_trials.iloc[idx]
                # Filter signal for background port
                trial_sig = zscore[(zscore['trial'] == t_info['trial']) & (zscore['port'] == 'bg')]

                if not trial_sig.empty:
                    # Logic Minimal Change: slice to n_samples (100) instead of 240
                    sig_vals = trial_sig[branch].values[:n_samples]
                    if len(sig_vals) == n_samples:
                        trace_accumulator[rel].append(sig_vals)

    # 3. Average and Plot
    time_axis = np.linspace(0, 2.5, n_samples)
    for i, rel in enumerate(rel_trial_labels):
        if trace_accumulator[rel]:
            mean_trace = np.mean(trace_accumulator[rel], axis=0)
            sem_trace = stats.sem(trace_accumulator[rel], axis=0)

            ax.plot(time_axis, mean_trace, label=f"Trial {rel}", color=colors[i], lw=1.5)
            ax.fill_between(time_axis, mean_trace - sem_trace, mean_trace + sem_trace,
                            color=colors[i], alpha=0.2)

    # Formatting
    if trans_type == 'LowToHigh':
        title = 'Low to High'
    elif trans_type == 'HighToLow':
        title = 'High to Low'
    ax.set_title(title)
    ax.set_xlim(0.75, 2.52)
    ax.set_ylim(-2.5, 5.5)
    ax.set_xticks([1, 1.25, 2.5])
    ax.set_xlabel("Time from Entry (s)")
    ax.set_ylabel("Mean DA (z-score)")

    # Vertical gray dashed lines for reward timing within the 2.5s window
    for tl in [1.25, 2.5]:
        ax.axvline(tl, color='gray', linestyle='--', alpha=0.5, zorder=1)

    ax.legend(title='Trial rel. Block Reversal',
              prop={'weight': 'normal', 'size': 'small'},
              title_fontproperties={'weight': 'normal', 'size': 'small'},
              handlelength=2, borderpad=0.4, ncol=2)
    sns.despine(ax=ax)

    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, ax


def _crop_whitespace(img, thresh=0.97, pad=10):
    """Crops near-white (or transparent) margins from an image array, leaving `pad` pixels of border."""
    rgb = img[..., :3].astype(float)
    if rgb.max() > 1:  # uint8 images
        rgb = rgb / 255.
    content = (rgb < thresh).any(axis=-1)
    if img.shape[-1] == 4:
        content &= img[..., 3] > 0.05
    rows, cols = np.where(content.any(axis=1))[0], np.where(content.any(axis=0))[0]
    if rows.size == 0:
        return img
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, img.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, img.shape[1])
    return img[r0:r1, c0:c1]


def add_schematics(axes, schematic_lh_name, schematic_hl_name):
    """
    Loads the block-reversal schematics from the eLife output folder and places them in axes a and c.
    """
    schematic_dir = os.path.join(config.MAIN_DATA_ROOT, config.PAPER_OUTPUT_SUBDIR)

    # Path to your schematic files
    path_lh = os.path.join(schematic_dir, schematic_lh_name)
    path_hl = os.path.join(schematic_dir, schematic_hl_name)

    for path, ax_key in zip([path_lh, path_hl], ['schematic_lh', 'schematic_hl']):
        ax = axes[ax_key]
        if os.path.exists(path):
            # trim the white margins baked into the PNG, keep the native aspect ratio (no stretching),
            # and pin the image to the bottom-left of its slot so it lines up with the trace stack below
            ax.imshow(_crop_whitespace(mpimg.imread(path)))
            ax.set_anchor('SW')
        else:
            print(f"Warning: Schematic not found at {path}")
            ax.text(0.5, 0.5, 'Schematic\n(add image file)', ha='center', va='center',
                    fontsize='small', color='grey', transform=ax.transAxes)
        ax.axis('off')


# --- code-drawn block-reversal schematic (replaces the BioRender PNGs in panels A and C) ---
SCHEMATIC_COLORS = dict(port='#F0CF80', port_edge='#444444', baseline='#444444', reward='#A8D8EA',
                        drop_face='#C6E5F5', drop_edge='#2A8DB5', sun='#F5B51B', title='#7A3B1A',
                        arrow_in='#5A7D2A', arrow_out='#7A3B1A', window='#C0392B')


def _drop_marker():
    """Water-drop marker (point up, round bottom), as a matplotlib Path in marker units."""
    r = 0.5
    # arc runs from the right shoulder, under the bottom, to the left shoulder
    theta = np.linspace(np.deg2rad(30), np.deg2rad(-210), 40)
    arc = np.column_stack([r * np.cos(theta), r * np.sin(theta) - 0.25])
    verts = np.vstack([[0, 0.85], arc, [0, 0.85]])
    codes = [Path.MOVETO] + [Path.LINETO] * (len(verts) - 2) + [Path.CLOSEPOLY]
    return Path(verts, codes)


def _sun_marker(n_rays=8):
    """Sun marker: a disc plus triangular rays, as one compound Path."""
    circle = Path.circle((0, 0), 0.5)
    paths = [circle]
    for k in range(n_rays):
        a = 2 * np.pi * k / n_rays
        tip = 0.95 * np.array([np.cos(a), np.sin(a)])
        base_c = 0.62 * np.array([np.cos(a), np.sin(a)])
        perp = 0.16 * np.array([-np.sin(a), np.cos(a)])
        tri = np.array([base_c + perp, tip, base_c - perp, base_c + perp])
        paths.append(Path(tri, [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]))
    return Path.make_compound_path(*paths)


def draw_block_reversal_schematic(ax, trans_type='LowToHigh', fontsize='small', title_fontsize='medium',
                                  reward_times=None, window=(0.2, 2.4), window_color=None, icon_size=8.5, lw=1.0,
                                  label_room=3.8):
    """
    Draws the context-port schematic for a block reversal (top row = block before the reversal,
    bottom row = block after), in time units (s) on the x-axis:
        tan boxes = context-port entry/exit, blue bars + drops = rewards, sun = last reward before leaving,
        green / brown arrows = entering / leaving the port, red dotted box = analysis window shared by both rows.
    trans_type: 'LowToHigh' or 'HighToLow'.
    fontsize / title_fontsize: row labels / 'Context Port' title (any matplotlib font size).
    reward_times: dict {'Low': [...], 'High': [...]} of reward times (s from entry).
    window: (start, end) in s of the dotted box. window_color: its colour (default: SCHEMATIC_COLORS['window']).
    icon_size: drop / sun marker size (pt). lw: line width of the baselines and box edges (pt).
    label_room: space (s units) left of the entry box for the row labels; raise it if larger labels get clipped.
    """
    c = SCHEMATIC_COLORS
    if reward_times is None:
        reward_times = {'High': [1.25, 2.5, 3.75, 5.0], 'Low': [2.5, 5.0, 7.5, 10.0]}
    rows = ['Low', 'High'] if trans_type == 'LowToHigh' else ['High', 'Low']

    port_w, port_h = 0.95, 0.42  # entry/exit box size (s, row units)
    bar_w, bar_h = 0.2, 0.42
    exit_gap = 0.6  # s from the last reward to the exit box
    row_y = {0: 1.35, 1: 0.0}  # baselines of the top / bottom rows
    x_right = max(max(v) for v in reward_times.values()) + exit_gap + 0.5  # right edge of the drawing
    drop_marker, sun_marker = _drop_marker(), _sun_marker()

    for i, block in enumerate(rows):
        y0 = row_y[i]
        times = reward_times[block]
        x_exit = times[-1] + exit_gap
        x_end = min(x_exit + 0.5, x_right)

        # entry and exit boxes
        ax.add_patch(Rectangle((-port_w, y0), port_w, port_h, fc=c['port'], ec='none', zorder=1))
        ax.plot([-port_w, -port_w], [y0, y0 + port_h], color=c['port_edge'], lw=lw, zorder=2)
        ax.plot([0, 0], [y0, y0 + port_h], color=c['port_edge'], lw=lw, zorder=2)
        ax.add_patch(Rectangle((x_exit, y0), x_end - x_exit, port_h, fc=c['port'], ec='none', zorder=1))
        ax.plot([x_exit, x_exit], [y0, y0 + port_h], color=c['port_edge'], lw=lw, zorder=2)
        # baseline
        ax.plot([-port_w, x_end], [y0, y0], color=c['baseline'], lw=lw, solid_capstyle='butt', zorder=2)
        # rewards: bar + drop above it; sun above the last one
        for t in times:
            ax.add_patch(Rectangle((t - bar_w / 2, y0), bar_w, bar_h, fc=c['reward'], ec='none', zorder=1))
        ax.plot(times, [y0 + 0.62] * len(times), linestyle='none', marker=drop_marker, ms=icon_size,
                mfc=c['drop_face'], mec=c['drop_edge'], mew=0.5, zorder=3)
        ax.plot([times[-1]], [y0 + 0.98], linestyle='none', marker=sun_marker, ms=icon_size * 1.25,
                mfc=c['sun'], mec='none', zorder=3)
        # arrows: entering (green) and leaving (brown) the context port, leaving at the exit box
        arrow_kw = dict(arrowstyle='-|>', mutation_scale=7, lw=lw, connectionstyle='arc3,rad=-0.5', zorder=3)
        ax.add_patch(FancyArrowPatch((-port_w, y0 + port_h + 0.02), (-port_w / 2 - 0.05, y0 + port_h + 0.32),
                                     color=c['arrow_in'], **arrow_kw))
        ax.add_patch(FancyArrowPatch((-port_w / 2 + 0.05, y0 + port_h + 0.32), (0, y0 + port_h + 0.04),
                                     color=c['arrow_out'], **arrow_kw))
        ax.add_patch(FancyArrowPatch((x_exit, y0 + port_h + 0.02), (x_exit + 0.5, y0 + port_h + 0.3),
                                     color=c['arrow_out'], **arrow_kw))
        # row label
        ax.text(-port_w - 0.55, y0 + port_h / 2, f'{block}\nReward Rate\nContext', ha='right', va='center',
                fontsize=fontsize, linespacing=1.1)

    # analysis window spanning both rows
    y_lo, y_hi = row_y[1] - 0.25, row_y[0] + 0.88
    ax.add_patch(FancyBboxPatch((window[0], y_lo), window[1] - window[0], y_hi - y_lo,
                                boxstyle='round,pad=0,rounding_size=0.35', fill=False, ec=c['window'] if window_color is None else window_color,
                                ls=(0, (1, 1)), lw=lw * 1.2, zorder=4, mutation_aspect=0.4))
    ax.text(-port_w - label_room, row_y[0] + 1.0, 'Context Port', ha='left', va='bottom', color=c['title'],
            fontsize=title_fontsize)

    ax.set_xlim(-port_w - label_room, x_right + 0.05)
    ax.set_ylim(y_lo - 0.08, row_y[0] + 1.45)
    ax.axis('off')


def vertical_traces_block_reversal_example(zscore, pi_events, trans_type='LowToHigh', axes_list=None, ylim=(-2.5, 4.0),
                                           fs=40, auc_window=(1.25, 2.5), auc_alpha=0.45, style=None,
                                           scalebar_raise=1.5):
    """
    Plots trial -1 to 3 in vertical subplots.
    auc_window: (start, end) in s; the area between the mean trace and y = 0 in this window is shaded to
                show what the DA integral in the population panels measures. Set to None to turn off.
    scalebar_raise: how far (z-score units) the top of the scale bar sits above the top of the Trial -1 panel;
                    raise it if the bar still overlaps the data, lower it to bring the bar back down.
    """
    st = STYLE_3COL if style is None else style
    rel_trial_labels = [-1, 0, 1, 2, 3]  # Updated range
    n_samples = int(2.5 * fs)
    branch = 'green_left'
    df_trials = get_trial_metadata(pi_events)

    palette = sns.color_palette('Set2')
    low_color, high_color = palette[0], palette[1]

    type_indices = df_trials[df_trials['transition_type'] == trans_type].index.tolist()
    if not type_indices: return

    trace_accumulator = {rel: [] for rel in rel_trial_labels}
    rel_trial_blocks = {}

    for switch_idx in type_indices:
        for rel in rel_trial_labels:
            idx = switch_idx + rel
            if 0 <= idx < len(df_trials):
                t_info = df_trials.iloc[idx]
                if rel not in rel_trial_blocks:
                    rel_trial_blocks[rel] = t_info['block']

                trial_sig = zscore[(zscore['trial'] == t_info['trial']) & (zscore['port'] == 'bg')]
                if not trial_sig.empty:
                    sig_vals = trial_sig[branch].values[:n_samples]
                    if len(sig_vals) == n_samples:
                        trace_accumulator[rel].append(sig_vals)

    time_axis = np.linspace(0, 2.5, n_samples)
    for i, (rel, ax) in enumerate(zip(rel_trial_labels, axes_list)):
        if trace_accumulator[rel]:
            mean = np.mean(trace_accumulator[rel], axis=0)
            sem = stats.sem(trace_accumulator[rel], axis=0)
            block_val = rel_trial_blocks.get(rel, '0.4')
            color = low_color if block_val == '0.4' else high_color

            ax.plot(time_axis, mean, color=color, lw=st['trace_lw'])
            ax.fill_between(time_axis, mean - sem, mean + sem, color=color, alpha=0.2)

            # Shade the area between the mean trace and y = 0 over the integration window: this is the
            # DA integral (AUC of z-score above/below 0) summarized per trial in panels e and f
            if auc_window is not None:
                t_auc = np.linspace(auc_window[0], auc_window[1], 200)
                y_auc = np.interp(t_auc, time_axis, mean)
                ax.fill_between(t_auc, y_auc, 0, color=color, alpha=auc_alpha, lw=0, zorder=0)

            # (3) Horizontal dashed line at y=0
            ax.axhline(0, color='black', linestyle='--', alpha=0.3, lw=st['zero_lw'])

            # Reward Markers (Blue/Grey dashed)
            if block_val == '0.8':
                for t in [1.25, 2.5]: ax.axvline(t, color='blue', linestyle='--', alpha=0.5, lw=st['ref_lw'])
            else:
                ax.axvline(1.25, color='grey', linestyle='--', alpha=0.5, lw=st['ref_lw'])
                ax.axvline(2.5, color='blue', linestyle='--', alpha=0.5, lw=st['ref_lw'])

        # (1) Remove spines, ticks, and labels
        ax.set_ylim(ylim)
        ax.set_xlim(0.75, 2.6)  # Slightly wider for labels
        ax.axis('off')

        # Trial labels
        ax.text(0.75, ylim[1] - 0.2, f"Trial {rel}", fontsize=st['trial_fs'], fontweight='bold', va='top')

        # (4) Scale bars (Top-most subplot only)
        if i == 0:
            # 0.25s horizontal bar, 1 z-score vertical bar
            # Coordinates in data units
            # the bar may extend above the panel into the gap below the schematic, so it is not clipped
            bar_x, bar_y = 2.2, ylim[1] + scalebar_raise
            ax.plot([bar_x, bar_x + 0.25], [bar_y-2, bar_y-2], color='black', lw=st['scalebar_lw'],
                    clip_on=False)  # 0.25s
            ax.plot([bar_x, bar_x], [bar_y, bar_y-2], color='black', lw=st['scalebar_lw'], clip_on=False)  # 2 z-score
            ax.text(bar_x + 0.12, bar_y - 2.15, "0.25 s", ha='center', va='top', fontsize=st['scalebar_fs'])
            ax.text(bar_x - 0.01, bar_y - 0.9, "2 z-score", va='center', ha='right', fontsize=st['scalebar_fs'], rotation=90)

        # Bottom-most subplot: Add the reward timing labels
        if i == 4:
            # placed a fixed distance (in points) below the axes, so it does not depend on the panel height
            for t_lab in [1.25, 2.5]:
                ax.annotate(f'{t_lab:g} s', xy=(t_lab, 0), xycoords=('data', 'axes fraction'),
                            xytext=(0, -2), textcoords='offset points', ha='center', va='top', fontsize=st['time_fs'])


def block_reversal_population_summary(df, transition_type='LowToHigh', axes=None, style=None):
    """
    Plots a population summary of DA integrals across block reversals.
    """
    st = STYLE_3COL if style is None else style
    target_col = '1.25 sec'
    df = df.copy()

    # CRITICAL: Convert string blocks to floats for math operations
    df['block'] = pd.to_numeric(df['block'], errors='coerce')

    # Define transition direction magnitude
    # Low (0.4) -> High (0.8) is +0.4; High (0.8) -> Low (0.4) is -0.4
    target_magnitude = 0.4 if transition_type == 'LowToHigh' else -0.4

    reversal_data = []

    # 1. Group by animal and session
    for (animal, session), sess_df in df.groupby(['animal', 'session']):
        # Average across hemispheres for each trial in this specific session
        sess_summary = sess_df.groupby('trial').agg({
            target_col: 'mean',
            'block': 'first'
        }).sort_index().reset_index()

        # Identify reversal points now that block is numeric
        sess_summary['block_change'] = sess_summary['block'].diff()
        reversal_indices = sess_summary[sess_summary['block_change'] == target_magnitude].index

        for rev_idx in reversal_indices:
            # Look ahead to find the next block change or the end of the session
            future_trials = sess_summary.iloc[rev_idx:]
            next_changes = future_trials[future_trials['block'].diff() != 0].index.tolist()

            # If a next change is found, that marks the boundary
            # (Note: index 0 of next_changes is the current reversal, so we look for index 1)
            end_idx = next_changes[1] if len(next_changes) > 1 else sess_summary.index[-1]

            # Slice from trial -2 up to the determined end (clipping at +7 for plot clarity)
            start_slice = max(0, rev_idx - 2)
            end_slice = min(end_idx + 1, rev_idx + 6)

            block_slice = sess_summary.loc[start_slice:end_slice - 1].copy()
            # Align trials so the first trial of the new block is index 0
            block_slice['rel_trial'] = np.arange(len(block_slice)) - (rev_idx - start_slice)
            block_slice['animal'] = animal
            block_slice['session'] = session
            reversal_data.append(block_slice)

    if not reversal_data:
        print(f"No {transition_type} transitions found.")
        return

    full_rev_df = pd.concat(reversal_data, ignore_index=True)

    # 2. Aggregation for Swarm: Session-level means per relative trial
    session_summary = full_rev_df.groupby(['animal', 'session', 'rel_trial'])[target_col].mean().reset_index()

    # 3. Plotting
    if axes is None:
        fig, axes = plt.subplots(1, 1, figsize=(10, 4))
        return_handle = True
    else:
        fig = None
        return_handle = False

    # Grey Boxplot for Median and IQR
    sns.boxplot(data=session_summary, x='rel_trial', y=target_col,
                showfliers=False, width=0.8, color='lightgrey', notch=True, linewidth=st['box_lw'],
                boxprops=dict(alpha=0.4), medianprops={'linewidth': st['median_lw'], 'color': 'black'}, ax=axes)

    # Swarmplot colored by Animal
    animal_order = ['SZ036', 'SZ037', 'SZ038', 'SZ039', 'SZ042', 'SZ043', 'RK007', 'RK008']
    sns.swarmplot(data=session_summary, x='rel_trial', y=target_col,
                  hue='animal', hue_order=[a for a in animal_order if a in session_summary['animal'].unique()],
                  size=st['swarm_size'], dodge=True, linewidth=0.5, edgecolor='face', legend=False, ax=axes)
    fill_alpha = 0.5
    for collection in axes.collections:
        face_colors = collection.get_facecolors()
        face_colors[:, 3] = fill_alpha
        collection.set_facecolors(face_colors)

    # Red Grand Average line across all animals/sessions
    grand_avg = session_summary.groupby('rel_trial')[target_col].mean()
    if transition_type == 'LowToHigh':
        line_color = 'darkred'
    else:
        line_color = 'navy'
    axes.plot(np.arange(len(grand_avg)), grand_avg.values,
              color=line_color, marker='o', lw=st['mean_lw'], alpha=0.8, label='Population Mean', zorder=100)

    # Visual Guide Formatting
    if transition_type == 'LowToHigh':
        axes.set_ylim(-1.7, 3.3)
    else:
        axes.set_ylim(-2.5, 2.5)
    axes.axvline(1.5, color='black', linestyle='--', alpha=0.5)  # Line between Trial -1 and 0
    axes.axhline(0, color='black', linestyle='-', alpha=0.2)
    if return_handle:
        axes.set_title(f"Dopamine Integrals: {transition_type} Population Summary", fontweight='bold')
    axes.set_xlabel("Trial Relative to Block Reversal")
    axes.set_ylabel("Area Under Curve (Z*s)")
    # axes.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Animal")
    sns.despine()

    if return_handle:
        fig.tight_layout()
        fig.show()
        return fig, axes


def add_block_indicators(ax, transition_type, style=None):
    """
    Adds horizontal block bars at the top of the population plots.
    - LowToHigh: Low color on left, High color on right.
    - HighToLow: High color on left, Low color on right.
    """
    st = STYLE_3COL if style is None else style
    palette = sns.color_palette('Set2')
    low_color, high_color = palette[0], palette[1]

    # Define colors based on transition
    if transition_type == 'LowToHigh':
        left_color, right_color = low_color, high_color
        left_label, right_label = 'Low', 'High'
    else:
        left_color, right_color = high_color, low_color
        left_label, right_label = 'High', 'Low'

    # Get current y-limits to place the bars at the very top
    y_min, y_max = ax.get_ylim()
    # Position the bar in a thin strip at the top (e.g., top 5% of the plot)
    bar_height = (y_max - y_min) * 0.05
    bar_y_bottom = y_max - bar_height

    # Block Boundary is Trial -0.5 (between rel_trial -1 and 0)
    # Note: In the categorical swarmplot, Trial -1 is at index 1 and Trial 0 is at index 2
    # So the boundary is at x = 1.5
    boundary = 1.5

    # 1. Draw the Bars using axvspan
    # Left Bar (Trial -2 to -0.5)
    ax.axvspan(-0.5, boundary, ymin=0.95, ymax=1.0, color=left_color, alpha=0.8, zorder=0)
    # Right Bar (Trial -0.5 to end)
    ax.axvspan(boundary, 7.5, ymin=0.95, ymax=1.0, color=right_color, alpha=0.8, zorder=0)

    # 2. Add 'Low' / 'High' text overlaid on the bars
    # Using transform=ax.get_xaxis_transform() allows us to use data-x and axes-y coordinates
    text_y = 0.97  # Vertical center of the 0.95-1.0 span
    ax.text(0.5, text_y, left_label, transform=ax.get_xaxis_transform(),
            ha='center', va='center', fontweight='bold', color='white', fontsize=st['block_fs'])
    ax.text(4.5, text_y, right_label, transform=ax.get_xaxis_transform(),
            ha='center', va='center', fontweight='bold', color='white', fontsize=st['block_fs'])


def setup_axes():
    fig = plt.figure(figsize=(12, 12), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[2, 3], figure=fig)
    axes = {}

    # Updated Mapping: HL in row 0, LH in row 1
    layout = [
        ('trace_hl', 0, 0, 'a'),
        ('pop_hl', 0, 1, 'b'),
        ('trace_lh', 1, 0, 'c'),
        ('pop_lh', 1, 1, 'd')
    ]

    for key, row, col, letter in layout:
        ax = fig.add_subplot(gs[row, col])
        axes[key] = ax
        ax.text(0.0, 1.0, letter, transform=(
                ax.transAxes + ScaledTranslation(-20 / 72, +7 / 72, fig.dpi_scale_trans)),
                fontsize=16, va='bottom', fontfamily='sans-serif', weight='bold')

    return fig, axes


def setup_axes_v2():
    """
    Sets up a composite figure:
    - Left Column: Nested 6x1 grids for individual trial traces.
    - Right Column: Single axes for population summaries.
    - Ratio: 2:3 width ratio; High-to-Low on top, Low-to-High on bottom.
    """
    fig = plt.figure(figsize=(12, 12), dpi=300)
    # Increase hspace slightly to give the nested grids room to breathe
    gs_main = gridspec.GridSpec(2, 2, width_ratios=[2, 3], figure=fig, hspace=0.4, wspace=0.18)

    axes = {}
    layout_info = [
        ('lh', 0, 'a', 'b'),  # Row 0
        ('hl', 1, 'c', 'd')  # Row 1
    ]

    for prefix, row_idx, let_trace, let_pop in layout_info:
        # Create population axis first to act as the vertical anchor
        ax_pop = fig.add_subplot(gs_main[row_idx, 1])
        axes[f'pop_{prefix}'] = ax_pop

        # Use 6 rows: index 0 is Trial -1, index 1 is the SPACER, 2-5 are Trials 0-3
        # height_ratios: [Trial-1, GAP, T0, T1, T2, T3]
        gs_nested = gs_main[row_idx, 0].subgridspec(6, 1, hspace=0.1,
                                                    height_ratios=[1, 0.2, 1, 1, 1, 1])

        trace_axes_list = []
        grid_indices = [0, 2, 3, 4, 5]  # Skipping index 1 to create the gap

        for i, g_idx in enumerate(grid_indices):
            ax = fig.add_subplot(gs_nested[g_idx, 0])
            trace_axes_list.append(ax)
            ax.axis('off')  # Cleaner for vertical stacks

        axes[f'trace_{prefix}'] = trace_axes_list

    # Re-apply letters manually for clarity in nested structure
    for key, letter in [('trace_lh', 'a'), ('pop_lh', 'b'), ('trace_hl', 'c'), ('pop_hl', 'd')]:
        target = axes[key][0] if isinstance(axes[key], list) else axes[key]
        target.text(0.0, 1.0, letter, transform=(
                target.transAxes + ScaledTranslation(-25 / 72, +10 / 72, fig.dpi_scale_trans)),
                    fontsize=16, fontweight='bold', va='bottom', fontfamily='sans-serif')

    return fig, axes

def setup_axes_v3():
    """
        Sets up a 3-column composite figure (2:2:3 ratio):
        - Col 0 & 1: Schematic (top) and Trace Stack (bottom).
        - Col 2: Population LH (top) and Population HL (bottom).
        Lettering: a-f sequence.
        """
    fig = plt.figure(figsize=(12, 8), dpi=300)

    # 1. Primary Grid: Two main blocks
    # Block 1 (Cols 0 & 1 combined): Width 4
    # Block 2 (Col 2): Width 3
    # wspace here defines the WIDE gap between the traces and the population
    gs_base = gridspec.GridSpec(1, 2, width_ratios=[4, 3], figure=fig, wspace=0.2)

    # 2. Split the first block into two columns for LH and HL
    # wspace here defines the TIGHT gap between the two trace columns
    gs_trace_cols = gs_base[0, 0].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.2)

    # 3. Split the second block into two rows for Population
    gs_pop_col = gs_base[0, 1].subgridspec(2, 1, hspace=0.3)

    axes = {}

    # Setup Population Summaries (Right-most column)
    axes['pop_lh'] = fig.add_subplot(gs_pop_col[0, 0])
    axes['pop_hl'] = fig.add_subplot(gs_pop_col[1, 0])

    # Setup Traces (Left and Middle columns)
    col_configs = [(0, 'lh'), (1, 'hl')]  # LH in Col 0, HL in Col 1

    for col_idx, prefix in col_configs:
        # Schematic vs. traces height ratio: 1.4:5 makes the slot tall enough for the cropped (~1.9:1)
        # schematic to span the full column width, so a/b and c/d share left and right edges
        gs_col_internal = gs_trace_cols[0, col_idx].subgridspec(2, 1, height_ratios=[1.4, 5], hspace=0.2)

        # Schematic Anchor
        ax_sch = fig.add_subplot(gs_col_internal[0, 0])
        ax_sch.axis('off')
        axes[f'schematic_{prefix}'] = ax_sch

        # Trace Stack (6 slots for Trial -1 vs Trial 0 gap)
        gs_stack = gs_col_internal[1, 0].subgridspec(6, 1, hspace=0.15, height_ratios=[1, 0.4, 1, 1, 1, 1])

        trace_list = []
        for i, g_idx in enumerate([0, 2, 3, 4, 5]):
            ax = fig.add_subplot(gs_stack[g_idx, 0])
            ax.axis('off')
            trace_list.append(ax)
        axes[f'trace_{prefix}'] = trace_list

    # 4. Lettering a-f
    letter_mapping = [
        (axes['schematic_lh'], 'A'), (axes['trace_lh'][0], 'B'),
        (axes['schematic_hl'], 'C'), (axes['trace_hl'][0], 'D'),
        (axes['pop_lh'], 'E'), (axes['pop_hl'], 'F')
    ]

    for ax, let in letter_mapping:
        ax.text(0.0, 1.0, let, transform=(
                ax.transAxes + ScaledTranslation(-25 / 72, +10 / 72, fig.dpi_scale_trans)),
                fontsize=16, fontweight='bold', va='bottom')

    return fig, axes


def setup_axes_2col(fig_width=9, schematic_aspect=1.98):
    """
    Two-column layout, same width as elife_fig1 (9 in):
        left column  : A schematic (low -> high), B trace stack, E population summary (low -> high)
        right column : C schematic (high -> low), D trace stack, F population summary (high -> low)
    All panels in a column share the same left and right edges. Sizes are set in inches (rows below), and the
    figure height is their sum, so text and lines keep their physical size (pt) whatever the layout.
    schematic_aspect: width / height of the cropped schematic PNGs (~1.98); the schematic row is made just tall
                      enough for the image to fill the full column width.
    Returns (fig, axes) with the same keys as setup_axes_v3.
    """
    # --- horizontal (in) ---
    left, col_gap, right = 0.75, 0.85, 0.15  # left / col_gap leave room for E's / F's y-axis label and ticks
    col_w = (fig_width - left - col_gap - right) / 2
    col_x0 = [left, left + col_w + col_gap]

    # --- vertical (in), top to bottom ---
    top = 0.30  # room for the A/C letters
    schem_h = col_w / schematic_aspect
    gap_schem_trace = 0.35  # room for the B/D letters
    trace_h, trace_sep, trace_gap_after_first = 0.62, 0.06, 0.25  # Trial -1, gap, Trials 0-3
    below_trace = 0.75  # reward-time labels + 'Time since Entering Context Port (s)'
    gap_trace_pop = 0.25  # room for the E/F letters
    pop_h = 2.6
    bottom = 0.55  # x tick labels + x-axis label
    stack_h = 5 * trace_h + trace_gap_after_first + 3 * trace_sep
    fig_height = top + schem_h + gap_schem_trace + stack_h + below_trace + gap_trace_pop + pop_h + bottom

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=300)

    def _add(x0, y_top, w, h):
        """Adds an axes from inch coordinates measured from the top-left corner of the figure."""
        return fig.add_axes([x0 / fig_width, 1 - (y_top + h) / fig_height, w / fig_width, h / fig_height])

    axes = {}
    for prefix, x0 in zip(['lh', 'hl'], col_x0):
        y = top
        ax_sch = _add(x0, y, col_w, schem_h)
        ax_sch.axis('off')
        axes[f'schematic_{prefix}'] = ax_sch
        y += schem_h + gap_schem_trace

        trace_list = []
        for i in range(5):
            ax = _add(x0, y, col_w, trace_h)
            ax.axis('off')
            trace_list.append(ax)
            y += trace_h + (trace_gap_after_first if i == 0 else trace_sep)
        axes[f'trace_{prefix}'] = trace_list
        y += -trace_sep + below_trace + gap_trace_pop

        axes[f'pop_{prefix}'] = _add(x0, y, col_w, pop_h)

    # lettering: same size / offset as elife_fig1
    letter_mapping = [
        (axes['schematic_lh'], 'A'), (axes['trace_lh'][0], 'B'), (axes['pop_lh'], 'E'),
        (axes['schematic_hl'], 'C'), (axes['trace_hl'][0], 'D'), (axes['pop_hl'], 'F'),
    ]
    for ax, let in letter_mapping:
        ax.text(0.0, 1.0, let, transform=(
                ax.transAxes + ScaledTranslation(-20 / 72, +7 / 72, fig.dpi_scale_trans)),
                fontsize='large', va='bottom', fontfamily='sans-serif', weight='bold')

    return fig, axes


def main(layout='2col', save_fig=True, schematic='code'):
    """
    layout: '2col' -> setup_axes_2col (9 in wide, Fig. 1 text/line sizes), saved as elife_fig2_2col_layout.*
            '3col' -> setup_axes_v3 (original 12 in wide layout), saved as elife_fig2.*
    schematic: 'code' -> panels A/C drawn with draw_block_reversal_schematic (font sizes follow the style)
               'image' -> the BioRender PNGs in elife_tables_and_figures
    """
    if layout == '2col':
        fig, axes = setup_axes_2col()
        style = STYLE_FIG1
    else:
        fig, axes = setup_axes_v3()
        style = STYLE_3COL

    # --- Schematics (panels a and c) ---
    if schematic == 'code':
        # window colour matches the population-mean line of the same transition (E: red, F: navy)
        for prefix, trans_type, win_color in [('lh', 'LowToHigh', 'darkred'), ('hl', 'HighToLow', 'navy')]:
            draw_block_reversal_schematic(axes[f'schematic_{prefix}'], trans_type, fontsize=style['schem_fs'],
                                          title_fontsize=style['schem_title_fs'], window_color=win_color)
    else:
        add_schematics(axes, 'Low to High Block Transition.png', 'High to Low Block Transition.png')

    # --- Example Session Traces ---
    animal_str = 'SZ036'
    session_name = '2024-01-13T20_50'
    zscore = load_session_dataframe(animal_str, 'zscore', session_long_name=session_name,
                                    file_format='parquet')
    pi_events = load_session_dataframe(animal_str, 'pi_events_processed', session_long_name=session_name,
                                       file_format='parquet')
    # average_traces_block_reversal_example_session(zscore, pi_events, trans_type='LowToHigh', fs=40, ax=axes['trace_lh'])
    # average_traces_block_reversal_example_session(zscore, pi_events, trans_type='HighToLow', fs=40, ax=axes['trace_hl'])
    vertical_traces_block_reversal_example(zscore, pi_events, 'LowToHigh', axes_list=axes['trace_lh'], ylim=(-1.2, 5.5),
                                           style=style)
    vertical_traces_block_reversal_example(zscore, pi_events, 'HighToLow', axes_list=axes['trace_hl'], ylim=(-2.7, 4.0),
                                           style=style)

    # --- Summary Plot ---
    animal_ids = ["SZ036", "SZ037", "SZ038", "SZ039", "SZ042", "SZ043"]
    # animal_ids=["SZ036"]
    master_df1 = load_dataframes_for_animal_summary(animal_ids, 'DA_integrals_vs_trial',
                                                    day_0='2023-11-30', hemisphere_qc=1,
                                                    file_format='parquet')

    animal_ids = ["RK007", "RK008"]
    master_df2 = load_dataframes_for_animal_summary(animal_ids, 'DA_integrals_vs_trial',
                                                    day_0='2025-06-17', hemisphere_qc=1,
                                                    file_format='parquet')
    df = pd.concat([master_df1, master_df2], ignore_index=True)
    block_reversal_population_summary(df, transition_type='LowToHigh', axes=axes['pop_lh'], style=style)
    block_reversal_population_summary(df, transition_type='HighToLow', axes=axes['pop_hl'], style=style)

    # Add the new Block Indicator Bars
    add_block_indicators(axes['pop_lh'], 'LowToHigh', style=style)
    add_block_indicators(axes['pop_hl'], 'HighToLow', style=style)

    for ax_key in ['pop_lh', 'pop_hl']:
        curr_y = axes[ax_key].get_ylim()
        axes[ax_key].set_ylim(curr_y[0], curr_y[1] * 1.1)

    if layout == '2col':
        # each column ends in its own population panel, so both keep their x-axis label;
        # the time axis label sits a fixed distance below the reward-time labels of the last trace
        for prefix in ['lh', 'hl']:
            last_ax = axes[f'trace_{prefix}'][-1]
            last_ax.annotate('Time since Entering Context Port (s)', xy=(0.5, 0), xycoords='axes fraction',
                             xytext=(0, -20), textcoords='offset points', ha='center', va='top')
        out_name = 'elife_fig2_2col_layout'
        savefig_kws = dict(dpi=300)  # no bbox_inches='tight': keeps the figure exactly 9 in wide, like Fig. 1
    else:
        # --- Refinement: Remove redundant Row 0 X-labels ---
        axes['pop_lh'].set_xlabel('')

        # --- Manual Labelling ---
        # Add time labels to bottom of columns 0 and 1
        for prefix in ['lh', 'hl']:
            last_ax = axes[f'trace_{prefix}'][-1]
            last_ax.text(0.5, -0.35, 'Time since Entering Context Port (s)',
                         transform=last_ax.transAxes, ha='center', va='top', fontsize=8)

        # --- Layout Refinement ---
        plt.tight_layout()
        out_name = 'elife_fig2'
        savefig_kws = dict(dpi=300, bbox_inches='tight')

    # --- Save Figure ---
    if save_fig:
        save_dir = os.path.join(config.MAIN_DATA_ROOT, config.PAPER_OUTPUT_SUBDIR)
        os.makedirs(save_dir, exist_ok=True)
        # 300 DPI PNG plus a vector PDF, matching elife_fig1
        for ext in ['png', 'pdf']:
            save_path = os.path.join(save_dir, f"{out_name}.{ext}")
            plt.savefig(save_path, **savefig_kws)
            print(f"Composite figure successfully saved to: {save_path}")

    plt.show()


if __name__ == '__main__':
    main(layout='2col')