"""Recreate all six paper figures from the single saved plot_data.npz file.

Plot equations, layouts and palettes are extracted from the original plotting
functions. No simulation, regression, calibration or scoring is performed.
"""
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from types import SimpleNamespace
import argparse
import json
import statistics
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parent
ARCHIVE = None
FIGURES = None

@contextmanager
def overview_data():
    yield {key: ARCHIVE['overview_' + key] for key in
           ('B_true','B_hat','adj','time','validation','validation_reconstruction','selected_nodes')}

@contextmanager
def case_data(code):
    yield {key: ARCHIVE[code + '_' + key] for key in ('B','P','adj')}

def read_csv(path):
    return json.loads(str(ARCHIVE['topology_json' if 'fig4_topology' in path else 'methods_json']))

def save(fig, stem, root=None):
    output = FIGURES / (stem + '.pdf')
    fig.savefig(output, bbox_inches='tight', pad_inches=.06,
                metadata={'Title':stem,'Author':'NetworkSINDy'})
    plt.close(fig)
    return output



SYNTHETIC_COLORS = {'ER_homo': '#667F9F', 'Schultz_hetero': '#B9696B'}
NODE_COLORS = ('#2F5D7E', '#E39C45', '#4E8B7A', '#9976A8', '#B74F58')
SCORE_CMAP = LinearSegmentedColormap.from_list('recovery_green', ('#F3F7F4', '#B7D2C5', '#4E8B7A', '#285447'))
CODES = tuple((f'1-HV-{kind}--{scenario}-sw' for kind in ('mixed', 'urban') for scenario in range(3)))

def style():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold', 'mathtext.sf': 'Times New Roman', 'mathtext.tt': 'Times New Roman', 'mathtext.cal': 'Times New Roman:italic', 'mathtext.fallback': 'stix', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5, 'axes.titlepad': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#66717B', 'axes.linewidth': 0.65, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})

def figure_title(fig, title):
    """Give every exported figure an overall title, above its panel titles."""
    fig.suptitle(title, x=0.5, y=0.995, fontsize=11.5, fontweight='normal')

def decorate(ax, title, *, log=False):
    ax.set_title(title, loc='left', fontweight='normal')
    ax.grid(axis='y', color='#D8DFE3', linewidth=0.55)
    ax.set_axisbelow(True)
    if log:
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())

def build_overview(root=ROOT, *, compact=False):
    """Build the overview from archived data, with an optional compact layout."""
    root = Path(root)
    style()
    with overview_data() as data:
        truth, estimate, adjacency = (data['B_true'], data['B_hat'], data['adj'])
        time, actual, predicted = (data['time'], data['validation'], data['validation_reconstruction'])
        nodes = data['selected_nodes']
    graph = nx.from_numpy_array(adjacency)
    positions = nx.spring_layout(graph, seed=11, iterations=250)
    learned = nx.from_numpy_array((np.abs(estimate) > 0.001).astype(int))
    fig = plt.figure(figsize=(7.2, 3.1 if compact else 3.9))
    figure_title(fig, 'NetworkSINDy: topology inference from dynamics')
    grid = fig.add_gridspec(1, 3, width_ratios=(1.32, 1.52, 1.32), left=0.015, right=0.99, top=0.84 if compact else 0.81, bottom=0.31 if compact else 0.37, wspace=0.17)
    left, middle, right = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for ax, network, color, edge in ((left, graph, '#CED5DA', '#55636C'), (right, learned, '#8DB8A7', '#4E8B7A')):
        nx.draw_networkx_edges(network, pos=positions, ax=ax, edge_color=edge, width=0.45, alpha=0.48)
        nx.draw_networkx_nodes(network, pos=positions, ax=ax, node_color=color, node_size=22, linewidths=0.25, edgecolors='white')
        ax.set_axis_off()
        ax.margins(0.035)
    left.set_title('(a) True network', pad=12)
    right.set_title('(c) Learned network', pad=12)
    for node, color in zip(nodes, NODE_COLORS):
        middle.plot(time, actual[:, 2 * node + 1], color=color, lw=1.1)
        middle.plot(time, predicted[:, 2 * node + 1], color=color, ls=(0, (4, 2)), lw=1.0)
    middle.set_title('(b) Trajectory comparison', pad=12)
    middle.set(xlabel='Time', ylabel='Frequency $\\omega_i$')
    middle.grid(alpha=0.18)
    style_legend = middle.legend(handles=[Line2D([], [], color='#333333', label='True'), Line2D([], [], color='#333333', ls='--', label='Inferred')], frameon=False, loc='lower right' if compact else 'upper right', fontsize=7.0 if compact else 7.5, handlelength=2)
    middle.add_artist(style_legend)
    node_handles = [Line2D([], [], color=color, lw=1.4, label=f'Node {int(node)}') for node, color in zip(nodes, NODE_COLORS)]
    if compact:
        middle.legend(handles=node_handles, loc='upper right', ncol=2, frameon=False, fontsize=6.8, handlelength=1.1, columnspacing=0.7, handletextpad=0.35, borderaxespad=0.35, labelspacing=0.25)
    else:
        middle.legend(handles=node_handles, loc='upper center', bbox_to_anchor=(0.5, -0.31), ncol=3, frameon=False, fontsize=7.5, handlelength=1.2, columnspacing=0.8, handletextpad=0.4, borderaxespad=0)
    flow = fig.add_axes([0.025, 0.015, 0.95, 0.16] if compact else [0.025, 0.012, 0.95, 0.13])
    flow.set(xlim=(-0.015, 1.02), ylim=(0, 1))
    flow.axis('off')
    boxes = [(0.0, 'Observations', '$\\theta(t),\\;\\omega(t)$'), (0.258, 'Interaction library', '$\\sin(\\theta_j-\\theta_i)$'), (0.516, 'NetworkSINDy', 'Sparse regression'), (0.774, 'Network inference', 'Topology and weights $\\widehat B$')]
    for x, title, label in boxes:
        flow.add_patch(FancyBboxPatch((x + 0.005, 0.13), 0.216, 0.71, boxstyle='round,pad=0.009,rounding_size=0.025', linewidth=0.75, edgecolor='#8AA4AE', facecolor='#F0F6F7'))
        flow.text(x + 0.113, 0.61, title, ha='center', va='center', fontsize=8)
        flow.text(x + 0.113, 0.33, label, ha='center', va='center', fontsize=7.5)
    for start in (0.226, 0.484, 0.742):
        flow.annotate('', xy=(start + 0.033, 0.49), xytext=(start, 0.49), arrowprops=dict(arrowstyle='-|>', color='#52717C', lw=1))
    return fig

def plot_synthetic_recovery(root=ROOT):
    """Combine the former topology and edge-weight figures in a 2+3 layout."""
    root = Path(root)
    style()
    raw = pd.DataFrame(json.loads(str(ARCHIVE['synthetic_json'])))
    for key in ('n', 'specificity', 'recall', 'precision', 'f1', 'relative_frobenius_edges'):
        raw[key] = pd.to_numeric(raw[key])
    assert len(raw) == 400 and raw.fit_ok.astype(str).str.lower().eq('true').all()
    fig = plt.figure(figsize=(7.2, 4.9))
    figure_title(fig, 'Synthetic networks: topology and coupling recovery')
    grid = fig.add_gridspec(2, 6, left=0.085, right=0.985, bottom=0.16, top=0.86, wspace=1.5, hspace=0.65)
    axes = [fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:]), fig.add_subplot(grid[1, :2]), fig.add_subplot(grid[1, 2:4]), fig.add_subplot(grid[1, 4:])]
    metrics = ('specificity', 'recall', 'precision', 'f1', 'relative_frobenius_edges')
    titles = ('Specificity', 'Recall', 'Precision', 'F1', 'Weight error')
    handles = []
    for mode, label in (('ER_homo', 'ER: homogeneous'), ('Schultz_hetero', 'Schultz: heterogeneous')):
        color, marker = (SYNTHETIC_COLORS[mode], 'o')
        grouped = raw[raw['mode'].eq(mode)].groupby('n')
        assert grouped.size().eq(20).all()
        for ax, metric in zip(axes, metrics):
            values = grouped[metric].agg(['mean', 'std'])
            ax.errorbar(values.index, values['mean'], yerr=values['std'], color=color, marker=marker, markersize=3.3, lw=1.15, capsize=1.7, elinewidth=0.65, capthick=0.65, label=label)
        handles.append(Line2D([], [], color=color, marker=marker, lw=1.2, markersize=4, label=label))
    for index, (ax, title) in enumerate(zip(axes, titles)):
        decorate(ax, f'({chr(97 + index)}) {title}')
        ax.set(xlabel='Number of nodes', xlim=(12, 208))
        ax.set_xticks([20, 60, 100, 140, 200] if index < 2 else [20, 100, 200])
        if index < 4:
            lower = (0.84, 0.94, 0.6, 0.72)[index]
            ax.set_ylim(lower, 1.025)
            ax.set_ylabel('Score')
        else:
            ax.set_ylim(bottom=0)
            ax.set_ylabel('$E_{\\mathrm{edge}}$')
    fig.legend(handles=handles, ncol=2, loc='lower center', frameon=False, bbox_to_anchor=(0.5, 0))
    return save(fig, 'fig02_synthetic_recovery', root)

GENERATION = '#EBC28D'
CONSUMPTION = '#AFCADA'
NEUTRAL = '#D6DADC'
WEIGHT_CMAP = LinearSegmentedColormap.from_list('coupling_strength', ['#B8CAC0', '#6D9A86', '#2D6651', '#153E2D'])

def load_case(root, code):
    """Build a simple graph from archived adjacency, preserving all true edges."""
    path = Path(root) / 'data/formal/simbench_baseline' / f'{code}_truth.npz'
    with case_data(code) as saved:
        coupling = saved['B'].copy()
        adjacency = saved['adj'].astype(bool)
        injection = saved['P'].copy()
    if coupling.shape != adjacency.shape or coupling.shape != (len(injection),) * 2:
        raise ValueError(f'Invalid network dimensions: {code}')
    if not np.isfinite(coupling).all() or not np.isfinite(injection).all() or (not np.allclose(coupling, coupling.T)) or (not np.array_equal(adjacency, adjacency.T)) or np.diag(adjacency).any():
        raise ValueError(f'Invalid undirected truth: {code}')
    graph = nx.Graph()
    graph.add_nodes_from(range(len(injection)))
    i, j = np.where(np.triu(adjacency, 1))
    if np.any(coupling[i, j] <= 0):
        raise ValueError(f'A true edge has nonpositive weight: {code}')
    graph.add_weighted_edges_from(zip(i.tolist(), j.tolist(), coupling[i, j].tolist()))
    return (graph, coupling, injection)

def graph_statistics(code, graph, coupling, injection):
    edges = list(graph.edges())
    weights = np.array([coupling[i, j] for i, j in edges])
    components = nx.number_connected_components(graph)
    return dict(code=code, nodes=len(graph), edges=len(edges), components=components, independent_cycles=len(edges) - len(graph) + components, bridges=len(list(nx.bridges(graph))), leaves=sum((degree == 1 for _, degree in graph.degree())), max_degree=max(dict(graph.degree()).values()), mean_degree=2 * len(edges) / len(graph), weight_min=float(weights.min()), weight_max=float(weights.max()), weight_mean=float(weights.mean()), weight_cv=float(weights.std(ddof=0) / weights.mean()), true_edges_at_most_005=int((weights <= 0.05).sum()), positive_injections=int((injection > 1e-12).sum()), negative_injections=int((injection < -1e-12).sum()))

def positions(graph):
    layout = nx.kamada_kawai_layout(graph, weight=None)
    nodes = list(graph)
    points = np.array([layout[node] for node in nodes])
    points -= points.mean(axis=0)
    _, axes = np.linalg.eigh(points.T @ points)
    major = axes[:, -1]
    if major[0] < 0:
        major = -major
    rotation = np.column_stack([major, [-major[1], major[0]]])
    points = points @ rotation
    return dict(zip(nodes, points))

def draw_network(ax, graph, coupling, injection, norm, labels=False):
    layout = positions(graph)
    weights = np.array([coupling[i, j] for i, j in graph.edges()])
    colors = [GENERATION if value > 1e-12 else CONSUMPTION if value < -1e-12 else NEUTRAL for value in injection]
    collection = nx.draw_networkx_edges(graph, layout, ax=ax, edge_color=weights, edge_cmap=WEIGHT_CMAP, edge_vmin=norm.vmin, edge_vmax=norm.vmax, width=0.85 + 1.7 * norm(weights), alpha=0.9)
    collection.set_norm(norm)
    collection.set_cmap(WEIGHT_CMAP)
    collection.set_array(weights)
    nx.draw_networkx_nodes(graph, layout, ax=ax, node_color=colors, node_size=120 if labels else 32, linewidths=0.55, edgecolors='white')
    if labels:
        nx.draw_networkx_labels(graph, layout, ax=ax, font_size=6.7, font_family='Times New Roman', font_color='#25313A')
    ax.set_aspect('equal', adjustable='datalim')
    ax.margins(0.075)
    ax.axis('off')

original = SimpleNamespace(plt=plt, style=style, CODES=CODES, load_case=load_case, draw_network=draw_network, graph_statistics=graph_statistics, GENERATION=GENERATION, CONSUMPTION=CONSUMPTION, NEUTRAL=NEUTRAL, WEIGHT_CMAP=WEIGHT_CMAP)
CODE=CODES[0]

def build_example(root=ROOT, *, compact=False):
    """Keep all original edges, injection colours, layout and colour normalisation."""
    original.style()
    cases = {code: original.load_case(root, code) for code in original.CODES}
    all_weights = np.concatenate([np.array([b[i, j] for i, j in g.edges()]) for g, b, _ in cases.values()])
    norm = LogNorm(vmin=all_weights.min(), vmax=all_weights.max())
    graph, coupling, injection = cases[CODE]
    fig = original.plt.figure(figsize=(3.8, 2.05) if compact else (4.3, 2.9))
    ax = fig.add_axes([0.005, 0.12, 0.81, 0.875] if compact else [0.025, 0.29, 0.95, 0.57])
    original.draw_network(ax, graph, coupling, injection, norm, labels=False)
    ax.margins(0.035 if compact else 0.055)
    if not compact:
        fig.suptitle('SimBench mixed scenario 0 (M0)', y=0.975, fontsize=10.5)
    bar_ax = fig.add_axes([0.84, 0.22, 0.021, 0.68] if compact else [0.19, 0.195, 0.62, 0.027])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=original.WEIGHT_CMAP), cax=bar_ax, orientation='vertical' if compact else 'horizontal')
    bar.set_label('Normalized $B_{ij}$' if compact else 'Normalized coupling $B_{ij}$ (log scale)', fontsize=8, labelpad=2)
    bar.ax.tick_params(labelsize=7.5, pad=2, length=2.5)
    handles = [Line2D([], [], color='white', marker='o', markerfacecolor=color, markeredgecolor='white', markersize=6, label=label) for color, label in ((original.GENERATION, 'Net generation ($P_i>0$)'), (original.CONSUMPTION, 'Net consumption ($P_i<0$)'))]
    if np.any(np.abs(injection) <= 1e-12):
        handles.append(Line2D([], [], color='white', marker='o', markerfacecolor=original.NEUTRAL, markersize=6, label='$P_i=0$'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.45, 0.05) if compact else (0.5, 0.005), ncol=len(handles), frameon=False, fontsize=7.5, columnspacing=1, handletextpad=0.25, handlelength=1)
    return (fig, original.graph_statistics(CODE, graph, coupling, injection))

METHODS = ('NetworkSINDy', 'OLS', 'Schmidt')
COLORS = {'NetworkSINDy': '#4E8B7A', 'OLS': '#E39C45', 'Schmidt': '#2F5D7E'}
NOISES = (0, 0.001, 0.005, 0.01, 0.05, 0.1)
AMPLITUDES = (0.01, 0.05, 0.1, 0.5, 1)
CASES = (('M0', '1-HV-mixed--0-sw', 64, 64), ('M1', '1-HV-mixed--1-sw', 94, 94), ('M2', '1-HV-mixed--2-sw', 114, 114), ('U0', '1-HV-urban--0-sw', 82, 90), ('U1', '1-HV-urban--1-sw', 100, 108), ('U2', '1-HV-urban--2-sw', 120, 128))

def number(value: str | float) -> float:
    return float(value) if value not in ('', None) else math.nan

def plotting_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for filename in ('times.ttf', 'timesbd.ttf', 'timesbi.ttf', 'timesi.ttf'):
        font_manager.fontManager.addfont(str(Path('C:/Windows/Fonts') / filename))
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#7C888F', 'axes.labelcolor': '#182A35', 'xtick.color': '#263A46', 'ytick.color': '#263A46', 'grid.color': '#D8DFE3', 'grid.linewidth': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    return plt

def save_figure(fig, name: str) -> None:
    fig.savefig(FIGURES / name, bbox_inches='tight', pad_inches=0.1, metadata={'Title': name, 'Author': 'NetworkSINDy'})

def topology_figure(plt) -> None:
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    records = read_csv('networksindy_tables/fig4_topology_data.csv')
    records = [r for r in records if r['code'] == '1-HV-urban--2-sw']
    cmap = LinearSegmentedColormap.from_list('sg_topology', ['#F3F7F4', '#B7D2C5', '#4E8B7A', '#285447'])
    cmap.set_bad('#E4E8EA')
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.0), layout='constrained')
    for ax, key, title in zip(axes.flat, ('specificity', 'recall', 'precision', 'f1'), ('(a) Specificity', '(b) Recall', '(c) Precision', '(d) F1')):
        z = np.array([[number(next((r for r in records if float(r['noise']) == noise and float(r['delta_omega']) == amp))[key]) for noise in NOISES] for amp in AMPLITUDES])
        im = ax.imshow(z, cmap=cmap, vmin=0, vmax=1, origin='lower', aspect='auto')
        ax.set_xticks(range(6), [f'{x:g}' for x in NOISES])
        ax.set_yticks(range(5), [f'{x:g}' for x in AMPLITUDES])
        ax.set_xlabel('Observation noise $\\epsilon$')
        ax.set_ylabel('Initial perturbation $\\delta_\\omega$')
        ax.set_title(title, loc='left')
        for iy, ix in np.ndindex(z.shape):
            v = z[iy, ix]
            ax.text(ix, iy, f'{v:.2f}' if np.isfinite(v) else '--', ha='center', va='center', color='white' if v > 0.64 else '#203A43', fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.93, pad=0.025, label='Mean score')
    fig.suptitle('SimBench topology recovery: urban scenario 2', fontsize=12)
    save_figure(fig, 'fig03_simbench_topology_sg.pdf')
    plt.close(fig)

def method_figure(plt) -> None:
    records = read_csv('summaries/table_v_new.csv')
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.8), layout='constrained')
    for ax, key, title in zip(axes, ('F1', 'AP', 'E_edge'), ('(a) F1', '(b) Average precision', '(c) True-edge weight error')):
        for method in METHODS:
            y = [float(next((r for r in records if r['method'] == method and float(r['noise']) == noise))[key]) for noise in NOISES]
            ax.plot(range(6), y, color=COLORS[method], marker='o', markersize=3.4, linewidth=1.3, label=method)
        ax.set_xticks(range(6), [f'{x:g}' for x in NOISES], rotation=35, ha='right')
        ax.set_title(title, loc='left')
        ax.set_xlabel('Observation noise $\\epsilon$')
        ax.grid(axis='y')
        ax.set_axisbelow(True)
        if key == 'E_edge':
            ax.set_yscale('log')
            ax.set_ylabel('$E_{\\mathrm{edge}}$')
        else:
            ax.set_ylim(-0.025, 1.025)
            ax.set_ylabel('Mean score')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('SimBench method comparison with calibrated SG derivatives', fontsize=12)
    save_figure(fig, 'fig05_simbench_methods_sg.pdf')
    plt.close(fig)

def timing_summary(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row['dataset'], row['group'], row['n'], row['delta_omega'], row['noise'], row['method'])
        groups.setdefault(key, []).append(row['fit_seconds'])
    output = []
    for key, values in sorted(groups.items()):
        if len(values) != 3:
            raise ValueError('Expected three serial repetitions per input and method')
        output.append(dict(zip(('dataset', 'group', 'n', 'delta_omega', 'noise', 'method'), key), median=statistics.median(values), minimum=min(values), maximum=max(values), repetitions=len(values)))
    return output

archived = SimpleNamespace(METHODS=METHODS, timing_summary=timing_summary, publication=SimpleNamespace(plotting_style=plotting_style, COLORS=COLORS, CASES=CASES))

NETWORK_STYLES = {'ER_homo': '-', 'Schultz_hetero': '--'}
NOISE_MARKERS = {0.0: 'o', 0.005: 's'}

def build_runtime(rows):
    """Use unchanged medians and min--max ranges of three serial repetitions."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, StrMethodFormatter, NullFormatter
    plt = archived.publication.plotting_style()
    summary = archived.timing_summary(rows)
    fig, (synthetic, simbench) = plt.subplots(1, 2, figsize=(7.2, 3.15))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.24, top=0.82, wspace=0.3)
    for group, linestyle in NETWORK_STYLES.items():
        for method in METHODS:
            selected = sorted((r for r in summary if r['dataset'] == 'synthetic' and r['group'] == group and (r['method'] == method)), key=lambda r: r['n'])
            x = [r['n'] for r in selected]
            line, = synthetic.plot(x, [r['median'] for r in selected], color=COLORS[method], linestyle=linestyle, marker='o', markersize=3, linewidth=1.3, label=f'{group}/{method}')
            line.set_gid(f'median:{group}:{method}')
            band = synthetic.fill_between(x, [r['minimum'] for r in selected], [r['maximum'] for r in selected], color=COLORS[method], alpha=0.15, linewidth=0)
            band.set_gid(f'range:{group}:{method}')
    synthetic.set_xticks([20, 60, 100, 140, 180, 200])
    synthetic.set_xlabel('Number of nodes')
    synthetic.set_title('(a) Synthetic networks', loc='left')
    synthetic.legend(handles=[Line2D([], [], color='#333333', lw=1.3, ls=style, label=label) for label, style in (('ER', '-'), ('Schultz', '--'))], loc='upper left', frameon=False, fontsize=8, handlelength=2.5, borderaxespad=0.4)
    for method_offset, method in zip((-0.22, 0, 0.22), METHODS):
        for noise_offset, (noise, marker) in zip((-0.055, 0.055), NOISE_MARKERS.items()):
            selected = [next((r for r in summary if r['dataset'] == 'simbench' and r['group'] == code and (r['noise'] == noise) and (r['method'] == method))) for _, code, _, _ in CASES]
            medians = np.array([r['median'] for r in selected])
            errors = np.array([medians - [r['minimum'] for r in selected], [r['maximum'] for r in selected] - medians])
            container = simbench.errorbar(np.arange(6) + method_offset + noise_offset, medians, yerr=errors, fmt=marker, color=COLORS[method], markersize=3.5, capsize=1.8, linewidth=0.85, label=f'{noise:g}/{method}')
            container.lines[0].set_gid(f'median:{noise:g}:{method}')
    simbench.set_xticks(range(6), [case[0] for case in CASES])
    simbench.set_xlim(-0.6, 5.6)
    simbench.set_xlabel('Grid case')
    simbench.set_title('(b) SimBench: $\\delta_\\omega=1$', loc='left')
    simbench.set_ylim(0.36, 8)
    simbench.legend(handles=[Line2D([], [], color='#333333', ls='none', marker=marker, markersize=4, label=f'$\\epsilon={noise:g}$') for noise, marker in NOISE_MARKERS.items()], loc='lower right', frameon=False, fontsize=8, handlelength=1, borderaxespad=0.35)
    for ax in (synthetic, simbench):
        ax.set_yscale('log')
        ax.set_ylabel('Fitting time (s)')
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    simbench.yaxis.set_major_locator(FixedLocator([0.4, 0.6, 1, 2, 4, 6]))
    simbench.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
    simbench.yaxis.set_minor_formatter(NullFormatter())
    fig.legend(handles=[Line2D([], [], color=COLORS[m], lw=1.3, label=m) for m in METHODS], loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False, fontsize=9, columnspacing=2)
    fig.suptitle('Coupling-inference runtime across benchmark networks', y=0.98, fontsize=12)
    return fig


def main(output):
    global ARCHIVE, FIGURES
    FIGURES = Path(output).resolve()
    FIGURES.mkdir(parents=True, exist_ok=False)
    with np.load(ROOT / 'plot_data.npz', allow_pickle=False) as data:
        ARCHIVE = data
        save(build_overview(ROOT, compact=True), 'fig00_networksindy_overview')
        fig, _ = build_example(ROOT, compact=True)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        nodes = fig.axes[0].collections[1]
        points = fig.axes[0].transData.transform(nodes.get_offsets())
        radius = renderer.points_to_pixels(np.sqrt(nodes.get_sizes().max()) / 2 + 1)
        network_bounds = Bbox.from_extents(points[:, 0].min() - radius,
                                          points[:, 1].min() - radius,
                                          points[:, 0].max() + radius,
                                          points[:, 1].max() + radius)
        bounds = Bbox.union([network_bounds, fig.axes[1].get_tightbbox(renderer),
                             fig.legends[0].get_window_extent(renderer)])
        bounds = bounds.transformed(fig.dpi_scale_trans.inverted()).padded(.035)
        fig.savefig(FIGURES / 'simbench_m0_topology.pdf', bbox_inches=bounds, pad_inches=0)
        plt.close(fig)
        plot_synthetic_recovery(ROOT)
        plotting_style()
        topology_figure(plt)
        method_figure(plt)
        save(build_runtime(json.loads(str(ARCHIVE['runtime_json']))), 'fig09_verified_runtime')
    print('Saved six figures to:', FIGURES)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / ('recreated_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    main(parser.parse_args().output)

