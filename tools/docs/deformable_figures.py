"""Generate the SVG figures for docs/deformable-shells.md and
docs/deformable-solvers.md.

Usage: uv run --with matplotlib --with numpy python tools/docs/deformable_figures.py
Writes docs/assets/deformable/*.svg.
"""
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use('svg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import (FancyArrowPatch, FancyBboxPatch,  # noqa: E402
                                Polygon)

OUT = Path(__file__).resolve().parents[2] / 'docs' / 'assets' / 'deformable'
TEXT = '#191919'
MUTED = '#666666'
GRID = '#e4e4e4'
# Fixed categorical order (blue, orange, aqua, yellow, magenta, green,
# violet, red).
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17',
          '#6a4ce2', '#ec4647']
BLUE, ORANGE = SERIES[0], SERIES[1]
FILL = '#cce3fd'
FILL2 = '#fde2d3'

plt.rcParams.update({
    'svg.fonttype': 'path',  # math glyphs render without fonts
    'svg.hashsalt': 'rapide',  # stable element ids between runs
    'font.family': 'sans-serif',
    'font.size': 11,
    'text.color': TEXT,
    'axes.labelcolor': TEXT,
    'axes.edgecolor': MUTED,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'mathtext.fontset': 'cm',
})


def arrow(ax, a, b, color=TEXT, style='-|>', lw=1.5, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12,
                                 color=color, lw=lw, **kw))


def bare(ax):
    ax.set_aspect('equal')
    ax.axis('off')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    stream = StringIO()
    fig.savefig(stream, format='svg', bbox_inches='tight', pad_inches=.08,
                facecolor='white', metadata={'Date': None})
    plt.close(fig)
    # Matplotlib appends spaces to SVG path lines. Avoid whitespace-only
    # changes to existing figures and trim new output for git diff --check.
    path = OUT / name
    svg = stream.getvalue().replace(' \n', '\n')
    if not path.exists() or path.read_text().replace(' \n', '\n') != svg:
        path.write_text(svg)


def timestep():
    """Incremental potential of one particle on a spring, near x_hat."""
    m, h, k, rest = 1., .1, 400., 1.
    anchor = np.array([0., 0.])
    xn = np.array([.9, -.9])
    v = np.array([3., 2.])
    xhat = xn + h * v
    g = np.array([0, -9.81])

    def phi(x, y):
        r = np.sqrt((x - anchor[0]) ** 2 + (y - anchor[1]) ** 2)
        return (m / (2 * h * h) * ((x - xhat[0]) ** 2 + (y - xhat[1]) ** 2)
                + .5 * k * (r - rest) ** 2 - m * g[1] * y)

    xs, ys = np.meshgrid(np.linspace(.2, 1.7, 300), np.linspace(-1.3, .2, 300))
    z = phi(xs, ys)
    i = np.unravel_index(np.argmin(z), z.shape)
    best = np.array([xs[i], ys[i]])
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    levels = np.quantile(z, np.linspace(.01, .8, 14))
    ax.contour(xs, ys, z, levels=levels, colors=BLUE, linewidths=.8,
               alpha=.55)
    circle = np.linspace(0, 2 * np.pi, 400)
    ax.plot(rest * np.cos(circle), rest * np.sin(circle), color=MUTED, lw=1,
            ls=(0, (4, 3)))
    ax.text(.25, -1.03, 'spring rest length', color=MUTED, fontsize=9,
            rotation=-75)
    arrow(ax, xn, xhat, color=MUTED)
    ax.plot(*xn, 'o', color=TEXT, ms=6)
    ax.plot(*xhat, 'o', color='white', mec=TEXT, ms=8, mew=1.5)
    ax.plot(*best, 'o', color=ORANGE, ms=9, mec='white', mew=1.5)
    ax.annotate(r'$x_n$', xn, (8, -12), textcoords='offset points',
                fontsize=13)
    ax.annotate(r'$\hat{x} = x_n + h\,v_n$', xhat, (10, 2),
                textcoords='offset points', fontsize=13)
    ax.annotate(r'$x_{n+1} = \arg\min\ \Phi$', best, (-40, 22),
                textcoords='offset points', fontsize=13, color=TEXT)
    ax.plot(*anchor, 's', color=TEXT, ms=7)
    ax.annotate('anchor', anchor, (6, 4), textcoords='offset points',
                fontsize=9, color=MUTED)
    ax.set_xlim(-.05, 1.7)
    ax.set_ylim(-1.3, .25)
    ax.set_title('Contours of the incremental potential $\\Phi$', fontsize=12)
    bare(ax)
    save(fig, 'timestep.svg')


def membrane():
    """Rest triangle (2D material frame) mapped to a deformed 3D triangle."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    rest = np.array([[0, 0], [1.4, 0], [.5, 1.1]])
    ax.add_patch(Polygon(rest, closed=True, fc=FILL, ec=BLUE, lw=1.5))
    for p, name in zip(rest, ['$X_0$', '$X_1$', '$X_2$']):
        ax.plot(*p, 'o', color=BLUE, ms=5)
    ax.annotate('$X_0$', rest[0], (-18, -10), textcoords='offset points')
    ax.annotate('$X_1$', rest[1], (4, -10), textcoords='offset points')
    ax.annotate('$X_2$', rest[2], (-6, 6), textcoords='offset points')
    arrow(ax, rest[0], rest[1] * .97, color=BLUE)
    arrow(ax, rest[0], rest[0] + .97 * (rest[2] - rest[0]), color=BLUE)
    ax.text(.25, -.32, r'$D_m = [X_1 - X_0,\ X_2 - X_0]$  (2×2)',
            fontsize=10, color=MUTED)
    ax.text(.2, 1.35, 'rest, in the sheet\'s own plane', fontsize=10,
            color=MUTED)
    offset = np.array([3.4, 0])
    bent = np.array([[0, .1], [1.75, -.15], [.95, 1.25]]) + offset
    ax.add_patch(Polygon(bent, closed=True, fc=FILL2, ec=ORANGE, lw=1.5))
    for p in bent:
        ax.plot(*p, 'o', color=ORANGE, ms=5)
    ax.annotate('$x_0$', bent[0], (-16, -10), textcoords='offset points')
    ax.annotate('$x_1$', bent[1], (4, -10), textcoords='offset points')
    ax.annotate('$x_2$', bent[2], (-6, 6), textcoords='offset points')
    arrow(ax, bent[0], bent[0] + .97 * (bent[1] - bent[0]), color=ORANGE)
    arrow(ax, bent[0], bent[0] + .97 * (bent[2] - bent[0]), color=ORANGE)
    ax.text(3.55, -.45, r'$D_s = [x_1 - x_0,\ x_2 - x_0]$  (3×2)',
            fontsize=10, color=MUTED)
    ax.text(3.6, 1.5, 'deformed, in 3D', fontsize=10, color=MUTED)
    arrow(ax, (1.75, .65), (3.25, .65), color=TEXT, lw=1.2,
          connectionstyle='arc3,rad=-.25')
    ax.text(1.92, 1.0, r'$F = D_s D_m^{-1}$', fontsize=13)
    ax.set_xlim(-.4, 5.5)
    ax.set_ylim(-.6, 1.7)
    bare(ax)
    save(fig, 'membrane.svg')


def hinge():
    """Two triangles sharing edge v0-v1, folded by dihedral angle theta."""
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    v0, v1 = np.array([0., 0.]), np.array([0., 2.2])
    v2 = np.array([-1.6, .7])
    v3 = np.array([1.3, 1.5])
    ax.add_patch(Polygon([v0, v1, v2], closed=True, fc=FILL, ec=BLUE, lw=1.5))
    ax.add_patch(Polygon([v1, v0, v3], closed=True, fc=FILL2, ec=ORANGE,
                         lw=1.5))
    ax.plot(*zip(v0, v1), color=TEXT, lw=2.5)
    for p, name, off in [(v0, '$v_0$', (-6, -16)), (v1, '$v_1$', (-6, 6)),
                         (v2, '$v_2$', (-18, -4)), (v3, '$v_3$', (6, -4))]:
        ax.plot(*p, 'o', color=TEXT, ms=5)
        ax.annotate(name, p, off, textcoords='offset points', fontsize=13)
    ax.text(.08, .95, '$e$', fontsize=14)
    c1 = (v0 + v1 + v2) / 3
    c2 = (v0 + v1 + v3) / 3
    arrow(ax, c1, c1 + np.array([-.45, .75]), color=BLUE)
    arrow(ax, c2, c2 + np.array([.65, .6]), color=ORANGE)
    ax.annotate('$n_1$', c1 + np.array([-.45, .75]), (-14, 2),
                textcoords='offset points', fontsize=13)
    ax.annotate('$n_2$', c2 + np.array([.65, .6]), (2, 2),
                textcoords='offset points', fontsize=13)
    ax.text(-1.55, 2.55,
            r'$\theta$ = angle between $n_1$ and $n_2$, signed about $e$',
            fontsize=10, color=MUTED)
    ax.text(-1.55, -.55,
            r'$E = \frac{D}{2}\,(\theta-\theta_0)^2\,'
            r'\frac{|e|^2}{A_1 + A_2}$',
            fontsize=14)
    ax.text(-.85, .75, '$A_1$', color=BLUE, fontsize=12)
    ax.text(.55, 1.15, '$A_2$', color=ORANGE, fontsize=12)
    ax.set_xlim(-1.9, 2.2)
    ax.set_ylim(-.8, 2.8)
    bare(ax)
    save(fig, 'hinge.svg')


def sheet(width, height, spacing):
    """Staggered (near-equilateral) sheet like equilateral_sheet()."""
    dy = spacing * np.sqrt(3) / 2
    rows = int(round(height / dy)) + 1
    cols = int(round(width / spacing)) + 1
    points, index = [], {}
    for r in range(rows):
        for c in range(cols):
            index[r, c] = len(points)
            points.append((c * spacing + (spacing / 2 if r % 2 else 0),
                           r * dy))
    tris = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a, b = index[r, c], index[r, c + 1]
            d, e = index[r + 1, c], index[r + 1, c + 1]
            if r % 2 == 0:
                tris += [(a, b, d), (b, e, d)]
            else:
                tris += [(a, e, d), (a, b, e)]
    return np.array(points), tris


def coloring():
    """Greedy vertex coloring over triangle and hinge stencils."""
    x, tris = sheet(1.0, .75, .125)
    n = len(x)
    neighbors = [set() for _ in range(n)]
    edges = {}
    for t in tris:
        for i in t:
            neighbors[i].update(t)
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges.setdefault(tuple(sorted((a, b))), []).append(
                next(v for v in t if v not in (a, b)))
    for (a, b), opposite in edges.items():
        if len(opposite) == 2:
            stencil = {a, b, *opposite}
            for i in stencil:
                neighbors[i].update(stencil)
    color = [-1] * n
    for i in range(n):
        used = {color[j] for j in neighbors[i] if j != i}
        color[i] = next(c for c in range(n) if c not in used)
    count = max(color) + 1
    assert count <= len(SERIES), count
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for t in tris:
        ax.add_patch(Polygon(x[list(t)], closed=True, fc='#f4f4f4', ec='#c8c8c8',
                             lw=.8))
    for c in range(count):
        pts = x[[i for i in range(n) if color[i] == c]]
        ax.plot(pts[:, 0], pts[:, 1], 'o', color=SERIES[c], ms=9, mec='white',
                mew=1.5, label=f'color {c + 1}')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.02), ncol=count,
              frameon=False, fontsize=9, handletextpad=.2, columnspacing=.9)
    ax.set_title(f'{count} colors: vertices of one color share no triangle '
                 'or hinge', fontsize=11)
    bare(ax)
    save(fig, 'coloring.svg')


def barrier():
    """Barrier energy against distance, with the activation distance."""
    d_hat = 3.
    d = np.linspace(.12, 4.2, 600)
    s, s_hat = d * d, d_hat * d_hat
    b = np.where(s < s_hat, -(s - s_hat) ** 2 * np.log(s / s_hat), 0) / s_hat
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(d, b, color=BLUE, lw=2)
    ax.axvline(d_hat, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(d_hat + .07, 30, r'$\hat d$ = 3 mm' + '\nzero force beyond',
            color=MUTED, fontsize=9, va='top')
    ax.text(.45, 36, r'$\to \infty$ as $d \to 0$', color=MUTED, fontsize=9)
    ax.set_ylim(0, 40)
    ax.set_xlim(0, 4.2)
    ax.set_xlabel('distance between features, d (mm)')
    ax.set_ylabel(r'$b(d^2)\,/\,\hat d^{\,2}$ (mm$^2$)')
    ax.set_title(r'Barrier $b(s) = -(s-\hat s)^2 \ln(s/\hat s)$, '
                 r'$s = d^2$', fontsize=11)
    ax.grid(color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    save(fig, 'barrier.svg')


def regions():
    """Closest-feature regions of a point against a triangle."""
    a, b, c = np.array([0, 0.]), np.array([3, 0.]), np.array([1.1, 2.4])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    big = 6

    def normal(p, q):
        e = q - p
        return np.array([e[1], -e[0]]) / np.linalg.norm(e)

    # Edge regions: strips outside each edge, bounded by edge normals.
    for p, q, color in ((a, b, FILL2), (b, c, FILL2), (c, a, FILL2)):
        nrm = normal(p, q)
        ax.add_patch(Polygon([p, q, q + big * nrm, p + big * nrm], fc=color,
                             ec='none'))
    # Vertex regions: wedges between adjacent edge normals.
    for v, prev, nxt in ((a, c, b), (b, a, c), (c, b, a)):
        n1, n2 = normal(prev, v), normal(v, nxt)
        ax.add_patch(Polygon([v, v + big * n1, v + big * (n1 + n2),
                              v + big * n2], fc='#e9e3fb', ec='none'))
    ax.add_patch(Polygon([a, b, c], fc=FILL, ec=BLUE, lw=1.8))
    for p, q in ((a, b), (b, c), (c, a)):
        nrm = normal(p, q)
        for v in (p, q):
            ax.plot(*zip(v, v + big * nrm), color='#b0b0b0', lw=.8,
                    ls=(0, (3, 3)))
    ax.text(1.05, .75, 'face\n(point-plane)', ha='center', fontsize=10)
    ax.text(1.5, -.75, 'edge\n(point-line)', ha='center', fontsize=10)
    ax.text(2.75, 1.65, 'edge', ha='center', fontsize=10)
    ax.text(-.55, 1.45, 'edge', ha='center', fontsize=10)
    ax.text(-.75, -.75, 'vertex', ha='center', fontsize=10)
    ax.text(3.75, -.6, 'vertex', ha='center', fontsize=10)
    ax.text(1.0, 3.1, 'vertex\n(point-point)', ha='center', fontsize=10)
    ax.set_xlim(-1.5, 4.5)
    ax.set_ylim(-1.4, 3.6)
    ax.set_title('Which feature of the triangle is closest to the point',
                 fontsize=11)
    bare(ax)
    save(fig, 'regions.svg')


def ccd():
    """Additive CCD steps toward a triangle, seen edge-on."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot([-1, 4], [0, 0], color=BLUE, lw=3)
    ax.text(-.3, -.22, 'triangle (edge-on)', color=BLUE, fontsize=9,
            ha='center')
    start = np.array([0., 2.])
    end = np.array([3.5, -.5])
    arrow(ax, start, end, color='#b0b0b0', lw=1.2, linestyle=(0, (4, 3)))
    ax.annotate('proposed Newton step\n(passes through)', end, (-130, -4),
                textcoords='offset points', fontsize=9, color=MUTED)
    direction = end - start
    bound = np.linalg.norm(direction)
    distance, t, points = start[1], 0., [start]
    gap = .1 * start[1]
    step = .9 * distance / bound
    while True:
        p = start + (t + step) * direction
        if p[1] < gap:
            break
        t += step
        points.append(p)
        step = .9 * p[1] / bound
        if len(points) > 9:
            break
    pts = np.array(points)
    ax.plot(pts[:, 0], pts[:, 1], '-', color=ORANGE, lw=1.5)
    ax.plot(pts[:, 0], pts[:, 1], 'o', color=ORANGE, ms=6, mec='white',
            mew=1)
    ax.plot(*start, 'o', color=TEXT, ms=7)
    ax.annotate('point at start of step', start, (8, 2),
                textcoords='offset points', fontsize=9)
    ax.annotate(f'accepted fraction  $\\alpha$ = {t:.2f}', pts[-1], (10, 10),
                textcoords='offset points', fontsize=10, color=TEXT)
    ax.axhline(gap, color=MUTED, lw=.8, ls=(0, (2, 3)))
    ax.text(-1, gap + .06, '10% of the starting gap', fontsize=8,
            color=MUTED)
    ax.text(1.9, 1.3, 'each advance moves 90% of the\ncurrent distance '
            'divided by a\nbound on relative speed', fontsize=9,
            color=MUTED)
    ax.set_xlim(-1.1, 4.6)
    ax.set_ylim(-.9, 2.3)
    bare(ax)
    save(fig, 'ccd.svg')


def chebyshev():
    """Sweeps to 1e-8 m/s against the Chebyshev rho (measured)."""
    labels = ['plain', '0.9', '0.98', '0.995', '0.999', '0.9995']
    sweeps = [4268, 1861, 844, 458, 124, 217]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    bars = ax.bar(labels, sweeps, color=BLUE, width=.6)
    for bar, value in zip(bars, sweeps):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 60, str(value),
                ha='center', fontsize=9, color=TEXT)
    ax.set_xlabel(r'Chebyshev $\rho$')
    ax.set_ylabel('sweeps to converge')
    ax.set_title('Block descent sweeps per step, tensioned hanging sheet',
                 fontsize=11)
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    save(fig, 'chebyshev.svg')


def box(ax, center, width, height, text, fc='#f4f4f4', ec='#c8c8c8',
        size=10, weight='normal'):
    x, y = center
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                boxstyle='round,pad=0.02,rounding_size=0.12',
                                fc=fc, ec=ec, lw=1))
    ax.text(x, y, text, ha='center', va='center', fontsize=size,
            weight=weight, color=TEXT, linespacing=1.5)


def solver_steps():
    """One timestep: the Newton loop with its two linear solvers."""
    fig, ax = plt.subplots(figsize=(9.2, 10.6))
    ax.set_xlim(0, 10.9)
    ax.set_ylim(-.4, 13.4)
    bare(ax)
    mid, w = 5, 6.4
    box(ax, (mid, 12.7), w, .8,
        r'Predict $\hat x = x_n + h v_n$, apply pins and initialize $y$')
    box(ax, (mid, 11.5), w, .8,
        r'$\nabla\Phi(y) = \frac{M}{h^2}(y-\hat x) + \nabla E(y) - M g$')
    box(ax, (mid, 10.1), w, 1.2,
        'Assemble $H$ on the free vertices\n'
        'Combine element, inertia, air and contact blocks')
    arrow(ax, (mid, 12.3), (mid, 11.9))
    arrow(ax, (mid, 11.1), (mid, 10.7))
    # Two linear solvers.
    left, right, top, bottom = 2.55, 7.45, 8.9, 5.3
    ax.text(left, top + .05, 'A. Direct', ha='center', va='bottom',
            fontsize=11, weight='bold', color=BLUE)
    ax.text(right, top + .05, 'B. Multigrid-preconditioned CG', ha='center',
            va='bottom', fontsize=11, weight='bold', color=ORANGE)
    box(ax, (left, 7.1), 4.5, 3.2,
        'Analyze sparsity as needed\n'
        'Factor $H$ with sparse $LDL^T$\n'
        'If a pivot fails, project the\n'
        'membrane blocks and refactor\n'
        r'Solve $H\Delta y = -\nabla\Phi$', fc=FILL, ec=BLUE)
    box(ax, (right, 7.1), 4.5, 3.2,
        'Build or refresh the hierarchy\n'
        'Apply a V-cycle to each residual\n'
        'Stop on relative tolerance,\n'
        'nonpositive curvature or\n'
        'the CG iteration limit',
        fc=FILL2, ec=ORANGE)
    arrow(ax, (mid, 9.5), (left, top + .45))
    arrow(ax, (mid, 9.5), (right, top + .45))
    arrow(ax, (left, 5.5), (mid, 4.95))
    arrow(ax, (right, 5.5), (mid, 4.95))
    box(ax, (mid, 4.55), w, .8,
        r'Test $\max_i \|\Delta y_i\| / h \leq$ tolerance before scaling')
    box(ax, (mid, 3.35), w, .8,
        r'Limit $\alpha$ by CCD, then backtrack if needed')
    box(ax, (mid, 2.15), w, .8,
        r'Update $y \leftarrow y + \alpha\Delta y$. Did the tolerance test pass?')
    box(ax, (mid, .75), w, .8,
        r'$x_{n+1} = y$,   $v_{n+1} = (y - x_n)/h$')
    arrow(ax, (mid, 4.15), (mid, 3.75))
    arrow(ax, (mid, 2.95), (mid, 2.55))
    arrow(ax, (mid, 1.75), (mid, 1.15))
    ax.text(mid + .12, 1.45, 'yes', fontsize=9, color=MUTED, va='center')
    # Loop back to the gradient.
    edge = mid + w / 2
    loop = 10.25
    ax.plot([edge, loop, loop], [2.15, 2.15, 11.5], color=MUTED, lw=1.3)
    arrow(ax, (loop, 11.5), (edge, 11.5), color=MUTED, lw=1.3)
    ax.text(loop + .12, 6.9, 'no, repeat Newton iteration', rotation=90,
            fontsize=9, color=MUTED, ha='left', va='center')
    save(fig, 'solver-steps.svg')


def smoothing():
    """Weighted Jacobi on a 1D Laplacian damps rough error, not smooth."""
    n = 127
    t = np.linspace(0, 1, n + 2)[1:-1]
    error = (np.sin(np.pi * t) + .35 * np.sin(23 * np.pi * t)
             + .25 * np.sin(57 * np.pi * t))
    a = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    sweep = np.eye(n) - (2 / 3) * a / 2

    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    curves = [(0, 'initial error'), (3, 'after 3 sweeps'),
              (30, 'after 30 sweeps')]
    for color, (k, label) in zip(SERIES, curves):
        e = np.linalg.matrix_power(sweep, k) @ error
        ax.plot(t, e, color=color, lw=2, label=label)
    ax.axhline(0, color=GRID, lw=.8, zorder=0)
    ax.set_xlabel('position along the mesh')
    ax.set_ylabel('error')
    ax.set_title('Jacobi removes rough error fast and smooth error slowly',
                 fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    ax.set_yticks([])
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    save(fig, 'smoothing.svg')


def aggregates():
    """Radius-1 aggregation of a sheet, as in aggregate_vertices()."""
    x, tris = sheet(1.0, .75, .125)
    n = len(x)
    neighbors = [set() for _ in range(n)]
    for t in tris:
        for i in t:
            neighbors[i].update(j for j in t if j != i)
    owner, count, seeds = [-1] * n, 0, []
    for seed in range(n):
        if owner[seed] >= 0:
            continue
        ball = {seed} | neighbors[seed]
        if all(owner[v] < 0 for v in ball):
            for v in ball:
                owner[v] = count
            seeds.append(seed)
            count += 1
    queue = [v for v in range(n) if owner[v] >= 0]
    while queue:
        v = queue.pop(0)
        for u in sorted(neighbors[v]):
            if owner[u] < 0:
                owner[u] = owner[v]
                queue.append(u)
    for v in range(n):
        if owner[v] < 0:
            owner[v] = count
            count += 1
    # Color aggregates so that adjacent ones differ.
    adjacent = [set() for _ in range(count)]
    for v in range(n):
        for u in neighbors[v]:
            if owner[u] != owner[v]:
                adjacent[owner[v]].add(owner[u])
    color = [-1] * count
    for g in range(count):
        used = {color[h] for h in adjacent[g]}
        color[g] = next(c for c in range(len(SERIES)) if c not in used)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for t in tris:
        groups = {owner[i] for i in t}
        fc = '#f4f4f4'
        if len(groups) == 1:
            fc = SERIES[color[groups.pop()]] + '33'
        ax.add_patch(Polygon(x[list(t)], closed=True, fc=fc, ec='#c8c8c8',
                             lw=.8))
    for v in range(n):
        ax.plot(*x[v], 'o', color=SERIES[color[owner[v]]], mec='white',
                mew=1.2, ms=12 if v in seeds else 8)
    ax.set_title(f'{n} vertices in {count} aggregates; each becomes 6 '
                 'coarse unknowns', fontsize=11)
    bare(ax)
    save(fig, 'aggregates.svg')


def vcycle():
    """The V-cycle over the measured hierarchy of a 7533-vertex sheet."""
    sizes = ['22,599', '5,208', '660', '96']
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.set_xlim(-.6, 8.6)
    ax.set_ylim(-.9, 3.9)
    ax.axis('off')
    levels = len(sizes)
    down = [(k * 1.25, 3 - k) for k in range(levels)]
    up = [(8 - k * 1.25, 3 - k) for k in range(levels - 1)]
    for k in range(levels - 1):
        arrow(ax, down[k], down[k + 1], color=BLUE, lw=1.8,
              shrinkA=9, shrinkB=9)
        arrow(ax, up[k + 1] if k + 1 < levels - 1 else down[-1], up[k],
              color=ORANGE, lw=1.8, shrinkA=9, shrinkB=9)
    bottom = down[-1]
    for k, (px, py) in enumerate(down[:-1]):
        ax.plot(px, py, 'o', color=BLUE, ms=13, mec='white', mew=1.5)
        ax.text(px - .3, py, f'level {k}\n{sizes[k]}', ha='right',
                va='center', fontsize=9, color=MUTED)
    for px, py in up:
        ax.plot(px, py, 'o', color=ORANGE, ms=13, mec='white', mew=1.5)
    ax.plot(*bottom, 's', color=TEXT, ms=13, mec='white', mew=1.5)
    ax.text(bottom[0] + .35, bottom[1], f'level 3\n{sizes[3]}: dense '
            r'$LDL^T$ solve', ha='left', va='center', fontsize=9, color=MUTED)
    ax.text(1.15, 2.85, 'pre-smooth\n'
            r'restrict $r \to P^T r$', ha='left', va='bottom', fontsize=9,
            color=BLUE)
    ax.text(6.85, 2.85, 'prolong $x$ += $P e$\n'
            'post-smooth', ha='right', va='bottom', fontsize=9,
            color=ORANGE)
    ax.text(4, -.75, 'unknowns per level (3 per vertex at level 0, 6 per '
            'aggregate below)', ha='center', fontsize=9, color=MUTED)
    save(fig, 'vcycle.svg')


def scaling():
    """CG iterations per Newton step against mesh size (measured)."""
    vertices = [504, 1927, 7533]
    series = [('block Jacobi', [146, 303, 603]),
              ('multigrid', [7, 6, 6]),
              ('multigrid + patches', [3, 3, 4])]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for color, (label, values) in zip(SERIES, series):
        ax.plot(vertices, values, '-o', color=color, lw=2, ms=8,
                mec='white', mew=1.5, label=label)
        ax.text(vertices[-1] * 1.12, values[-1], label, va='center',
                fontsize=9, color=TEXT)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(vertices, [f'{v:,}' for v in vertices])
    ax.set_yticks([3, 10, 30, 100, 300, 1000], ['3', '10', '30', '100',
                                               '300', '1000'])
    ax.minorticks_off()
    ax.set_xlim(380, 30000)
    ax.set_xlabel('vertices')
    ax.set_ylabel('CG iterations per Newton step')
    ax.set_title('Multigrid keeps the iteration count flat', fontsize=11,
                 pad=26)
    ax.grid(color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc='lower center', ncol=3,
              bbox_to_anchor=(.5, 1.0), handlelength=1.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    save(fig, 'scaling.svg')


def main():
    for figure in (timestep, membrane, hinge, coloring, barrier, regions, ccd,
                   chebyshev, solver_steps, smoothing, aggregates, vcycle,
                   scaling):
        figure()
    print(f'Wrote figures to {OUT}')


if __name__ == '__main__':
    main()
