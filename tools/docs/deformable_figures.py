"""Generate the SVG figures for docs/deformable-shells.md.

Usage: uv run --with matplotlib --with numpy python tools/docs/deformable_figures.py
Writes docs/assets/deformable/*.svg.
"""
from pathlib import Path

import matplotlib

matplotlib.use('svg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon  # noqa: E402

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
    fig.savefig(OUT / name, bbox_inches='tight', pad_inches=.08,
                facecolor='white')
    plt.close(fig)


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


def main():
    for figure in (timestep, membrane, hinge, coloring, barrier, regions, ccd,
                   chebyshev):
        figure()
    print(f'Wrote figures to {OUT}')


if __name__ == '__main__':
    main()
