import sys, numpy as np, warp as wp
sys.path.insert(0, "rapide/collision/newton")
import generate_shapes as g
wp.config.quiet = True
GEO = dict(plane=1, sphere=3, capsule=4, ellipsoid=5, cylinder=6, box=7, cone=9)

def run(shapes, pairs, poses, margin=0.01):
    """shapes: (type, body, size, local pos, local quat); poses: [worlds][bodies] 7."""
    poses = np.asarray(poses, float); W, B = poses.shape[:2]
    t = np.array([GEO[s[0]] for s in shapes], np.int32); b = np.array([s[1] for s in shapes], np.int32)
    d = np.zeros((len(shapes), 16)); 
    for i, s in enumerate(shapes):
        d[i, :3] = s[2]; d[i, 3:6] = s[3] if len(s) > 3 else 0; d[i, 6:10] = s[4] if len(s) > 4 else (0, 0, 0, 1)
    pr = np.array([(a, c) if t[a] <= t[c] else (c, a) for a, c in pairs], np.int32)
    P = len(pr); n = W * P
    counts = wp.zeros(n, dtype=wp.int32, device="cpu"); status = wp.zeros(n, dtype=wp.int32, device="cpu")
    out = wp.zeros(n * 6 * 7, dtype=wp.float64, device="cpu")
    wp.launch(g.newton_shapes, dim=n, device="cpu", inputs=[P, B, wp.array(t, dtype=wp.int32, device="cpu"),
        wp.array(b, dtype=wp.int32, device="cpu"), wp.zeros(len(shapes), dtype=wp.uint64, device="cpu"),
        wp.array(d.ravel(), dtype=wp.float64, device="cpu"), wp.array(pr.ravel(), dtype=wp.int32, device="cpu"),
        wp.array(poses.ravel(), dtype=wp.float64, device="cpu"), margin, counts, status, out])
    return counts.numpy().reshape(W, P), status.numpy().reshape(W, P), out.numpy().reshape(W, P, 6, 7)

I = [0, 0, 0, 0, 0, 0, 1]
def body(x, y, z, q=(0, 0, 0, 1)): return [x, y, z, *q]
fails = 0
def expect(name, cond, detail=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name, detail); fails += not cond

OFF = 1e6  # world offset: results must not lose precision
for off in (0.0, OFF):
    # resting shapes on a plane, penetration 1 mm: (shape, size, centre height, expected points)
    for name, size, h, pts in [("sphere", (.2, 0, 0), .2, 1), ("box", (.3, .2, .1), .1, 4), ("capsule", (.1, .3, 0), .4, 1),
                               ("cylinder", (.2, .3, 0), .3, None), ("ellipsoid", (.3, .2, .1), .1, 1), ("cone", (.2, .3, 0), .3, None)]:
        c, s, o = run([("plane", 0, (0, 0, 0)), (name, 1, size)], [(1, 0)], [[I, body(off, -off, h - .001)]])
        k = c[0, 0]; gaps = o[0, 0, :k, 0]; nz = o[0, 0, :k, 6]; pz = o[0, 0, :k, 3]
        expect(f"plane-{name} off={off:g}", s[0, 0] == 0 and k >= 1 and (pts is None or k == pts) and np.allclose(gaps, -.001, atol=2e-5)
               and np.allclose(nz, 1, atol=1e-5) and np.allclose(pz, -.0005, atol=2e-5) and np.allclose(o[0, 0, :k, 1], off, atol=.35),
               f"count={k} gaps={np.round(gaps, 6)} z={np.round(pz, 6)}")
    # lying capsule: two points
    q = (0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4))
    c, s, o = run([("plane", 0, (0, 0, 0)), ("capsule", 1, (.1, .3, 0))], [(0, 1)], [[I, body(off, 0, .099, q)]])
    expect(f"plane-capsule lying off={off:g}", c[0, 0] == 2 and np.allclose(o[0, 0, :2, 0], -.001, atol=2e-5), str(o[0, 0, :2, 0]))
    # separated beyond margin: nothing
    c, s, o = run([("plane", 0, (0, 0, 0)), ("box", 1, (.3, .2, .1))], [(0, 1)], [[I, body(off, 0, .2)]])
    expect(f"plane-box separated off={off:g}", c[0, 0] == 0 and s[0, 0] == 0)
    # pairs between two bodies stacked along x with 1 mm overlap; normal a->b is +x
    for na, sa, ra, nb, sb, rb in [("sphere", (.2, 0, 0), .2, "sphere", (.3, 0, 0), .3), ("sphere", (.2, 0, 0), .2, "box", (.3, .2, .1), .3),
                                   ("box", (.3, .2, .1), .3, "box", (.25, .2, .1), .25), ("sphere", (.2, 0, 0), .2, "capsule", (.1, .3, 0), .1),
                                   ("capsule", (.1, .3, 0), .1, "capsule", (.15, .2, 0), .15), ("capsule", (.1, .3, 0), .1, "box", (.3, .2, .1), .3),
                                   ("sphere", (.2, 0, 0), .2, "cylinder", (.2, .3, 0), .2), ("ellipsoid", (.3, .2, .1), .3, "box", (.25, .2, .1), .25),
                                   ("cylinder", (.2, .3, 0), .2, "box", (.25, .2, .1), .25), ("capsule", (.1, .3, 0), .1, "cylinder", (.2, .3, 0), .2),
                                   ("box", (.3, .2, .1), .3, "cone", (.2, .3, 0), .2)]:
        qb = (0, 0, 0, 1)
        gap_expected = -.001
        d = ra + rb - .001
        if nb == "cone":  # tip the cone on its side so its base faces the box: base at local -z
            qb = (0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)); d = ra + .3 - .001  # base centre at -half-height along axis -> faces -x
        c, s, o = run([(na, 1, sa), (nb, 2, sb)], [(0, 1)], [[I, body(off, 5, 1), body(off + d, 5, 1, qb)]])
        k = c[0, 0]; gaps = o[0, 0, :k, 0]; n = o[0, 0, :k, 4:7]
        geo_swapped = GEO[na] > GEO[nb]
        sign = -1 if geo_swapped else 1
        expect(f"{na}-{nb} off={off:g}", s[0, 0] == 0 and k >= 1 and np.allclose(gaps, gap_expected, atol=5e-5) and np.allclose(n[:, 0], sign, atol=1e-4)
               and np.allclose(o[0, 0, :k, 1] - off, ra - .0005, atol=5e-5), f"count={k} gaps={np.round(gaps, 6)} nx={np.round(n[:, 0], 5)}")
# shape-local transform and many worlds
poses = [[I, body(0, 0, .5 + .001 * w)] for w in range(5)]
c, s, o = run([("plane", 0, (0, 0, 0)), ("sphere", 1, (.1, 0, 0), (0, 0, -.4))], [(0, 1)], poses)
expect("local offset, worlds", np.allclose(o[:, 0, 0, 0], [.001 * w for w in range(5)], atol=1e-6) and (c[:, 0] == 1).all(), str(o[:, 0, 0, 0]))
# tilted plane via shape-local rotation about y by 30 deg: normal = (sin30, 0, cos30)
a = np.pi / 6; c, s, o = run([("plane", 0, (0, 0, 0), (0, 0, 0), (0, np.sin(a / 2), 0, np.cos(a / 2))), ("sphere", 1, (.1, 0, 0))], [(0, 1)],
                             [[I, body(.5 * .099, 0, np.cos(a) * .099)]])
expect("tilted plane", c[0, 0] == 1 and np.allclose(o[0, 0, 0, 4:7], [.5, 0, np.cos(a)], atol=1e-6) and abs(o[0, 0, 0, 0] + .001) < 1e-6, str(o[0, 0, 0]))
if __name__ == "__main__":
    print("FAILURES", fails); sys.exit(bool(fails))
