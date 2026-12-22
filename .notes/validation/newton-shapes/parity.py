"""Compare the Rapide shape kernel with Newton's own CollisionPipeline, pair by pair, on random poses."""
import sys, itertools, numpy as np, warp as wp, newton
sys.path.insert(0, "rapide/collision/newton"); sys.path.insert(0, sys.argv[1])
import generate_shapes as g
from check_shapes import run, GEO
wp.config.quiet = True
rng = np.random.default_rng(7)
SIZES = dict(sphere=(.2, 0, 0), capsule=(.1, .3, 0), ellipsoid=(.3, .2, .1), cylinder=(.2, .3, 0), box=(.3, .2, .1), cone=(.2, .3, 0))

def add(builder, body, name, cfg):
    s = SIZES[name]
    if name == "sphere": return builder.add_shape_sphere(body, radius=s[0], cfg=cfg)
    if name == "capsule": return builder.add_shape_capsule(body, radius=s[0], half_height=s[1], cfg=cfg)
    if name == "ellipsoid": return builder.add_shape_ellipsoid(body, a=s[0], b=s[1], c=s[2], cfg=cfg) if "a" in builder.add_shape_ellipsoid.__code__.co_varnames else builder.add_shape_ellipsoid(body, rx=s[0], ry=s[1], rz=s[2], cfg=cfg)
    if name == "cylinder": return builder.add_shape_cylinder(body, radius=s[0], half_height=s[1], cfg=cfg)
    if name == "box": return builder.add_shape_box(body, hx=s[0], hy=s[1], hz=s[2], cfg=cfg)
    if name == "cone": return builder.add_shape_cone(body, radius=s[0], half_height=s[1], cfg=cfg)

def newton_contacts(names, poses, margin):
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=1000, gap=margin / 2)
    shapes = []
    for name, pose in zip(names, poses):
        if name == "plane":
            shapes.append(builder.add_ground_plane(cfg=cfg)); continue
        body = builder.add_body(xform=wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:])))
        shapes.append(add(builder, body, name, cfg))
    model = builder.finalize(device="cpu")
    state = model.state()
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", reduce_contacts=False)
    contacts = pipeline.contacts(); pipeline.collide(state, contacts)
    n = int(contacts.rigid_contact_count.numpy()[0])
    bq = state.body_q.numpy(); sb = model.shape_body.numpy()
    out = []
    for i in range(n):
        s0, s1 = contacts.rigid_contact_shape0.numpy()[i], contacts.rigid_contact_shape1.numpy()[i]
        def world(shape, point):
            b = sb[shape]
            if b < 0: return np.array(point, float)
            X = wp.transform(*bq[b]); return np.array(wp.transform_point(X, wp.vec3(*point)))
        p0 = world(s0, contacts.rigid_contact_point0.numpy()[i]); p1 = world(s1, contacts.rigid_contact_point1.numpy()[i])
        nrm = contacts.rigid_contact_normal.numpy()[i]; m0 = contacts.rigid_contact_margin0.numpy()[i]; m1 = contacts.rigid_contact_margin1.numpy()[i]
        a, b = p0 + nrm * m0, p1 - nrm * m1
        out.append((np.dot(nrm, b - a), *(.5 * (a + b)), *nrm))
    return np.array(out).reshape(-1, 7), [shapes.index(s) for s in (s0, s1)] if n else None

def quat():
    q = rng.normal(size=4); return q / np.linalg.norm(q)
worst = {}; fails = 0
kinds = ["plane", "sphere", "capsule", "ellipsoid", "cylinder", "box", "cone"]
for na, nb in itertools.combinations_with_replacement(kinds, 2):
    if na == nb == "plane": continue
    hit = 0; err = 0.0; mismatch = 0
    for trial in range(40):
        pa = [0, 0, 0, 0, 0, 0, 1] if na == "plane" else [*rng.uniform(-.1, .1, 3), *quat()]
        direction = np.array([0, 0, 1.]) if na == "plane" else (lambda v: v / np.linalg.norm(v))(rng.normal(size=3))
        pb = [*(np.array(pa[:3]) + direction * rng.uniform(.05, .65)), *quat()]
        margin = .02
        ref, order = newton_contacts([na, nb], [pa, pb], margin)
        shapes = [(n, i if n != "plane" else 0, (0, 0, 0) if n == "plane" else SIZES[n]) for i, n in zip((1, 2), (na, nb))]
        poses = [[[0, 0, 0, 0, 0, 0, 1], pa, pb]]
        c, s, o = run(shapes, [(0, 1)], poses, margin)
        mine = o[0, 0, :c[0, 0]]
        if len(ref) != len(mine): mismatch += 1; continue
        if len(ref) == 0: continue
        hit += 1
        # Same routine, so points come in the same order; allow either order to be safe.
        d = min(np.abs(ref - mine).max(), np.abs(ref[np.lexsort(ref.T)] - mine[np.lexsort(mine.T)]).max())
        err = max(err, d)
    ok = mismatch == 0 and err < 2e-5
    fails += not ok
    print(("ok   " if ok else "FAIL ") + f"{na}-{nb}: {hit} of 40 poses in contact, count mismatches {mismatch}, max difference {err:.2e}")
print("FAILURES", fails)
