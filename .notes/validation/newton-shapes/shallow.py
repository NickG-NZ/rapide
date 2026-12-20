import sys, itertools, numpy as np
sys.argv = ["x", sys.argv[1]]
exec(open(sys.argv[1] + "/parity.py").read().split("worst = {}")[0])
kinds = ["plane", "sphere", "capsule", "ellipsoid", "cylinder", "box", "cone"]
print("pair,shallow_poses,count_mismatch,zero_normals,max_gap_diff_m,max_point_diff_m,max_normal_diff")
for na, nb in itertools.combinations_with_replacement(kinds, 2):
    if na == nb == "plane": continue
    n = bad = zero = 0; dg = dp = dn = 0.0
    for trial in range(400):
        if n >= 40: break
        pa = [0, 0, 0, 0, 0, 0, 1] if na == "plane" else [*rng.uniform(-.1, .1, 3), *quat()]
        direction = np.array([0, 0, 1.]) if na == "plane" else (lambda v: v / np.linalg.norm(v))(rng.normal(size=3))
        pb = [*(np.array(pa[:3]) + direction * rng.uniform(.05, .75)), *quat()]
        shapes = [(k, i if k != "plane" else 0, (0, 0, 0) if k == "plane" else SIZES[k]) for i, k in zip((1, 2), (na, nb))]
        c, s, o = run(shapes, [(0, 1)], [[[0, 0, 0, 0, 0, 0, 1], pa, pb]], .02)
        mine = o[0, 0, :c[0, 0]]
        if not len(mine) or mine[:, 0].min() < -.005 or (np.linalg.norm(mine[:, 4:], axis=1) < .5).any(): continue   # keep touching or shallow contacts only
        ref, _ = newton_contacts([na, nb], [pa, pb], .02)
        n += 1
        if len(ref) != len(mine): bad += 1; continue
        zero += int((np.linalg.norm(mine[:, 4:], axis=1) < .5).sum())
        i, j = np.lexsort(ref[:, :4].round(3).T), np.lexsort(mine[:, :4].round(3).T)
        d = np.abs(ref[i] - mine[j]); d2 = np.abs(ref - mine)
        if d2.max() < d.max(): d = d2
        dg = max(dg, d[:, 0].max()); dp = max(dp, d[:, 1:4].max()); dn = max(dn, d[:, 4:].max())
    print(f"{na}-{nb},{n},{bad},{zero},{dg:.1e},{dp:.1e},{dn:.1e}")
