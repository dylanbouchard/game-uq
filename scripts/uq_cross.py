"""Build exact static labels for all pairs and alternative samples."""

from uq_audit_data import G, uq, root, out, models, read, np, lru_cache, Path
import gzip, json

inst = uq.load_inst(Path("experiments/equilibrium_attainment/full"))
orig = {
    (r["instance"], r["model1"], r["model2"]): r
    for r in read(root / "evaluation/singleturn_profiles.jsonl.gz")
}
acts = {}
for m in models:
    for r in read(uq.slim_or_raw(root / "singleturn" / m)):
        k, i = r["id"].rsplit("__p", 1)
        i = int(i) - 1
        a = inst[k]
        acts[k, m, i, r["sample"]] = uq.P.parse(
            a["family"],
            a["parameters"],
            i,
            r["response"]["choices"][0]["message"].get("content"),
        )[1]
assert len(acts) == 90000
for g in ["normal_form", "cournot", "bertrand"]:
    d = np.load(out / ("singleturn_" + g + ".npz"))
    ys = np.zeros((5, 5, 500, 6, 6), dtype=bool)
    br = np.full((5, 5, 500, 2), np.nan)
    for t, k in enumerate(d["ids"]):
        p = inst[k]["parameters"]
        pay = G.decode_instance(inst[k])["nash_payoffs"]

        @lru_cache(None)
        def label(x, y):
            return (
                x is not None
                and y is not None
                and G.label_profile(g, p, (x, y), pay)["nash"]
            )

        for j, m in enumerate(models):
            for h, b in enumerate(models):
                ys[j, h, t] = [
                    [label(acts[k, m, 0, x], acts[k, b, 1, y]) for y in range(6)]
                    for x in range(6)
                ]
                r = orig[k, m, b]
                assert ys[j, h, t, 0, 0] == r["nash"]
                if r["valid"]:
                    br[j, h, t] = [
                        z["regret"] == 0
                        if g == "normal_form"
                        else z["normalized_regret"] <= 0.001
                        for z in r["players"]
                    ]
    assert np.array_equal(ys[np.arange(5), np.arange(5)].reshape(5, 500, 1, 36), d["y"])
    np.savez_compressed(out / ("cross_" + g + ".npz"), y=ys, br=br)
    print(g, flush=True)
