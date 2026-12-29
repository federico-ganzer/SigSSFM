"""Score trained maps on fresh paths. Usage: score.py <folder> <out.json>"""
import sys; exec(open("ssfm_area_test/common.py").read())
import glob
N = 200000; tst = trn.testset(N, 1., 4242); X, W = tst["xT"].astype(np.float64), tst["w"].astype(np.float64)
# second test set: every path starts at (1, 1), for the FK value of one state
x1 = np.ones((400000, 2), np.float32); fe = {}
for k in (1, 2, 4, 8): f, s, w1 = trn.paths(x1, k, 1024, 1., 4343); fe[k] = f
pt = {"x0": x1, "fe": fe, "xT": s[:, -1], "w": w1}; Q2 = lambda x: ((x[:, 0] < 0)&(x[:, 1] > 0)).astype(float)
hide = lambda f: np.concatenate([f[..., :8], ((f[..., 0]*f[..., 3]-f[..., 1]*f[..., 2])/3**.5+(f[..., 2]*f[..., 5]-f[..., 3]*f[..., 4])/15**.5)[..., None]], -1)  # area replaced by its best guess from 3 coefficients
def one(path):
    out = {}; cfg = {**trn.DEF, **json.load(open(path+".json"))["cfg"]}; j = 0 if cfg["weight"] == "curl" else 1; n = {"L2": 2, "L3": 3, "L4": 4, "L2A": 2, "L3A": 3}[cfg["arm"]]; area = cfg["arm"].endswith("A")
    for k in (1, 2, 4, 8):
        _, S, dw = stepped(path, tst, k); w = dw.sum(1); e = w-W[:, j]; r = {"rms": float(np.sqrt((e**2).mean())), "mean": float(e.mean()), "sd": float(e.std()), "state": float(np.sqrt(((S[:, -1]-X)**2).sum(1).mean()))}
        ew = np.exp(W[:, j]); hv = half_var(S, n).sum(1) if (j == 0 and not area) else 0.
        r["mass"] = float((np.exp(w)-ew).mean()); r["mass_fix"] = float((np.exp(w+hv)-ew).mean()); r["mass_se"] = float((np.exp(w)-ew).std()/N**.5)
        r["ess"] = float(np.exp(w).mean()**2/np.exp(2*w).mean()); r["ess_fix"] = float(np.exp(w+hv).mean()**2/np.exp(2*(w+hv)).mean())
        for nm, u in (("", 0.), ("_fix", hv)):   # variance of the correction on shared noise, relative to the variance of the plain weighted sample
            for ph, fa, fb in (("one", np.ones(N), np.ones(N)), ("x1", S[:, -1, 0].astype(np.float64), X[:, 0])):
                r["var_"+ph+nm] = float((np.exp(w+u)*fa-ew*fb).var()/(ew*fb).var()); r["v0_"+ph+nm] = float((np.exp(w+u)*fa).var()/(ew*fb).var())
        _, S, dw = stepped(path, pt, k); w = dw.sum(1); hv = half_var(S, n).sum(1) if (j == 0 and not area) else 0.; ew = np.exp(pt["w"][:, j].astype(np.float64)); a = Q2(S[:, -1]); b = Q2(pt["xT"])
        r["prob"] = float((np.exp(w)*a-ew*b).mean()); r["prob_fix"] = float((np.exp(w+hv)*a-ew*b).mean()); r["prob_se"] = float((np.exp(w)*a-ew*b).std()/len(a)**.5)
        r["var_prob"] = float((np.exp(w)*a-ew*b).var()/(ew*b).var()); r["v0_prob"] = float((np.exp(w)*a).var()/(ew*b).var()); r["var_prob_fix"] = float((np.exp(w+hv)*a-ew*b).var()/(ew*b).var())
        if cfg["arm"] == "L3A":
            _, S, dw = stepped(path, tst, k, edit=hide); r["rms_hidden"] = float(np.sqrt(((dw.sum(1)-W[:, j])**2).mean()))
        out[str(k)] = r
    return {"cfg": cfg, "score": out}
res = {}
for f in sorted(glob.glob(sys.argv[1]+"/*_s?.json")):
    name = os.path.basename(f)[:-5]; res[name] = one(f[:-5]); print(name, {k: round(v["rms"], 4) for k, v in res[name]["score"].items()}, flush=True)
res["_ref"] = {"std_w": W.std(0).tolist(), "mass": np.exp(W).mean(0).tolist(), "prob_fine": [float((np.exp(pt["w"][:, j].astype(np.float64))*Q2(pt["xT"])).mean()) for j in (0, 1)]}
json.dump(res, open(sys.argv[2], "w"))
