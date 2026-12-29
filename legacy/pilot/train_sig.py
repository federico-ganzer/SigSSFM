"""Test 1 again (curl weight, second-order small step), with path-signature inputs in place of or on top of Legendre coefficients.
Everything except the noise numbers shown to the networks is as in ssfm_area_test/train.py with the follow-up settings.
z holds the whole signature of (t/h, W1/sqrt h, W2/sqrt h) to level 3: 3 + 9 + 27 = 39 words."""
import argparse, ctypes, json, os, time
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np, jax, jax.numpy as jnp, optax
HERE = os.path.dirname(os.path.abspath(__file__)); lib = ctypes.CDLL(os.path.join(HERE, "sig_sim.so")); F = np.ctypeslib.ndpointer(np.float32, flags="C")
lib.paths_sig.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_double, F, ctypes.c_uint64, F, F, F]; lib.noise_sig.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_uint64, F]
def paths(x0, base, nf, seed):
    n = len(x0); f = np.empty((n, base, 39), np.float32); s = np.empty((n, base, 2), np.float32); w = np.empty((n, 2), np.float32); lib.paths_sig(n, base, nf, 1., x0, seed, f, s, w); return f, s, w
def noise(n, m, seed): o = np.empty((n, 39), np.float32); lib.noise_sig(n, m, seed, o); return o
i2 = lambda a, b: 3+3*a+b; i3 = lambda a, b, c: 12+9*a+3*b+c
LYN = [(1, 1, 2), (1, 2, 2), (0, 1, 1), (0, 2, 2), (0, 1, 2), (0, 2, 1)]     # free level-3 directions of the log-signature once three Legendre coefficients per channel are known; the first two hold noise only
RAW = [i for i in range(39) if i not in (0, i2(0, 0), i3(0, 0, 0))]
area = lambda z: z[:, i2(1, 2)]-z[:, i2(2, 1)]
def legendre(z): S = [z[:, 1:3], z[:, jnp.array([i2(0, 1), i2(0, 2)])], z[:, jnp.array([i3(0, 0, 1), i3(0, 0, 2)])]]; return [S[0], 3**.5*(2*S[1]-S[0]), 5**.5*(12*S[2]-6*S[1]+S[0])]
def log3(z, n=6): return jnp.stack([z[:, i3(a, b, c)]-.5*(z[:, a]*z[:, i2(b, c)]+z[:, i2(a, b)]*z[:, c])+z[:, a]*z[:, b]*z[:, c]/3 for a, b, c in LYN[:n]], 1)
base = lambda z: legendre(z)+[area(z)[:, None]]
ARMS = {"L3": (6, lambda z: jnp.concatenate(legendre(z), 1)),                                            # SSFM
        "L3A": (7, lambda z: jnp.concatenate(base(z), 1)),                                                 # ours
        "W3A": (7, lambda z: z[:, jnp.array([1, 2, i2(0, 1), i2(0, 2), i3(0, 0, 1), i3(0, 0, 2), i2(1, 2)])]),   # the same information as raw signature words
        "TRI": (9, lambda z: jnp.concatenate(base(z)+[log3(z, 2)], 1)),                                    # ours + the two triple noise brackets
        "LOG3": (13, lambda z: jnp.concatenate(base(z)+[log3(z)], 1)),                                     # depth-3 log-signature, orthogonal basis for the one-noise words
        "SIG3": (36, lambda z: z[:, jnp.array(RAW)])}                                                      # full depth-3 signature, raw words
_ref = jnp.asarray(noise(2**18, 256, 31337)); SCALE = {}
def feats(arm, z):
    if arm not in SCALE: v = ARMS[arm][1](_ref); SCALE[arm] = (np.asarray(v.mean(0)), np.asarray(v.std(0)))
    m, s = SCALE[arm]; return (ARMS[arm][1](z)-m)/s
sc1 = jnp.array([.5, 2**-.5, 2**-.5]); sc2 = (sc1[:, None]*sc1[None]).reshape(-1); sc3 = (sc1[:, None, None]*sc1[None, :, None]*sc1[None, None]).reshape(-1)
def chen(l, r):  # signature of two half steps joined
    n = len(l); a1, b1 = l[:, :3], r[:, :3]; a2, b2 = l[:, 3:12], r[:, 3:12]
    s2 = a2+b2+(a1[:, :, None]*b1[:, None]).reshape(n, 9); s3 = l[:, 12:]+r[:, 12:]+(a2[:, :, None]*b1[:, None]).reshape(n, 27)+(a1[:, :, None]*b2[:, None]).reshape(n, 27)
    return jnp.concatenate([(a1+b1)*sc1, s2*sc2, s3*sc3], 1)
def init(key, sizes): ks = jax.random.split(key, len(sizes)-1); return [(jax.random.uniform(k, (a, b), minval=-1, maxval=1)/np.sqrt(a), jnp.zeros(b)) for k, a, b in zip(ks, sizes[:-1], sizes[1:])]
def mlp(p, x):
    for W, b in p[:-1]: x = jax.nn.silu(x@W+b)
    return x@p[-1][0]+p[-1][1]
def bfun(x): t = jnp.tanh(x); return jnp.stack([-t[:, 1], t[:, 0]], 1)
def small_w(x, h, z): W = z[:, 1:3]*jnp.sqrt(h); b = bfun(x); q = 1/jnp.cosh(x)**2; return (b*W).sum(1)-.5*(b**2).sum(1)*h[:, 0]+.5*(q[:, 0]-q[:, 1])*W[:, 0]*W[:, 1], (q[:, 0]+q[:, 1])*h[:, 0]/2
def make(cfg):
    arm = cfg["arm"]; feats(arm, _ref[:4])
    def fmap(p, x, h, z):
        I = feats(arm, z); rt = jnp.sqrt(h); W = z[:, 1:3]*rt; H = jnp.concatenate([rt, jnp.log(h)/3.], 1); inp = jnp.concatenate([x, H, I], 1); o = mlp(p["main"], inp); u = mlp(p["state"], inp); g = mlp(p["g"], jnp.concatenate([H, I], 1))
        X = x+h*((x-x**3)/(1+h*x**2)+rt*u)+W*(1+rt*g); w, ca = small_w(x, h, z)
        A = area(z) if arm != "L3" else (lambda l: (l[0][:, 0]*l[1][:, 1]-l[0][:, 1]*l[1][:, 0])/3**.5+(l[1][:, 0]*l[2][:, 1]-l[1][:, 1]*l[2][:, 0])/15**.5)(legendre(z))
        return X, w+ca*A+h[:, 0]**1.5*(o[:, 0]+(z[:, 1:3]*o[:, 1:3]).sum(1))
    def loss(p, ema, bt):
        x, h, z = bt["xm"], bt["hm"], bt["zm"]; X, w = fmap(p, x, h, z); Xt = x+(x-x**3)*h+z[:, 1:3]*jnp.sqrt(h); wt, ca = small_w(x, h, z); wt = wt+ca*area(z)
        lm = (((X-Xt)**2).sum(1)+(w-wt)**2)/h[:, 0]; x, h, zl, zr = bt["xd"], bt["hd"], bt["zl"], bt["zr"]
        x1, w1 = fmap(ema, x, h/2, zl); x2, w2 = fmap(ema, x1, h/2, zr); x2, w2 = jax.lax.stop_gradient((x2, w1+w2)); X, w = fmap(p, x, h, chen(zl, zr))
        return cfg["eta"]*lm.mean()+(1-cfg["eta"])*((((X-x2)**2).sum(1)+(w-w2)**2)/h[:, 0]).mean()
    opt = optax.chain(optax.clip_by_global_norm(10.), optax.adam(optax.cosine_decay_schedule(cfg["lr"], cfg["steps"], alpha=1e-2)))
    @jax.jit
    def chunk(p, ema, st, bts):
        def step(c, bt): p, ema, st = c; l, g = jax.value_and_grad(loss)(p, ema, bt); u, st = opt.update(g, st, p); p = optax.apply_updates(p, u); return (p, jax.tree.map(lambda e, q: cfg["ema"]*e+(1-cfg["ema"])*q, ema, p), st), l
        return jax.lax.scan(step, (p, ema, st), bts)
    @jax.jit
    def roll(p, x, fe):
        k = fe.shape[1]; w = jnp.zeros(len(x)); h = jnp.full((len(x), 1), 1./k)
        for j in range(k): x, dw = fmap(p, x, h, fe[:, j]); w = w+dw
        return x, w
    return opt, chunk, roll
def batches(rng, cfg, K, pool, zp):
    B = cfg["batch"]; nm = int(B*cfg["eta"]); nd = B-nm; dt = 1e-3; hm = rng.uniform(dt/2, dt, (K, nm, 1)); u = rng.uniform(size=(K, nd, 1)); hd = dt+(1-dt)*u; hd = np.where(rng.uniform(size=(K, nd, 1)) < .5, dt**(1-u), hd)
    P = lambda n: pool[rng.integers(0, len(pool), (K, n))]; Z = lambda n: zp[rng.integers(0, len(zp), (K, n))]
    return {"xm": P(nm), "hm": hm.astype(np.float32), "zm": Z(nm), "xd": P(nd), "hd": hd.astype(np.float32), "zl": Z(nd), "zr": Z(nd)}
def testset(n, seed):
    x0 = np.random.default_rng(seed).standard_normal((n, 2)).astype(np.float32); fe = {}
    for k in (1, 2, 4, 8): f, s, w = paths(x0, k, 1024, seed); fe[k] = f
    return dict(x0=x0, fe=fe, xT=s[:, -1], w=w[:, 0])
def score(roll, q, t):
    out = {}
    for k, fe in t["fe"].items():
        r = [roll(q, t["x0"][i:i+20000], fe[i:i+20000]) for i in range(0, len(fe), 20000)]; X = np.concatenate([np.asarray(a) for a, _ in r]); w = np.concatenate([np.asarray(b) for _, b in r]); out[k] = (float(np.sqrt(np.mean((w-t["w"])**2))), float(np.sqrt(np.mean(((X-t["xT"])**2).sum(1)))))
    return out
def run(cfg, quick, final):
    s = cfg["seed"]; rng = np.random.default_rng(1000+s); t0 = time.time(); x0 = rng.standard_normal((131072, 2)).astype(np.float32); _, S, _ = paths(x0, 16, 256, 5000+s); pool = np.concatenate([x0[:, None], S], 1).reshape(-1, 2); zp = noise(2**20, 256, 6000+s)
    opt, chunk, roll = make(cfg); nz = ARMS[cfg["arm"]][0]; W = cfg["width"]; k1, k2 = jax.random.split(jax.random.PRNGKey(s)); small = lambda q: q[:-1]+[(q[-1][0]*.1, q[-1][1])]
    p = {"main": small(init(k1, [4+nz, W, W, W, 3])), "g": small(init(k2, [2+nz, 32, 32, 2])), "state": small(init(jax.random.PRNGKey(s+177), [4+nz, W, W, W, 2]))}; ema = p; st = opt.init(p); log = []; K = 50
    for c in range(cfg["steps"]//K):
        (p, ema, st), l = chunk(p, ema, st, batches(rng, cfg, K, pool, zp))
        if (c+1) % (cfg["steps"]//K//4) == 0: log.append((c+1, float(l.mean()), score(roll, ema, quick))); print(cfg["name"], (c+1)*K, "%.0fs"%(time.time()-t0), "loss %.5f"%l.mean(), {k: "%.4f"%v[0] for k, v in log[-1][2].items()}, flush=True)
    return ema, log, score(roll, ema, final), time.time()-t0
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("jobs"); a.add_argument("out"); a.add_argument("--core", type=int, default=-1); o = a.parse_args()
    if o.core >= 0: os.sched_setaffinity(0, {o.core})
    os.makedirs(o.out, exist_ok=True); quick, final = testset(20000, 777), testset(200000, 4242)
    for j in json.load(open(o.jobs)):
        cfg = {**dict(batch=2048, steps=20000, lr=3e-3, ema=.995, width=64, eta=.75), **j}; cfg.setdefault("name", "%s_s%d"%(cfg["arm"], cfg["seed"])); f = os.path.join(o.out, cfg["name"])
        if os.path.exists(f+".json"): continue
        ema, log, sc, sec = run(cfg, quick, final); np.savez(f+".npz", **{f"{n}_{c}{i}": np.asarray(v) for n in ema for i, Wb in enumerate(ema[n]) for c, v in zip("Wb", Wb)}); json.dump(dict(cfg=cfg, log=log, final=sc, seconds=sec), open(f+".json", "w")); print(cfg["name"], "FINAL, 200,000 paths:", {k: "%.4f"%v[0] for k, v in sc.items()}, flush=True)
