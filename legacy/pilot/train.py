"""SSFM training on a 2-D state plus an FK log-weight, in JAX on one CPU core.

State   dX = (X - X^3) dt + dW             additive noise, SSFM's toy drift in each coordinate
Weight  dw = b(X).dW - |b(X)|^2/2 dt       curl: b = kap(-tanh x2, tanh x1); gradient: b = kap(tanh x1, tanh x2)

Map (SSFM's form):   X_t = x + h f(x,h,I) + W * g(h,I)
Added weight channel: w_t = w + h a(x,h,I) + W . c(x,h,I)
Loss (SSFM's): eta * matching + (1-eta) * self-distillation, each divided by h, EMA teacher for the two half steps.
The arms differ only in the noise numbers I that the networks see.
"""
import argparse, ctypes, json, os, sys, time
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import numpy as np, jax, jax.numpy as jnp, optax
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "sim.so")); F = np.ctypeslib.ndpointer(np.float32, flags="C")
lib.paths.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_double, F, ctypes.c_uint64, F, F, F]
lib.noise.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_uint64, F]
def paths(x0, base, nf, kap, seed):
    n = len(x0); f = np.empty((n, base, 9), np.float32); s = np.empty((n, base, 2), np.float32); w = np.empty((n, 2), np.float32)
    lib.paths(n, base, nf, kap, x0, seed, f, s, w); return f, s, w
def noise(n, KM, seed):
    o = np.empty((n, 9), np.float32); lib.noise(n, KM, seed, o); return o

# noise numbers: 0-7 = Legendre coefficients 0..3 of both channels (normalised), 8 = Levy area (normalised)
ARMS = {"L2": [0,1,2,3], "L3": [0,1,2,3,4,5], "L4": [0,1,2,3,4,5,6,7], "L2A": [0,1,2,3,8], "L3A": [0,1,2,3,4,5,8]}
C = jnp.array([[1,0,0,0],[-.5,.5,0,0],[0,-.75,.25,0],[1/8,3/8,-5/8,1/8]]); SG = jnp.array([[(-1.)**(i+j) for j in range(4)] for i in range(4)])
# Chen's rule in normalised units: z^(n) = I^(n) sqrt((2n+1)/h), area number = 2A/h
r = jnp.sqrt(2*jnp.arange(4)+1.); CL = C*r[:, None]/r[None]/jnp.sqrt(2.); CR = CL*SG
def chen(zl, zr):
    a = zl[:, :8].reshape(-1, 4, 2); b = zr[:, :8].reshape(-1, 4, 2)
    I = jnp.einsum("ij,njd->nid", CL, a)+jnp.einsum("ij,njd->nid", CR, b)
    A = .5*(zl[:, 8]+zr[:, 8])+.5*(a[:, 0, 0]*b[:, 0, 1]-a[:, 0, 1]*b[:, 0, 0])
    return jnp.concatenate([I.reshape(-1, 8), A[:, None]], 1)

def init(key, sizes):
    ks = jax.random.split(key, len(sizes)-1)
    return [(jax.random.uniform(k, (a, b), minval=-1, maxval=1)/np.sqrt(a), jnp.zeros(b)) for k, a, b in zip(ks, sizes[:-1], sizes[1:])]
def mlp(p, x):
    for W, b in p[:-1]: x = jax.nn.silu(x@W+b)
    return x@p[-1][0]+p[-1][1]

def make(cfg):
    ix = jnp.array(ARMS[cfg["arm"]]); kap = cfg["kap"]; curl = cfg["weight"] == "curl"; raw = cfg["raw"]
    def feats(h, z):
        I = z[:, ix]
        if raw:  # SSFM's own scaling: unnormalised coefficients next to h
            sc = jnp.concatenate([jnp.repeat(1/r, 2), jnp.ones(1)*.5])[ix]; I = I*sc*jnp.where(ix == 8, h, jnp.sqrt(h))
        return I
    def fmap(p, x, h, z):            # x (n,2), h (n,1), z (n,9) -> state and weight increment
        I = feats(h, z); s = h if raw else jnp.sqrt(h); W = z[:, :2]*jnp.sqrt(h); H = jnp.concatenate([s, jnp.log(h)/3.], 1) if cfg["login"] else s
        inp = jnp.concatenate([x, H, I], 1); o = mlp(p["main"], inp); g = mlp(p["g"], jnp.concatenate([H, I], 1))
        if cfg["split"]: o = jnp.concatenate([mlp(p["state"], inp), o], 1)   # own network for the state, so that no arm's weight noise reaches it
        if not cfg["skip"]: return x+h*o[:, :2]+W*g, h[:, 0]*o[:, 2]+(W*o[:, 3:5]).sum(1)
        # skip: the known small step is written in, the networks learn what it misses at larger h (drift damped by 1+h x^2 so that it stays finite)
        b = bfun(x); rt = jnp.sqrt(h); X = x+h*((x-x**3)/(1+h*x**2)+rt*o[:, :2])+W*(1+rt*g)
        if not cfg["so"]: return X, h[:, 0]*(-.5*(b**2).sum(1)+o[:, 2])+(W*(b+rt*o[:, 3:5])).sum(1)
        # so: the second-order small step of the weight is written in as well, each arm using the best area estimate its own inputs allow
        q = kap/jnp.cosh(x)**2; n = sum(i in ARMS[cfg["arm"]] for i in (0, 2, 4, 6)); cr = lambda i: (z[:, 2*i-2]*z[:, 2*i+1]-z[:, 2*i-1]*z[:, 2*i])/np.sqrt(4*i*i-1.)
        A = z[:, 8] if 8 in ARMS[cfg["arm"]] else sum(cr(i) for i in range(1, n))
        w2 = .5*(q[:, 0]-q[:, 1])*W[:, 0]*W[:, 1]+(q[:, 0]+q[:, 1])*A*h[:, 0]/2 if curl else .5*(q*(W**2-h)).sum(1)
        return X, (b*W).sum(1)-.5*(b**2).sum(1)*h[:, 0]+w2+h[:, 0]**1.5*(o[:, 2]+(z[:, :2]*o[:, 3:5]).sum(1))
    def bfun(x):
        t = jnp.tanh(x); return kap*(jnp.stack([-t[:, 1], t[:, 0]], 1) if curl else t)
    def wloss(tgt, pred):            # mse: learns the mean log-weight. linex: learns the log of the mean weight (same to second order)
        d = tgt-pred
        if cfg["loss"] == "mse": return d**2
        d = jnp.clip(d, -4., 4.); return 2*(jnp.exp(d)-d-1)
    def loss(p, ema, bt):
        x, h, z = bt["xm"], bt["hm"], bt["zm"]; W = z[:, :2]*jnp.sqrt(h); b = bfun(x)
        X, w = fmap(p, x, h, z); Xt = x+(x-x**3)*h+W; wt = (b*W).sum(1)-.5*(b**2).sum(1)*h[:, 0]
        if cfg["tgt"] == "mil":      # second-order small step for the weight (strong order 1, as SSFM's step is for additive noise); needs the area when b has a curl
            q = kap/jnp.cosh(x)**2; wt += .5*(q[:, 0]-q[:, 1])*W[:, 0]*W[:, 1]+(q[:, 0]+q[:, 1])*z[:, 8]*h[:, 0]/2 if curl else .5*(q*(W**2-h)).sum(1)
        # unc: SSFM's learned loss weight exp(-u) raw + u, here one u(h) for the state and one for the weight channel
        def total(ex, ew, h):
            if not cfg["unc"]: return (ex+ew)/h[:, 0]
            u = mlp(p["u"], jnp.log(h)/3.); return jnp.exp(-u[:, 0])*ex/h[:, 0]+u[:, 0]+jnp.exp(-u[:, 1])*ew/h[:, 0]+u[:, 1]
        lm = total(((X-Xt)**2).sum(1), wloss(wt, w), h)
        x, h, zl, zr = bt["xd"], bt["hd"], bt["zl"], bt["zr"]
        x1, w1 = fmap(ema, x, h/2, zl); x2, w2 = fmap(ema, x1, h/2, zr); x2, w2 = jax.lax.stop_gradient((x2, w1+w2))
        X, w = fmap(p, x, h, chen(zl, zr)); ld = total(((X-x2)**2).sum(1), wloss(w2, w), h)
        return cfg["eta"]*lm.mean()+(1-cfg["eta"])*ld.mean()
    sched = optax.cosine_decay_schedule(cfg["lr"], cfg["steps"], alpha=1e-2); opt = optax.chain(optax.clip_by_global_norm(10.), optax.adam(sched))
    @jax.jit
    def chunk(p, ema, st, bts):
        def step(c, bt):
            p, ema, st = c; l, g = jax.value_and_grad(loss)(p, ema, bt); u, st = opt.update(g, st, p); p = optax.apply_updates(p, u)
            return (p, jax.tree.map(lambda e, q: cfg["ema"]*e+(1-cfg["ema"])*q, ema, p), st), l
        return jax.lax.scan(step, (p, ema, st), bts)
    @jax.jit
    def roll(p, x, fe):              # fe (n, k, 9): k steps of length 1/k
        k = fe.shape[1]; w = jnp.zeros(len(x)); h = jnp.full((len(x), 1), 1./k)
        for j in range(k): x, dw = fmap(p, x, h, fe[:, j]); w = w+dw
        return x, w
    return opt, chunk, roll, fmap

def batches(rng, cfg, K, pool, zp):
    B = cfg["batch"]; nm = int(B*cfg["eta"]) if not cfg["etab"] else int(B*cfg["etab"]); nd = B-nm; dt = cfg["dt"]
    hm = rng.uniform(dt/2, dt, (K, nm, 1)); u = rng.uniform(size=(K, nd, 1)); hd = dt+(1-dt)*u
    if cfg["logh"] > 0: hd = np.where(rng.uniform(size=(K, nd, 1)) < cfg["logh"], dt**(1-u), hd)
    P = lambda n: pool[rng.integers(0, len(pool), (K, n))]; Z = lambda n: zp[rng.integers(0, len(zp), (K, n))]
    return {"xm": P(nm), "hm": hm.astype(np.float32), "zm": Z(nm), "xd": P(nd), "hd": hd.astype(np.float32), "zl": Z(nd), "zr": Z(nd)}

def run(cfg, test, verbose=False):
    rng = np.random.default_rng(1000+cfg["seed"]); t0 = time.time()
    # states met along simulated paths, times 0 to 1 (one pool per seed, the same for every arm)
    x0 = rng.standard_normal((131072, 2)).astype(np.float32); _, s, _ = paths(x0, 16, 256, cfg["kap"], 5000+cfg["seed"]); pool = np.concatenate([x0[:, None], s], 1).reshape(-1, 2)
    zp = noise(2**21, 16, 6000+cfg["seed"])
    opt, chunk, roll, _ = make(cfg); nz = len(ARMS[cfg["arm"]]); k1, k2 = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
    W, D = cfg["width"], cfg["depth"]; nh = 2 if cfg["login"] else 1; small = lambda q: q[:-1]+[(q[-1][0]*.1, q[-1][1])] if cfg["skip"] else q
    p = {"main": small(init(k1, [2+nh+nz]+[W]*D+[3 if cfg["split"] else 5])), "g": small(init(k2, [nh+nz]+[32]*2+[2])), "u": init(jax.random.PRNGKey(cfg["seed"]+77), [1, 32, 32, 2])}
    if cfg["split"]: p["state"] = small(init(jax.random.PRNGKey(cfg["seed"]+177), [2+nh+nz]+[W]*D+[2]))
    ema = p; st = opt.init(p); K = 50; log = []
    def score(q):
        out = {}
        for k, fe in test["fe"].items():
            X = []; w = []
            for i in range(0, len(test["x0"]), 10000): a, b = roll(q, test["x0"][i:i+10000], fe[i:i+10000]); X.append(a); w.append(b)
            X, w = np.concatenate(X), np.concatenate(w); j = 0 if cfg["weight"] == "curl" else 1
            out[k] = (float(np.sqrt(np.mean((w-test["w"][:, j])**2))), float(np.sqrt(np.mean(((X-test["xT"])**2).sum(1)))))
        return out
    for c in range(cfg["steps"]//K):
        (p, ema, st), l = chunk(p, ema, st, batches(rng, cfg, K, pool, zp))
        if (c+1) % max(1, (cfg["steps"]//K)//cfg["evals"]) == 0:
            sc = score(ema); log.append({"step": (c+1)*K, "loss": float(l.mean()), "score": sc})
            if verbose: print(cfg["arm"], cfg["weight"], (c+1)*K, "%.0fs"%(time.time()-t0), "loss %.5f"%l.mean(), {k: "%.4f/%.4f"%v for k, v in sc.items()}, flush=True)
    return ema, log, time.time()-t0

DEF = dict(arm="L3", weight="curl", loss="mse", kap=1., seed=0, steps=20000, batch=1024, eta=.75, etab=0., dt=1e-3, lr=1e-3, ema=.999, width=64, depth=3, logh=0., raw=False, unc=False, split=False, skip=False, tgt="em", login=False, so=False, evals=4)
def testset(n, kap, seed, nf=1024):
    x0 = np.random.default_rng(seed).standard_normal((n, 2)).astype(np.float32); fe = {}
    for k in (1, 2, 4, 8): f, s, w = paths(x0, k, nf, kap, seed); fe[k] = f
    return {"x0": x0, "fe": fe, "xT": s[:, -1], "w": w}

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("jobs"); a.add_argument("out"); a.add_argument("--core", type=int, default=-1); o = a.parse_args()
    if o.core >= 0: os.sched_setaffinity(0, {o.core})
    jobs = json.load(open(o.jobs)); test = testset(20000, 1., 777); res = []
    for j in jobs:
        cfg = {**DEF, **j}; name = cfg.get("name") or "%s_%s_%s_s%d"%(cfg["arm"], cfg["weight"], cfg["tgt"], cfg["seed"])
        if os.path.exists(os.path.join(o.out, name+".json")): print(name, "already done"); continue
        ema, log, sec = run(cfg, test, verbose=True)
        flat = {}
        for net in [q for q in ("main", "g", "state") if q in ema]:
            for i, (W, b) in enumerate(ema[net]): flat[f"{net}_W{i}"] = np.asarray(W); flat[f"{net}_b{i}"] = np.asarray(b)
        os.makedirs(o.out, exist_ok=True); np.savez(os.path.join(o.out, name+".npz"), **flat)
        json.dump({"cfg": cfg, "log": log, "seconds": sec}, open(os.path.join(o.out, name+".json"), "w"))
