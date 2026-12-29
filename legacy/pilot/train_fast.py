"""Same training as train_sig.py, but the inputs of every noise draw and of every joined pair are computed once, before training, instead of inside each update."""
import argparse, json, os, sys, time
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, optax
import train_sig as T
def inputs(arm):  # signature (n, 39) -> W1, W2, area, network inputs
    T.feats(arm, T._ref[:4]); f = jax.jit(lambda z: jnp.concatenate([z[:, 1:3], T.area(z)[:, None], T.feats(arm, z)], 1))
    return lambda z: np.concatenate([np.asarray(f(jnp.asarray(z[i:i+65536]))) for i in range(0, len(z), 65536)])
jchen = jax.jit(T.chen)
def make(cfg):
    def fmap(p, x, h, q):
        W0, A, I = q[:, :2], q[:, 2], q[:, 3:]; rt = jnp.sqrt(h); W = W0*rt; H = jnp.concatenate([rt, jnp.log(h)/3.], 1); inp = jnp.concatenate([x, H, I], 1); o = T.mlp(p["main"], inp); u = T.mlp(p["state"], inp); g = T.mlp(p["g"], jnp.concatenate([H, I], 1))
        return x+h*((x-x**3)/(1+h*x**2)+rt*u)+W*(1+rt*g), small(x, h, W0, A)+h[:, 0]**1.5*(o[:, 0]+(W0*o[:, 1:3]).sum(1))
    def small(x, h, W0, A): W = W0*jnp.sqrt(h); b = T.bfun(x); q = 1/jnp.cosh(x)**2; return (b*W).sum(1)-.5*(b**2).sum(1)*h[:, 0]+.5*(q[:, 0]-q[:, 1])*W[:, 0]*W[:, 1]+(q[:, 0]+q[:, 1])*h[:, 0]/2*A
    def loss(p, ema, bt):
        x, h, q = bt["xm"], bt["hm"], bt["qm"]; X, w = fmap(p, x, h, q); Xt = x+(x-x**3)*h+q[:, :2]*jnp.sqrt(h); lm = (((X-Xt)**2).sum(1)+(w-small(x, h, q[:, :2], q[:, 2]))**2)/h[:, 0]
        x, h = bt["xd"], bt["hd"]; x1, w1 = fmap(ema, x, h/2, bt["ql"]); x2, w2 = fmap(ema, x1, h/2, bt["qr"]); x2, w2 = jax.lax.stop_gradient((x2, w1+w2)); X, w = fmap(p, x, h, bt["qj"])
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
def run(cfg, tests):
    s = cfg["seed"]; rng = np.random.default_rng(1000+s); t0 = time.time(); x0 = rng.standard_normal((131072, 2)).astype(np.float32); _, S, _ = T.paths(x0, 16, 256, 5000+s); pool = np.concatenate([x0[:, None], S], 1).reshape(-1, 2)
    z = T.noise(2**20, 256, 6000+s); g = inputs(cfg["arm"]); Q = g(z); R = [rng.permutation(len(z)) for _ in range(2)]; QJ = np.concatenate([g(np.concatenate([np.asarray(jchen(jnp.asarray(z[i:i+65536]), jnp.asarray(z[r[i:i+65536]]))) for i in range(0, len(z), 65536)])) for r in R]); iR = np.concatenate(R); del z
    ts = [dict(t, fe={k: g(v.reshape(-1, 39)).reshape(v.shape[0], v.shape[1], -1) for k, v in t["fe"].items()}) for t in tests]
    opt, chunk, roll = make(cfg); nz = T.ARMS[cfg["arm"]][0]; W = cfg["width"]; k1, k2 = jax.random.split(jax.random.PRNGKey(s)); sm = lambda q: q[:-1]+[(q[-1][0]*.1, q[-1][1])]
    p = {"main": sm(T.init(k1, [4+nz, W, W, W, 3])), "g": sm(T.init(k2, [2+nz, 32, 32, 2])), "state": sm(T.init(jax.random.PRNGKey(s+177), [4+nz, W, W, W, 2]))}; ema = p; st = opt.init(p); log = []; K = 50; B = cfg["batch"]; nm = int(B*cfg["eta"]); nd = B-nm; dt = 1e-3; t1 = time.time()
    for c in range(cfg["steps"]//K):
        hm = rng.uniform(dt/2, dt, (K, nm, 1)).astype(np.float32); u = rng.uniform(size=(K, nd, 1)); hd = np.where(rng.uniform(size=(K, nd, 1)) < .5, dt**(1-u), dt+(1-dt)*u).astype(np.float32); t = rng.integers(0, len(QJ), (K, nd))
        bt = dict(xm=pool[rng.integers(0, len(pool), (K, nm))], hm=hm, qm=Q[rng.integers(0, len(Q), (K, nm))], xd=pool[rng.integers(0, len(pool), (K, nd))], hd=hd, ql=Q[t%len(Q)], qr=Q[iR[t]], qj=QJ[t]); (p, ema, st), l = chunk(p, ema, st, bt)
        if (c+1) % (cfg["steps"]//K//4) == 0: log.append((c+1, float(l.mean()), T.score(roll, ema, ts[0]))); print(cfg["name"], (c+1)*K, "%.0f + %.0fs"%(t1-t0, time.time()-t1), "loss %.5f"%l.mean(), {k: "%.4f"%v[0] for k, v in log[-1][2].items()}, flush=True)
    return ema, log, T.score(roll, ema, ts[1]), time.time()-t0
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("jobs"); a.add_argument("out"); a.add_argument("--core", type=int, default=-1); o = a.parse_args()
    if o.core >= 0: os.sched_setaffinity(0, {o.core})
    os.makedirs(o.out, exist_ok=True); tests = [T.testset(20000, 777), T.testset(200000, 4242)]
    for j in json.load(open(o.jobs)):
        cfg = {**dict(batch=2048, steps=20000, lr=3e-3, ema=.995, width=64, eta=.75), **j}; cfg.setdefault("name", "%s_s%d"%(cfg["arm"], cfg["seed"])); f = os.path.join(o.out, cfg["name"])
        if os.path.exists(f+".json"): continue
        ema, log, sc, sec = run(cfg, tests); np.savez(f+".npz", **{f"{n}_{c}{i}": np.asarray(v) for n in ema for i, Wb in enumerate(ema[n]) for c, v in zip("Wb", Wb)}); json.dump(dict(cfg=cfg, log=log, final=sc, seconds=sec), open(f+".json", "w")); print(cfg["name"], "FINAL, 200,000 paths:", {k: "%.4f"%v[0] for k, v in sc.items()}, "%.0fs"%sec, flush=True)
