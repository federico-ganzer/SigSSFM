"""Helpers shared by the analysis cells: simulators, launcher, loading and rolling out trained maps."""
import ctypes, importlib.util, json, os, subprocess, sys, time
import numpy as np
H = "ssfm_area_test"; F = np.ctypeslib.ndpointer(np.float32, flags="C"); L_, I_, D_, U_ = ctypes.c_long, ctypes.c_int, ctypes.c_double, ctypes.c_uint64
lib = ctypes.CDLL(os.path.abspath(H+"/sim.so")); lib.ends.argtypes = [L_, I_, I_, D_, F, U_, F]
lc = ctypes.CDLL(os.path.abspath(H+"/cond.so")); lc.cond.argtypes = [L_, L_, I_, I_, D_, D_, F, F, U_, F]
def ends(x0, nf, mode, kap, seed): o = np.empty_like(x0); lib.ends(len(x0), nf, mode, kap, x0, seed, o); return o
def cond(x0, z, N, h, kap, M, m, seed): o = np.empty((len(x0), M, 5), np.float32); lc.cond(len(x0), M, m, N, h, kap, x0, z, seed, o); return o
def load_train():
    sp = importlib.util.spec_from_file_location("trn", H+"/train.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
trn = load_train(); import jax.numpy as jnp
def params(path):
    d = np.load(path+".npz"); out = {}
    for net in ("main", "g", "state"):
        i = 0; L = []
        while f"{net}_W{i}" in d: L.append((jnp.array(d[f"{net}_W{i}"]), jnp.array(d[f"{net}_b{i}"]))); i += 1
        if L: out[net] = L
    return out
_rolls = {}
def rolled(path, tst, steps=(1, 2, 4, 8), edit=None):
    """state and log-weight at time 1 from k steps of the trained map, on the test paths; edit(features) can alter the inputs"""
    cfg = {**trn.DEF, **json.load(open(path+".json"))["cfg"]}; key = json.dumps({k: cfg[k] for k in ("arm", "weight", "kap", "raw", "split", "skip", "login", "so")})
    if key not in _rolls: _rolls[key] = trn.make(cfg)[2]
    p = params(path); out = {}
    for k in steps:
        fe = tst["fe"][k] if edit is None else edit(tst["fe"][k]); o = [_rolls[key](p, tst["x0"][i:i+20000], fe[i:i+20000]) for i in range(0, len(fe), 20000)]
        out[k] = (np.concatenate([np.asarray(a) for a, _ in o]), np.concatenate([np.asarray(b) for _, b in o]).astype(np.float64))
    return cfg, out

import jax
_steps = {}
def stepped(path, tst, k, edit=None):
    """states after every step (n, k+1, 2) and the log-weight increment of every step (n, k)"""
    cfg = {**trn.DEF, **json.load(open(path+".json"))["cfg"]}; key = json.dumps({q: cfg[q] for q in ("arm", "weight", "kap", "raw", "split", "skip", "login", "so")})
    if key not in _steps: _steps[key] = jax.jit(trn.make(cfg)[3])
    f = _steps[key]; p = params(path); fe = tst["fe"][k] if edit is None else edit(tst["fe"][k]); Xs, ws = [], []
    for i in range(0, len(fe), 20000):
        x = jnp.array(tst["x0"][i:i+20000]); X = [x]; w = []; h = jnp.full((len(x), 1), 1./k)
        for j in range(k): x, d = f(p, x, h, jnp.array(fe[i:i+20000, j])); X.append(x); w.append(d)
        Xs.append(np.stack([np.asarray(a) for a in X], 1)); ws.append(np.stack([np.asarray(a) for a in w], 1))
    return cfg, np.concatenate(Xs), np.concatenate(ws).astype(np.float64)
curl = lambda x: (1/np.cosh(x)**2).sum(-1)              # d1 b2 - d2 b1 for the curl weight at kap = 1
def half_var(X, ncoef):
    """half the variance of the log-weight that the first ncoef Legendre coefficients leave open, per step: h^2 curl^2 / (8 (2 ncoef - 1))"""
    k = X.shape[1]-1; q = curl(X.astype(np.float64))**2; return ((q[:, :-1]+q[:, 1:])/2/(8*(2*ncoef-1))/k**2)
