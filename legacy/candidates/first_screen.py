"""First screen of systems with state-dependent noise: magnets, vehicle, attitude, river plume, frame.

Frozen record of the original session. Paths are those of that session.
"""

# ---- cell 1 of 5 ----
# For each candidate: share of the noise-caused spread that no map can explain from SSFM's inputs, with and without the areas (nested simulation, no network)
import numpy as np, time, json, itertools
from numpy.polynomial import legendre as Lg
rng=np.random.default_rng(3)
cross=lambda a,b: np.stack([a[...,1]*b[...,2]-a[...,2]*b[...,1],a[...,2]*b[...,0]-a[...,0]*b[...,2],a[...,0]*b[...,1]-a[...,1]*b[...,0]],-1)
E3=np.eye(3)
def st(*c): return np.stack(np.broadcast_arrays(*c),-1)
# every system: (drift in Stratonovich form, list of noise fields, start sampler, horizon, components that are scored with their scales)
def sphere(n): v=rng.normal(size=(n,3)); return v/np.linalg.norm(v,axis=1,keepdims=True)
kap=.41; D=lambda y: kap*np.clip(y,0,1)*(1-np.clip(y,0,1)); g=lambda y: np.sqrt(2*D(y)+1e-9); Dp=lambda y: kap*(1-2*y)
def magnet(barrier,alpha,nu):   # unit magnetic moment, easy axis z, thermal field; drift = precession + damping
    H=lambda m: st(0*m[...,0],0*m[...,0],barrier*m[...,2]); d=lambda m: -cross(m,H(m))-alpha*cross(m,cross(m,H(m)))
    return d,[(lambda m,e=e: -nu*cross(m,np.broadcast_to(e,m.shape))) for e in E3]
def rot(m_drift,s): return m_drift,[(lambda q,e=e: s*.5*st(-(q[...,1:]*e).sum(-1),*np.moveaxis(q[...,:1]*e+cross(q[...,1:],np.broadcast_to(e,q[...,1:].shape)),-1,0))) for e in E3]
quat_pd=lambda q: -1.0*.5*st(-(q[...,1:]*(2*np.sign(q[...,:1]+1e-12)*q[...,1:])).sum(-1),*np.moveaxis(q[...,:1]*(2*np.sign(q[...,:1]+1e-12)*q[...,1:])+0*q[...,1:],-1,0))  # steer attitude back to identity
def osc(sk,sc,z=.05,w=2*np.pi):
    d=lambda x: st(w*x[...,1],-w*x[...,0]-2*z*w*x[...,1]); f=[lambda x: st(0*x[...,0],-sk*w*x[...,0])]
    if sc: f.append(lambda x: st(0*x[...,0],-sc*2*z*w*x[...,1]))
    return d,f
def veh(ss,sh): return (lambda x: st(np.cos(x[...,2]),np.sin(x[...,2]),-1.*x[...,2]-1.*x[...,1])),[lambda x: ss*st(np.cos(x[...,2]),np.sin(x[...,2]),0*x[...,2]),lambda x: sh*st(0*x[...,2],0*x[...,2],1+0*x[...,2])]
SYS={"plume spreading across a river (mixing varies with depth)":((lambda x: st(0*x[...,0],.5*Dp(x[...,1]))),[lambda x: st(g(x[...,1]),0*x[...,1]),lambda x: st(0*x[...,1],g(x[...,1]))],lambda n: np.stack([np.zeros(n),rng.uniform(.05,.95,n)],1),2.,[0]),
 "magnetic bit, low barrier (thermal noise dominates)":(*magnet(.5,.1,1.),sphere,1.,[0,1,2]),
 "magnetic bit, high barrier (noise is small)":(*magnet(5.,.1,.2),lambda n: (lambda v: v/np.linalg.norm(v,axis=1,keepdims=True))(np.stack([rng.normal(0,.2,n),rng.normal(0,.2,n),np.ones(n)],1)),1.,[0,1,2]),
 "attitude with large rate noise":(*rot(quat_pd,1.),lambda n: (lambda v: v/np.linalg.norm(v,axis=1,keepdims=True))(rng.normal(size=(n,4))),1.,[0,1,2,3]),
 "oscillator, random stiffness only":(*osc(.3,0),lambda n: rng.normal(size=(n,2)),1.,[0,1]),
 "oscillator, random stiffness and damping":(*osc(.3,3.),lambda n: rng.normal(size=(n,2)),1.,[0,1]),
 "vehicle, noise 10% of distance and 20 deg":(*veh(.1,.35),lambda n: np.stack([np.zeros(n),rng.normal(0,.1,n),rng.normal(0,.3,n)],1),1.,[0,1]),
 "vehicle, noise 50% of distance and 60 deg":(*veh(.5,1.05),lambda n: np.stack([np.zeros(n),rng.normal(0,.1,n),rng.normal(0,.3,n)],1),1.,[0,1])}
def heun(x,d,F,dW,h):  # dW (...,m,q)
    dt=h/dW.shape[-2]
    for k in range(dW.shape[-2]):
        inc=lambda y: d(y)*dt+sum(f(y)*dW[...,k,i,None] for i,f in enumerate(F)); a=inc(x); x=x+.5*(a+inc(x+a))
    return x
def bracket(F,x,e=1e-4):
    J=lambda f,v: (f(x+e*v)-f(x-e*v))/(2*e); return [J(F[j],F[i](x))-J(F[i],F[j](x)) for i,j in itertools.combinations(range(len(F)),2)]
n,M,m=240,384,64; u=(np.arange(m)+.5)/m; res={}
for name,(d,F,start,T,comp) in SYS.items():
    t0=time.time(); q=len(F); x0=start(n); sp=heun(np.repeat(x0[:,None],M,1),d,F,rng.normal(size=(n,M,128,q))*np.sqrt(T/128),T)[...,comp]; spread=np.sqrt(sp.var(1).sum(-1).mean()); out={}
    for k in (1,2,4):
        h=T/k; xs=x0 if k==1 else heun(x0,d,F,rng.normal(size=(n,128,q))*np.sqrt(T/128),T) if False else x0
        if k>1:  # start states of the steps: random step index
            j=rng.integers(0,k,n); xs=x0.copy()
            for jj in range(1,k): s=j>=jj; xs[s]=heun(xs[s],d,F,rng.normal(size=(s.sum(),64,q))*np.sqrt(h/64),h)
        for N in (3,4):
            P=np.stack([Lg.legval(2*u-1,np.eye(N)[i]) for i in range(N)]); dW=rng.normal(size=(n,M,m,q)).astype(np.float32)*np.sqrt(h/m); I=np.einsum("ik,oskq->osiq",P,dW)
            I0=rng.normal(size=(n,1,N,q))*np.sqrt(h/(2*np.arange(N)+1))[None,None,:,None]; dW=dW+np.einsum("ik,osiq,i->oskq",P,I0-I,2*np.arange(N)+1.)/m
            y=heun(np.repeat(xs[:,None],M,1),d,F,dW,h)[...,comp]; v=k*y.var(1,ddof=1).sum(-1).mean(); out[f"{k}/{N}"]=np.sqrt(v)/spread
            if N==3 and q>1:
                W=np.cumsum(dW,2)-.5*dW; A=np.stack([.5*(W[...,i]*dW[...,jj]-W[...,jj]*dW[...,i]).sum(2) for i,jj in itertools.combinations(range(q),2)],-1); A=(A-A.mean(1,keepdims=True))/(h/2)
                X=np.concatenate([np.ones((n,M,1)),A]+[A[...,[a]]*A[...,[b]] for a in range(A.shape[-1]) for b in range(a,A.shape[-1])],-1); G=np.linalg.pinv(np.einsum("osi,osj->oij",X,X)); c=np.einsum("oij,osj,osc->oic",G,X,y); r=y-np.einsum("osi,oic->osc",X,c)
                out[f"{k}/area"]=np.sqrt(k*(r**2).sum(1).sum(-1).mean()/(M-X.shape[-1]))/spread
    B=bracket(F,sp[:, :1].repeat(1,1)[:,0] if False else x0) if q>1 else []; out["bracket"]=float(np.sqrt(sum((b[...,comp]**2).sum(-1).mean() for b in B))) if B else 0.; res[name]=out
    print("%-60s channels %d | bracket %.3f | spread %.3f | unexplained share, 1/2/4 steps: 3 coefs %s | 4 coefs %s | 3 + area %s  (%.0fs)"%(name,q,out["bracket"],spread," ".join("%.1f%%"%(100*out[f"{k}/3"]) for k in (1,2,4))," ".join("%.1f%%"%(100*out[f"{k}/4"]) for k in (1,2,4))," ".join("%.1f%%"%(100*out[f"{k}/area"]) for k in (1,2,4)) if q>1 else "-",time.time()-t0),flush=True)
os_=__import__("os"); os_.makedirs("state_noise_candidates",exist_ok=True); json.dump(res,open("state_noise_candidates/shares.json","w"),indent=1)

# ---- cell 2 of 5 ----
# Exact check over all steps at once: end-point spread that is left when the inputs of every step are fixed (nested simulation, no network).
# Adds: magnets from hot to stable, a ring of 8 coupled magnets, inertial navigation, and a structure whose noise is a force.
import os, subprocess, ctypes, json, time, numpy as np
from numpy.polynomial import legendre as Lg
os.makedirs("state_noise_candidates",exist_ok=True)
SRC=r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef struct{uint64_t s[4];int has;double g;}R;
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(R*r){uint64_t*s=r->s,u=rl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return u;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void sd(R*r,uint64_t s){for(int i=0;i<4;i++)r->s[i]=sm(&s);r->has=0;}
static inline double un(R*r){return (nx(r)>>11)*0x1.0p-53;}
static inline double gs(R*r){if(r->has){r->has=0;return r->g;}double u,v,s;do{u=2*un(r)-1;v=2*un(r)-1;s=u*u+v*v;}while(s>=1||s==0);double f=sqrt(-2*log(s)/s);r->g=v*f;r->has=1;return u*f;}
static inline void cr(const double*a,const double*b,double*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}
/* o = drift*dt + sum_i V_i w_i, drift in Stratonovich form */
static inline void inc(int S,const double*p,const double*x,const double*w,double dt,double*o){
 if(S==0){int n=(int)p[0];double al=p[1],nu=p[2],an=p[3],J=p[4];            /* n magnets: precession, damping, easy axis z, coupling on a ring */
  for(int s=0;s<n;s++){const double*m=x+3*s;double h[3]={0,0,an*m[2]},b[3],c[3],e[3],f[3];
   if(n>1)for(int i=0;i<3;i++)h[i]+=J*(x[3*((s+n-1)%n)+i]+x[3*((s+1)%n)+i]);
   for(int i=0;i<3;i++)b[i]=h[i]*dt+nu*w[3*s+i]; cr(m,b,c);cr(m,h,e);cr(m,e,f);for(int i=0;i<3;i++)o[3*s+i]=-c[i]-al*dt*f[i];}}
 else if(S==1){double y=x[1],D=p[0]*y*(1-y),g=sqrt(2*(D>0?D:0));o[0]=g*w[0];o[1]=.5*p[0]*(1-2*y)*dt+g*w[1];}      /* depth-dependent mixing */
 else if(S==2){double r=dt+p[0]*w[0];o[0]=cos(x[2])*r;o[1]=sin(x[2])*r;o[2]=-(x[2]+x[1])*dt+p[1]*w[1];}             /* wheeled vehicle */
 else if(S==3){double k=p[0],f1=k*x[0],f2=k*(x[1]-x[0]);double a=f1*(dt+p[1]*w[0]),b=f2*(dt+p[1]*w[1]);             /* two-storey frame, random springs */
  o[0]=x[2]*dt;o[1]=x[3]*dt;o[2]=-a+b-p[2]*x[2]*dt;o[3]=-b-p[2]*x[3]*dt;}
 else {double g[3]={p[0]*w[0],p[0]*w[1],p[0]*w[2]},a[3]={p[1]*w[3],p[1]*w[4],p[1]*w[5]+p[2]*dt},t[3],u[3];const double*v=x+1; /* attitude + velocity from gyro and accelerometer paths */
  o[0]=-.5*(v[0]*g[0]+v[1]*g[1]+v[2]*g[2]);cr(v,g,t);for(int i=0;i<3;i++)o[1+i]=.5*(x[0]*g[i]+t[i]);
  cr(v,a,t);for(int i=0;i<3;i++)t[i]*=2;cr(v,t,u);for(int i=0;i<3;i++)o[4+i]=a[i]+x[0]*t[i]+u[i];o[6]-=p[2]*dt;}
}
static inline void step(int S,const double*p,int d,double*x,const double*w,double dt){double a[32],b[32],y[32];
 inc(S,p,x,w,dt,a);for(int i=0;i<d;i++)y[i]=x[i]+a[i];inc(S,p,y,w,dt,b);for(int i=0;i<d;i++)x[i]+=.5*(a[i]+b[i]);
 if(S==0)for(int s=0;s<d/3;s++){double*m=x+3*s,r=1/sqrt(m[0]*m[0]+m[1]*m[1]+m[2]*m[2]);m[0]*=r;m[1]*=r;m[2]*=r;}
 if(S==1){if(x[1]<0)x[1]=-x[1];if(x[1]>1)x[1]=2-x[1];}
 if(S==4){double r=1/sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3]);for(int i=0;i<4;i++)x[i]*=r;}}
void run(int S,const double*p,int d,int q,double*x,int n,int m,double dt,uint64_t seed){
 #pragma omp parallel for
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double w[32],s=sqrt(dt);for(int l=0;l<m;l++){for(int c=0;c<q;c++)w[c]=s*gs(&r);step(S,p,d,x+(size_t)o*d,w,dt);}}}
void nest(int S,const double*p,int d,int q,int bl,const double*x0,int n,int M,int k,int N,int m,double T,const double*P,const double*Pi,uint64_t seed,double*X,double*A){
 int nb=q/bl,pb=bl*(bl-1)/2,na=nb*pb;double dt=T/k/m,s0=sqrt(dt);
 #pragma omp parallel for schedule(dynamic,2)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*I0=calloc(k*(N+1)*q,8),*dW=malloc(8*m*q),*I=malloc(8*(N+1)*q),W[32];
  for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I0[(j*N+i)*q+c]+=P[i*m+l]*dW[l*q+c];}
  for(int e=0;e<M;e++){double x[32];memcpy(x,x0+(size_t)o*d,8*d);
   for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);
    if(N){memset(I,0,8*N*q);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I[i*q+c]+=P[i*m+l]*dW[l*q+c];
     for(int i=0;i<N*q;i++)I[i]=I0[j*N*q+i]-I[i];
     for(int l=0;l<m;l++)for(int i=0;i<N;i++){double z=Pi[l*N+i];for(int c=0;c<q;c++)dW[l*q+c]+=z*I[i*q+c];}}
    double*a=A?A+(((size_t)o*M+e)*k+j)*na:0;if(a)memset(a,0,8*na);memset(W,0,sizeof W);
    for(int l=0;l<m;l++){const double*w=dW+l*q;
     if(a){int u=0;for(int b=0;b<nb;b++)for(int i=0;i<bl;i++)for(int h=i+1;h<bl;h++)a[u++]+=.5*(W[b*bl+i]*w[b*bl+h]-W[b*bl+h]*w[b*bl+i]);for(int c=0;c<q;c++)W[c]+=w[c];}
     step(S,p,d,x,w,dt);}}
   memcpy(X+((size_t)o*M+e)*d,x,8*d);}
  free(I0);free(dW);free(I);}}
'''
open("state_noise_candidates/nest.c","w").write(SRC); subprocess.run("gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o state_noise_candidates/nest.so state_noise_candidates/nest.c -lm",shell=True,check=True)
L=ctypes.CDLL(os.path.abspath("state_noise_candidates/nest.so")); D=ctypes.c_double; I=ctypes.c_int; U=ctypes.c_uint64; ptr=lambda a: a.ctypes.data_as(ctypes.POINTER(D)) if a is not None else None
def run(S,p,x,q,T,dt,seed): p=np.array(p,float); x=np.ascontiguousarray(x,float).copy(); L.run(I(S),ptr(p),I(x.shape[1]),I(q),ptr(x),I(len(x)),I(int(round(T/dt))),D(dt),U(seed)); return x
def nest(S,p,x0,q,bl,M,k,N,m,T,seed,area=False):
    p=np.array(p,float); x0=np.ascontiguousarray(x0,float); n,d=x0.shape; u=(np.arange(m)+.5)/m
    P=np.ascontiguousarray(np.stack([Lg.legval(2*u-1,np.eye(max(N,1))[i]) for i in range(max(N,1))])); Pi=np.ascontiguousarray(P.T@np.linalg.inv(P@P.T))
    X=np.empty((n,M,d)); na=q//bl*bl*(bl-1)//2; A=np.empty((n,M,k,na)) if area else None
    L.nest(I(S),ptr(p),I(d),I(q),I(bl),ptr(x0),I(n),I(M),I(k),I(N),I(m),D(T),ptr(P),ptr(Pi),U(seed),ptr(X),ptr(A)); return X,A
rng=np.random.default_rng(5)
def boltz(n,De):  # start directions of a single magnet in thermal equilibrium, P(z) ~ exp(De z^2)
    z=np.empty(0)
    while len(z)<n: c=rng.uniform(-1,1,200000); z=np.r_[z,c[rng.random(200000)<np.exp(De*(c*c-1))]]
    z=z[:n]; f=rng.uniform(0,2*np.pi,n); s=np.sqrt(1-z*z); return np.stack([s*np.cos(f),s*np.sin(f),z],1)
# physics checks: thermal balance keeps the known equilibrium; depth-dependent mixing keeps a uniform column uniform
al=.1
for De in (1.,5.):
    x=run(0,[1,al,np.sqrt(al/De),1,0],boltz(20000,.0),3,60.,.01,11); z=np.linspace(-1,1,20001); w=np.exp(De*z*z); print("magnet, barrier %g kT: mean z^2 after 60 time units from uniform start %.4f, exact %.4f"%(De,(x[:,2]**2).mean(),(w*z*z).sum()/w.sum()))
x=run(1,[.41],np.stack([np.zeros(40000),rng.random(40000)],1),2,2.,1/512,12); print("mixing: depth mean %.4f (exact .5), variance %.4f (exact %.4f)"%(x[:,1].mean(),x[:,1].var(),1/12))
def fit(y,A):  # residual variance after a linear + quadratic fit on the areas, for each fixed set of inputs
    n,M,_=y.shape; A=A.reshape(n,M,-1); A=A-A.mean(1,keepdims=True); A=A/A.std(1,keepdims=True); a=A.shape[-1]; F=[np.ones((n,M,1)),A]
    if a*(a+1)//2+a+1<M/5: i,j=np.triu_indices(a); F.append(A[...,i]*A[...,j])
    F=np.concatenate(F,-1); G=np.einsum("osi,osj->oij",F,F); c=np.linalg.solve(G,np.einsum("osi,osc->oic",F,y)); r=y-np.einsum("osi,oic->osc",F,c); return (r**2).sum(1)/(M-F.shape[-1])
n,M=160,700
start_ring=run(0,[8,al,np.sqrt(al/1.),1,.5],np.concatenate([boltz(80,1.) for _ in range(8)],1),24,80.,.01,13)
SYS={"magnet, barrier 0.25 kT":(0,[1,al,np.sqrt(al/.25),1,0],lambda:boltz(n,.25),3,3,4.,[0,1,2],1.),
 "magnet, barrier 1 kT":(0,[1,al,np.sqrt(al/1.),1,0],lambda:boltz(n,1.),3,3,4.,[0,1,2],1.),
 "magnet, barrier 5 kT":(0,[1,al,np.sqrt(al/5.),1,0],lambda:boltz(n,5.),3,3,4.,[0,1,2],1.),
 "magnet, barrier 40 kT":(0,[1,al,np.sqrt(al/40.),1,0],lambda:boltz(n,40.),3,3,4.,[0,1,2],1.),
 "8 coupled magnets, 1 kT each":(0,[8,al,np.sqrt(al/1.),1,.5],lambda:start_ring,24,3,4.,list(range(24)),1.),
 "plume across a river":(1,[.41],lambda:np.stack([np.zeros(n),rng.uniform(.05,.95,n)],1),2,2,2.,[0],1.),
 "vehicle 10% / 20 deg":(2,[.1,.35],lambda:np.stack([np.zeros(n),rng.normal(0,.1,n),rng.normal(0,.3,n)],1),2,2,1.,[0,1],1.),
 "vehicle 50% / 60 deg":(2,[.5,1.05],lambda:np.stack([np.zeros(n),rng.normal(0,.1,n),rng.normal(0,.3,n)],1),2,2,1.,[0,1],1.),
 "inertial navigation, attitude":(4,[1.,1.,9.81],lambda:np.tile([1.,0,0,0,0,0,0],(n,1)),6,6,1.,[0,1,2,3],1.),
 "inertial navigation, velocity":(4,[1.,1.,9.81],lambda:np.tile([1.,0,0,0,0,0,0],(n,1)),6,6,1.,[4,5,6],1.),
 "two-storey frame, random springs":(3,[(2*np.pi/.618034)**2,.15,2*.03*2*np.pi],lambda:rng.normal(size=(n,4))*[1,1.6,2*np.pi,1.6*2*np.pi],2,2,1.,[0,1],1.)}
res={}
for name,(S,p,st,q,bl,T,comp,_) in SYS.items():
    t0=time.time(); x0=st(); y,_a=nest(S,p,x0,q,bl,M,1,0,512,T,21); sp2=y[...,comp].var(1,ddof=1).sum(-1).mean(); out={"spread":float(np.sqrt(sp2))}; line=[]
    for k in (2,4,8) if q<20 else (2,4):
        m=max(128,512//k); y3,A=nest(S,p,x0,q,bl,M,k,3,m,T,22+k,True); y4,_a=nest(S,p,x0,q,bl,M,k,4,m,T,42+k)
        e3=y3[...,comp].var(1,ddof=1).sum(-1); e4=y4[...,comp].var(1,ddof=1).sum(-1)
        if S==0 and p[0]>1: ea=sum(fit(y3[...,3*s:3*s+3],A.reshape(len(x0),M,k,8,3)[:,:,:,s]).sum(-1) for s in range(8))   # each magnet sees only its own three areas
        else: ea=fit(y3[...,comp],A).sum(-1)
        b=np.random.default_rng(0).integers(0,len(x0),(4000,len(x0))); rt=np.sqrt(ea[b].mean(1)/e3[b].mean(1)); r4=np.sqrt(e4[b].mean(1)/e3[b].mean(1))
        out[str(k)]=dict(c3=float(np.sqrt(e3.mean()/sp2)),c4=float(np.sqrt(e4.mean()/sp2)),area=float(np.sqrt(ea.mean()/sp2)),area_vs_c3=[float(np.sqrt(ea.mean()/e3.mean()))]+[float(v) for v in np.percentile(rt,[2.5,97.5])],c4_vs_c3=[float(np.sqrt(e4.mean()/e3.mean()))]+[float(v) for v in np.percentile(r4,[2.5,97.5])])
        o=out[str(k)]; line.append("%d steps: %.1f / %.1f / %.1f%%, area/3 = %.2f [%.2f,%.2f]"%(k,100*o["c3"],100*o["c4"],100*o["area"],*o["area_vs_c3"]))
    res[name]=out; print("%-34s spread %.3f | left over with 3 coefs / 4 coefs / 3 + area | "%(name,out["spread"])+" | ".join(line)+"  (%.0fs)"%(time.time()-t0),flush=True)
json.dump(res,open("state_noise_candidates/left_over.json","w"),indent=1)

# ---- cell 3 of 5 ----
# Second, independent check on magnets: an explicit large-step solver that uses only the stated inputs, compared with the true end point on the same noise path.
# It also tests the scaling claim: with many coupled magnets, are each magnet's own three areas enough?
import os, subprocess, ctypes, json, time, numpy as np
from numpy.polynomial import legendre as Lg
SRC2=r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define DM 400
typedef struct{uint64_t s[4];int has;double g;}R;
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(R*r){uint64_t*s=r->s,u=rl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return u;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void sd(R*r,uint64_t s){for(int i=0;i<4;i++)r->s[i]=sm(&s);r->has=0;}
static inline double un(R*r){return (nx(r)>>11)*0x1.0p-53;}
static inline double gs(R*r){if(r->has){r->has=0;return r->g;}double u,v,s;do{u=2*un(r)-1;v=2*un(r)-1;s=u*u+v*v;}while(s>=1||s==0);double f=sqrt(-2*log(s)/s);r->g=v*f;r->has=1;return u*f;}
static inline void cr(const double*a,const double*b,double*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}
static inline void inc(const double*p,const double*x,const double*w,double dt,double*o){int n=(int)p[0];double al=p[1],nu=p[2],an=p[3],J=p[4];
 for(int s=0;s<n;s++){const double*m=x+3*s;double h[3]={0,0,an*m[2]},b[3],c[3],e[3],f[3];
  if(n>1)for(int i=0;i<3;i++)h[i]+=J*(x[3*((s+n-1)%n)+i]+x[3*((s+1)%n)+i]);
  for(int i=0;i<3;i++)b[i]=h[i]*dt+nu*w[3*s+i];cr(m,b,c);cr(m,h,e);cr(m,e,f);for(int i=0;i<3;i++)o[3*s+i]=-c[i]-al*dt*f[i];}}
static inline void step(const double*p,int d,double*x,const double*w,double dt){double a[DM],b[DM],y[DM];
 inc(p,x,w,dt,a);for(int i=0;i<d;i++)y[i]=x[i]+a[i];inc(p,y,w,dt,b);for(int i=0;i<d;i++)x[i]+=.5*(a[i]+b[i]);
 for(int s=0;s<d/3;s++){double*m=x+3*s,r=1/sqrt(m[0]*m[0]+m[1]*m[1]+m[2]*m[2]);m[0]*=r;m[1]*=r;m[2]*=r;}}
/* P: 4 x m Legendre values on the fine grid, Pi: m x 4 with P Pi = 1 for the first 3 (Pi3) and all 4 (Pi4) */
void expl(const double*p,const double*x0,int n,int k,int m,double T,const double*P,const double*Pi3,const double*Pi4,uint64_t seed,double*E){
 int ns=(int)p[0],d=3*ns;double dt=T/k/m,s0=sqrt(dt),nu=p[2];
 #pragma omp parallel for schedule(dynamic,4)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double x[4][DM];for(int a=0;a<4;a++)memcpy(x[a],x0+(size_t)o*d,8*d);
  double*dW=malloc(8*m*d),*w=malloc(8*d);
  for(int j=0;j<k;j++){double I[4][DM];memset(I,0,sizeof I);
   for(int l=0;l<m;l++)for(int c=0;c<d;c++){double g=s0*gs(&r);dW[l*d+c]=g;for(int i=0;i<4;i++)I[i][c]+=P[i*m+l]*g;}
   for(int l=0;l<m;l++)step(p,d,x[0],dW+l*d,dt);                                   /* truth */
   double A[DM],W[DM],V[DM];memset(A,0,sizeof A);memset(W,0,sizeof W);memset(V,0,sizeof V);           /* own missing area of every magnet: true minus that of the 3-coefficient path */
   for(int l=0;l<m;l++){for(int c=0;c<d;c++){w[c]=0;for(int i=0;i<3;i++)w[c]+=Pi3[l*3+i]*I[i][c];}
    const double*t=dW+l*d;for(int s=0;s<ns;s++)for(int a=0;a<3;a++){int i=3*s+(a+1)%3,h=3*s+(a+2)%3;A[3*s+a]+=.5*(W[i]*t[h]-W[h]*t[i])-.5*(V[i]*w[h]-V[h]*w[i]);}
    for(int c=0;c<d;c++){W[c]+=t[c];V[c]+=w[c];}}
   for(int l=0;l<m;l++){
    for(int c=0;c<d;c++){w[c]=0;for(int i=0;i<3;i++)w[c]+=Pi3[l*3+i]*I[i][c];}step(p,d,x[1],w,dt);            /* 3 coefficients */
    for(int c=0;c<d;c++)w[c]-=nu*A[c]/m;step(p,d,x[2],w,dt);                                                   /* 3 coefficients + own areas (bracket is a turn about the third axis) */
    for(int c=0;c<d;c++){w[c]=0;for(int i=0;i<4;i++)w[c]+=Pi4[l*4+i]*I[i][c];}step(p,d,x[3],w,dt);}}            /* 4 coefficients */
  for(int a=0;a<3;a++){double e=0;for(int c=0;c<d;c++){double z=x[a+1][c]-x[0][c];e+=z*z;}E[o*3+a]=e/ns;}
  free(dW);free(w);}}
void runm(const double*p,double*x,int n,int m,double dt,uint64_t seed){int d=3*(int)p[0];
 #pragma omp parallel for
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double w[DM],s=sqrt(dt);for(int l=0;l<m;l++){for(int c=0;c<d;c++)w[c]=s*gs(&r);step(p,d,x+(size_t)o*d,w,dt);}}}
'''
open("state_noise_candidates/magnets.c","w").write(SRC2); subprocess.run("gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o state_noise_candidates/magnets.so state_noise_candidates/magnets.c -lm",shell=True,check=True)
L2=ctypes.CDLL(os.path.abspath("state_noise_candidates/magnets.so")); Dd=ctypes.c_double; Ii=ctypes.c_int; Uu=ctypes.c_uint64; pp=lambda a:a.ctypes.data_as(ctypes.POINTER(Dd))
def runm(p,x,T,dt,seed): p=np.array(p,float); x=np.ascontiguousarray(x,float).copy(); L2.runm(pp(p),pp(x),Ii(len(x)),Ii(int(round(T/dt))),Dd(dt),Uu(seed)); return x
def expl(p,x0,k,m,T,seed):
    p=np.array(p,float); x0=np.ascontiguousarray(x0,float); u=(np.arange(m)+.5)/m; P=np.ascontiguousarray(np.stack([Lg.legval(2*u-1,np.eye(4)[i]) for i in range(4)]))
    P3=np.ascontiguousarray(P[:3].T@np.linalg.inv(P[:3]@P[:3].T)); P4=np.ascontiguousarray(P.T@np.linalg.inv(P@P.T)); E=np.empty((len(x0),3)); L2.expl(pp(p),pp(x0),Ii(len(x0)),Ii(k),Ii(m),Dd(T),pp(P),pp(P3),pp(P4),Uu(seed),pp(E)); return E
rg=np.random.default_rng(8)
def boltz2(n,De):
    z=np.empty(0)
    while len(z)<n: c=rg.uniform(-1,1,200000); z=np.r_[z,c[rg.random(200000)<np.exp(De*(c*c-1))]]
    z=z[:n]; f=rg.uniform(0,2*np.pi,n); s=np.sqrt(1-z*z); return np.stack([s*np.cos(f),s*np.sin(f),z],1)
al=.1; zz=np.linspace(-1,1,40001)
for De in (.25,1.,5.,40.):
    x=runm([1,al,np.sqrt(al/De),1,0],boltz2(40000,De),20.,.005,31); w=np.exp(De*(zz*zz-1)); print("barrier %g kT: mean z^2 after 20 time units from equilibrium %.4f, exact %.4f, standard error %.4f"%(De,(x[:,2]**2).mean(),(w*zz*zz).sum()/w.sum(),(x[:,2]**2).std()/200),flush=True)
out={}
for ns,De,J,n in ((1,.25,0,6000),(1,1.,0,6000),(1,5.,0,6000),(8,1.,.5,1500),(64,1.,.5,200)):
    p=[ns,al,np.sqrt(al/De),1,J]; x0=np.concatenate([boltz2(n,De) for _ in range(ns)],1)
    if ns>1: x0=runm(p,x0,60.,.01,32)
    a=runm(p,x0,4.,1/256,33); b=runm(p,x0,4.,1/256,34); sp=np.sqrt(((a-b)**2).sum(-1).mean()/ns/2); t0=time.time(); r={}
    for k in (2,4,8):
        E=expl(p,x0,k,512//k*2,4.,40+k); e=np.sqrt(E.mean(0))/sp; bb=np.random.default_rng(1).integers(0,n,(2000,n)); q=np.sqrt(E[bb,1].mean(1)/E[bb,0].mean(1)); r[k]=[float(v) for v in e]+[float(v) for v in np.percentile(q,[2.5,97.5])]
    out[f"{ns} magnets, {De} kT"]=dict(spread=float(sp),**{str(k):v for k,v in r.items()})
    print("%2d magnet(s), barrier %g kT, spread per magnet %.3f, explicit solver error as %% of spread (3 coefs / 4 coefs / 3 + own areas): "%(ns,De,sp)+" | ".join("%d steps %.1f / %.1f / %.1f, area/3 = %.2f [%.2f,%.2f]"%(k,100*v[0],100*v[2],100*v[1],v[1]/v[0],v[3],v[4]) for k,v in r.items())+"  (%.0fs)"%(time.time()-t0),flush=True)
json.dump(out,open("state_noise_candidates/magnets_explicit.json","w"),indent=1)

# ---- cell 4 of 5 ----
# Same check as the last cell; its C function is renamed because "expl" is already a maths-library name
import os, subprocess, ctypes, json, time, numpy as np
from numpy.polynomial import legendre as Lg
s=open("state_noise_candidates/magnets.c").read().replace("void expl(","void solve_big_steps("); open("state_noise_candidates/magnets.c","w").write(s)
subprocess.run("gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o state_noise_candidates/magnets.so state_noise_candidates/magnets.c -lm",shell=True,check=True)
L2=ctypes.CDLL(os.path.abspath("state_noise_candidates/magnets.so")); Dd=ctypes.c_double; Ii=ctypes.c_int; Uu=ctypes.c_uint64; pp=lambda a:a.ctypes.data_as(ctypes.POINTER(Dd))
def runm(p,x,T,dt,seed): p=np.array(p,float); x=np.ascontiguousarray(x,float).copy(); L2.runm(pp(p),pp(x),Ii(len(x)),Ii(int(round(T/dt))),Dd(dt),Uu(seed)); return x
def big(p,x0,k,m,T,seed):
    p=np.array(p,float); x0=np.ascontiguousarray(x0,float); u=(np.arange(m)+.5)/m; P=np.ascontiguousarray(np.stack([Lg.legval(2*u-1,np.eye(4)[i]) for i in range(4)]))
    P3=np.ascontiguousarray(P[:3].T@np.linalg.inv(P[:3]@P[:3].T)); P4=np.ascontiguousarray(P.T@np.linalg.inv(P@P.T)); E=np.empty((len(x0),3)); L2.solve_big_steps(pp(p),pp(x0),Ii(len(x0)),Ii(k),Ii(m),Dd(T),pp(P),pp(P3),pp(P4),Uu(seed),pp(E)); return E
rg=np.random.default_rng(8)
def boltz2(n,De):
    z=np.empty(0)
    while len(z)<n: c=rg.uniform(-1,1,200000); z=np.r_[z,c[rg.random(200000)<np.exp(De*(c*c-1))]]
    z=z[:n]; f=rg.uniform(0,2*np.pi,n); s=np.sqrt(1-z*z); return np.stack([s*np.cos(f),s*np.sin(f),z],1)
al=.1; zz=np.linspace(-1,1,40001)
for De in (.25,1.,5.,40.):
    x=runm([1,al,np.sqrt(al/De),1,0],boltz2(40000,De),20.,.005,31); w=np.exp(De*(zz*zz-1)); print("barrier %g kT: mean z^2 after 20 time units from equilibrium %.4f, exact %.4f, standard error %.4f"%(De,(x[:,2]**2).mean(),(w*zz*zz).sum()/w.sum(),(x[:,2]**2).std()/200),flush=True)
out={}
for ns,De,J,n in ((1,.25,0,6000),(1,1.,0,6000),(1,5.,0,6000),(8,1.,.5,1500),(64,1.,.5,200)):
    p=[ns,al,np.sqrt(al/De),1,J]; x0=np.concatenate([boltz2(n,De) for _ in range(ns)],1)
    if ns>1: x0=runm(p,x0,60.,.01,32)
    a=runm(p,x0,4.,1/256,33); b=runm(p,x0,4.,1/256,34); sp=np.sqrt(((a-b)**2).sum(-1).mean()/ns/2); t0=time.time(); r={}
    for k in (2,4,8):
        E=big(p,x0,k,512//k*2,4.,40+k); e=np.sqrt(E.mean(0))/sp; bb=np.random.default_rng(1).integers(0,n,(2000,n)); q=np.sqrt(E[bb,1].mean(1)/E[bb,0].mean(1)); r[k]=[float(v) for v in e]+[float(v) for v in np.percentile(q,[2.5,97.5])]
    out[f"{ns} magnets, {De} kT"]=dict(spread=float(sp),**{str(k):v for k,v in r.items()})
    print("%2d magnet(s), barrier %g kT, spread per magnet %.3f, explicit solver error as %% of spread (3 coefs / 4 coefs / 3 + own areas): "%(ns,De,sp)+" | ".join("%d steps %.1f / %.1f / %.1f, area/3 = %.2f [%.2f,%.2f]"%(k,100*v[0],100*v[2],100*v[1],v[1]/v[0],v[3],v[4]) for k,v in r.items())+"  (%.0fs)"%(time.time()-t0),flush=True)
json.dump(out,open("state_noise_candidates/magnets_explicit.json","w"),indent=1)

# ---- cell 5 of 5 ----
# Same magnet, two questions: how far off is one path, and how far off is the average, when the area is left out?
# And: what weight does the area get in a Feynman-Kac expansion (the quantity a signature loss would use)?
import os, subprocess, ctypes, numpy as np
from numpy.polynomial import legendre as Lg
D0="state_noise_candidates/"; src=open(D0+"magnets.c").read()
add=r'''
void ends4(const double*p,const double*x0,int n,int k,int m,double T,const double*P,const double*Pi3,const double*Pi4,uint64_t seed,double*X,double*Aw){
 double dt=T/k/m,s0=sqrt(dt),nu=p[2];
 #pragma omp parallel for schedule(static)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double x[4][DM],Wt[3]={0,0,0},*dW=malloc(24*m),w[3];for(int a=0;a<4;a++)memcpy(x[a],x0,24);for(int a=0;a<3;a++)Aw[o*3+a]=0;
  for(int j=0;j<k;j++){double I[4][3]={{0}},A[3]={0},W[3]={0},V[3]={0};
   for(int l=0;l<m;l++)for(int c=0;c<3;c++){double g=s0*gs(&r);dW[l*3+c]=g;for(int i=0;i<4;i++)I[i][c]+=P[i*m+l]*g;}
   for(int l=0;l<m;l++){const double*t=dW+l*3;step(p,3,x[0],t,dt);for(int c=0;c<3;c++){w[c]=0;for(int i=0;i<3;i++)w[c]+=Pi3[l*3+i]*I[i][c];}
    for(int a=0;a<3;a++){int i=(a+1)%3,h=(a+2)%3;A[a]+=.5*(W[i]*t[h]-W[h]*t[i])-.5*(V[i]*w[h]-V[h]*w[i]);Aw[o*3+a]+=.5*(Wt[i]*t[h]-Wt[h]*t[i]);}
    for(int c=0;c<3;c++){W[c]+=t[c];V[c]+=w[c];Wt[c]+=t[c];}}
   for(int l=0;l<m;l++){for(int c=0;c<3;c++){w[c]=0;for(int i=0;i<3;i++)w[c]+=Pi3[l*3+i]*I[i][c];}step(p,3,x[1],w,dt);for(int c=0;c<3;c++)w[c]-=nu*A[c]/m;step(p,3,x[2],w,dt);
    for(int c=0;c<3;c++){w[c]=0;for(int i=0;i<4;i++)w[c]+=Pi4[l*4+i]*I[i][c];}step(p,3,x[3],w,dt);}}
  for(int a=0;a<4;a++)memcpy(X+(size_t)o*12+3*a,x[a],24);free(dW);}}
'''
open(D0+"path_vs_average.c","w").write(src+add); subprocess.run(f"gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o {D0}path_vs_average.so {D0}path_vs_average.c -lm",shell=True,check=True)
L=ctypes.CDLL(os.path.abspath(D0+"path_vs_average.so")); dd=ctypes.c_double; ii=ctypes.c_int; pp=lambda a:a.ctypes.data_as(ctypes.POINTER(dd))
def ends(De,m0,n,k,m,T,seed,al=.1):
    p=np.array([1,al,np.sqrt(al/De),1,0.]); u=(np.arange(m)+.5)/m; P=np.ascontiguousarray(np.stack([Lg.legval(2*u-1,np.eye(4)[i]) for i in range(4)])); m0=np.array(m0,float)
    P3=np.ascontiguousarray(P[:3].T@np.linalg.inv(P[:3]@P[:3].T)); P4=np.ascontiguousarray(P.T@np.linalg.inv(P@P.T)); X=np.empty((n,4,3)); A=np.empty((n,3))
    L.ends4(pp(p),pp(m0),ii(n),ii(k),ii(m),dd(T),pp(P),pp(P3),pp(P4),ctypes.c_uint64(seed),pp(X),pp(A)); return X,A
names=["3 coefs","3 + area","4 coefs"]; m0=np.array([.6,.6,np.sqrt(1-.72)])
print("One path against the average, magnet with barrier 1 kT, 4 time units, fixed start")
for k in (2,4,8):
    X,_=ends(1.,m0,200000,k,512//k,4.,50+k); t=X[:,0]; sp=np.sqrt(t.var(0).sum())
    for a,nm in enumerate(names):
        d=X[:,a+1]-t; mean=d.mean(0); se=np.sqrt((d.var(0)/len(d)).sum()); print("  %d steps, %-8s: one path off by %.1f%% of the spread, the average off by %.2f%% (noise level %.2f%%)"%(k,nm,100*np.sqrt((d**2).sum(1).mean())/sp,100*np.sqrt((mean**2).sum())/sp,100*se/sp))
# weight of the area in the expansion of the payoff m_x(T): E[Y A]/Var(A); prediction = slope of u along the bracket direction, -nu^2 (e_3 x m)
T=.2; De=1.; nu2=.1/De; n=2_000_000; X,A=ends(De,m0,n,1,64,T,77); Y=X[:,0,0]; a12=A[:,2]; est=(Y*a12).mean()/(a12**2).mean(); se=(Y*a12).std()/np.sqrt(n)/(a12**2).mean()
b=np.cross([0,0,1.],m0); e=.05; rot=lambda s:np.array([m0[0]*np.cos(s)-m0[1]*np.sin(s),m0[0]*np.sin(s)+m0[1]*np.cos(s),m0[2]])
up=ends(De,rot(e),n//4,1,64,T,78)[0][:,0,0].mean(); um=ends(De,rot(-e),n//4,1,64,T,78)[0][:,0,0].mean(); print("Area weight in the FK expansion, magnet: measured %.4f +- %.4f, slope of u along the bracket direction %.4f"%(est,se,-nu2*(up-um)/(2*e)))
# control: constant (commuting) noise, as in the heat equation
rg=np.random.default_rng(4); n=400000; m=128; W=np.zeros((n,2)); Ah=np.zeros(n)
for l in range(m): dW=rg.normal(size=(n,2))*np.sqrt(1/m); Ah+=.5*(W[:,0]*dW[:,1]-W[:,1]*dW[:,0]); W+=dW
Y=np.sin(.7+.6*W[:,0])*np.cos(.3+.6*W[:,1])+np.sin(1+.5*W.sum(1)); est=(Y*Ah).mean()/(Ah**2).mean(); print("Area weight, constant noise (heat equation): measured %.4f +- %.4f, exact 0; weight of the product W1 W2 for scale: %.4f"%(est,(Y*Ah).std()/np.sqrt(n)/(Ah**2).mean(),(Y*W[:,0]*W[:,1]).mean()))
