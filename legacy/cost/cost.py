"""Cost of the inputs and of solvers with the same inputs.

Frozen record of the original session. Paths are those of that session.
"""

# ---- cell 1 of 7 ----
# What do the added parts cost, and when does a learned map pay off?
import os; os.environ["XLA_FLAGS"]="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, jax, jax.numpy as jnp, time, json
from functools import partial
key=jax.random.PRNGKey(0); K=16
def mlp_init(k,s): ks=jax.random.split(k,len(s)-1); return [(jax.random.normal(q,(a,b))/np.sqrt(a),jnp.zeros(b)) for q,a,b in zip(ks,s[:-1],s[1:])]
def mlp(p,x):
    for W,b in p[:-1]: x=jax.nn.silu(x@W+b)
    return x@p[-1][0]+p[-1][1]
nw=lambda s: sum(a*b+b for a,b in zip(s[:-1],s[1:]))
def timed(f,*a,rep=40):
    f=jax.jit(f); jax.block_until_ready(f(*a)); t=[]
    for _ in range(rep): s=time.perf_counter(); jax.block_until_ready(f(*a)); t.append(time.perf_counter()-s)
    return float(np.median(t))
def coefs(k,B,blocks,q):   # draws: 3 coefficients per channel and the areas inside each block of q channels
    z=jax.random.normal(k,(B,blocks,K,q)); c=1/jnp.sqrt(4*jnp.arange(1,K)**2-1.); i,j=np.triu_indices(q,1)
    al=jnp.einsum("n,...np->...p",c,z[...,:-1,:][...,i]*z[...,1:,:][...,j]-z[...,1:,:][...,i]*z[...,:-1,:][...,j]) if len(i)*blocks<200000 else None
    return z[...,:3,:],al+jax.random.normal(jax.random.fold_in(k,1),al.shape)/np.sqrt(2*K-1)
def only(k,B,blocks,q): return jax.random.normal(k,(B,blocks,3,q))
# second-order step by automatic differentiation: one derivative for the products, m for the area term
def phi2(V0,V,x,h,dW,A):
    VW=lambda y: V(y)@dW; Vx=V(x); U=Vx@A; a=jax.jvp(VW,(x,),(Vx@dW,))[1]; cols=jax.vmap(lambda u,e: jax.jvp(lambda y: V(y)@e,(x,),(u,))[1],in_axes=(1,0))(U,jnp.eye(A.shape[0])); return x+h*V0(x)+Vx@dW+.5*a+cols.sum(0)
eul=lambda V0,V,x,h,dW: x+h*V0(x)+V(x)@dW
car0=lambda x: jnp.stack([jnp.cos(x[2]),jnp.sin(x[2]),-x[2]-x[1]]); carV=lambda x: jnp.stack([jnp.stack([.5*jnp.cos(x[2]),.5*jnp.sin(x[2]),0.]),jnp.array([0.,0.,1.05])],1)
def rotm(O,v): t=jnp.sqrt((O**2).sum(-1,keepdims=True)+1e-20); k=O/t; return v*jnp.cos(t)+jnp.cross(k,v)*jnp.sin(t)+k*(k*v).sum(-1,keepdims=True)*(1-jnp.cos(t))
def magstep(m,h,dW,A,J): H=m*jnp.array([0,0,1.])+J*(jnp.roll(m,1,-2)+jnp.roll(m,-1,-2)); return rotm(h*(H+.1*jnp.cross(m,H))+.316*dW-.1*A,m)
B=4096; us=lambda t: t/B*1e6; out={}
for nm,blocks,q,d,sizes in (("vehicle",1,2,3,[3+2+7,64,64,64]),("one magnet",1,3,3,[3+2+12,64,64,64]),("64 magnets",64,3,192,[192+2+768,512,512,512])):
    pf,pg=mlp_init(key,sizes+[d]),mlp_init(jax.random.fold_in(key,9),sizes+[d*blocks*q if blocks==1 else d*3//1]); inp=jnp.zeros((B,sizes[0])); net=timed(lambda x:(mlp(pf,x),mlp(pg,x)),inp,rep=15 if blocks>1 else 40)
    t0=timed(partial(only,B=B,blocks=blocks,q=q),key); t1=timed(partial(coefs,B=B,blocks=blocks,q=q),key)
    if nm=="vehicle":
        x=jax.random.normal(key,(B,3)); w=jax.random.normal(key,(B,2)); a=jax.random.normal(key,(B,)); Am=jnp.stack([jnp.stack([0*a,a],-1),jnp.stack([-a,0*a],-1)],1); s0=timed(jax.vmap(lambda x,w: eul(car0,carV,x,.5,w)),x,w); s1=timed(jax.vmap(lambda x,w,A: phi2(car0,carV,x,.5,w,A)),x,w,Am)
    else:
        m=jax.random.normal(key,(B,blocks,3)); m/=jnp.linalg.norm(m,axis=-1,keepdims=True); w=jax.random.normal(key,(B,blocks,3)); s0=timed(lambda m,w: rotm(.5*m*jnp.array([0,0,1.])+.316*w,m),m,w); s1=timed(lambda m,w,A: magstep(m,.5,w,A,.5 if blocks>1 else 0.),m,w,w)
    W=nw(sizes+[d])+nw(sizes+[d*blocks*q if blocks==1 else d*3]); out[nm]=dict(weights=W,net=us(net),noise_plain=us(t0),noise_area=us(t1),step_first=us(s0),step_second=us(s1))
    print("%-11s network of %s weights %.2f us per sample | drawing noise %.3f -> with areas %.3f | small step, first order %.3f -> second order with area %.3f | added total %.3f us = %.0f%% of one network evaluation"%(nm,format(W,","),us(net),us(t0),us(t1),us(s0),us(s1),us(t1+s1-t0-s0),100*(t1+s1-t0-s0)/net),flush=True)
# noise fields given by a network: cost of the area term by automatic differentiation
for m in (2,3,6):
    p=mlp_init(key,[6,64,64,64,6*m]); V=lambda y: mlp(p,y).reshape(6,m); x=jax.random.normal(key,(B,6)); w=jax.random.normal(key,(B,m)); A=jax.random.normal(key,(B,m,m)); A=A-A.transpose(0,2,1); a=timed(jax.vmap(V),x); b=timed(jax.vmap(lambda x,w,A: phi2(lambda y:0*y,V,x,.5,w,A)),x,w,A); print("noise fields as a network, %d channels: second-order step costs %.1f evaluations of that network"%(m,b/a))
# all pairs: how the areas grow
for q in (3,10,30,100,300):
    P=q*(q-1)//2; b=max(1,min(256,20000//q)); 
    if q<=300: t=timed(partial(coefs,B=b,blocks=1,q=q),key,rep=8)/b*1e6; print("every pair non-commuting, %4d channels: %7s areas per step, %9.1f us to draw"%(q,format(P,","),t))
print("32 x 32 colour image, 3,072 channels, every pair: %s areas"%format(3072*3071//2,","))
os.makedirs("viability",exist_ok=True); json.dump(out,open("viability/cost.json","w"),indent=1)

# ---- cell 2 of 7 ----
# How many ordinary solver steps (fed the same area) match the best a learned map could do in 4 steps?
import os, json, glob, subprocess, ctypes, numpy as np, time
os.makedirs("viability",exist_ok=True)
C=r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define DM 96
typedef struct{uint64_t s[4];int has;double g;}R;
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(R*r){uint64_t*s=r->s,u=rl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return u;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void sd(R*r,uint64_t s){for(int i=0;i<4;i++)r->s[i]=sm(&s);r->has=0;}
static inline double un(R*r){return (nx(r)>>11)*0x1.0p-53;}
static inline double gs(R*r){if(r->has){r->has=0;return r->g;}double u,v,s;do{u=2*un(r)-1;v=2*un(r)-1;s=u*u+v*v;}while(s>=1||s==0);double f=sqrt(-2*log(s)/s);r->g=v*f;r->has=1;return u*f;}
static inline void cr(const double*a,const double*b,double*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}
static inline void field(const double*p,const double*x,int s,double*h){int n=(int)p[0];const double*m=x+3*s;h[0]=h[1]=0;h[2]=p[3]*m[2];if(n>1)for(int i=0;i<3;i++)h[i]+=p[4]*(x[3*((s+n-1)%n)+i]+x[3*((s+1)%n)+i]);}
static inline void turn(const double*O,const double*v,double*o){double t=sqrt(O[0]*O[0]+O[1]*O[1]+O[2]*O[2]);if(t<1e-15){memcpy(o,v,24);return;}double k[3]={O[0]/t,O[1]/t,O[2]/t},c=cos(t),s=sin(t),q=(k[0]*v[0]+k[1]*v[1]+k[2]*v[2])*(1-c),z[3];cr(k,v,z);for(int i=0;i<3;i++)o[i]=v[i]*c+z[i]*s+k[i]*q;}
/* magnets: one known step, base state x0, field and damping from state y, times frac */
static inline void mstep(const double*p,int n,const double*x0,const double*y,double h,const double*w,const double*A,double fr,double*o){double al=p[1],nu=p[2];
 for(int s=0;s<n;s++){double H[3],e[3],O[3];field(p,y,s,H);cr(y+3*s,H,e);for(int i=0;i<3;i++)O[i]=fr*(h*(H[i]+al*e[i])+nu*w[3*s+i]-(A?nu*nu*A[3*s+i]:0));turn(O,x0+3*s,o+3*s);}}
static inline void heun(const double*p,int S,int d,double*x,const double*w,double dt){double a[DM],b[DM],y[DM];
 for(int k=0;k<2;k++){const double*z=k?y:x;double*o=k?b:a;
  if(S==0){for(int s=0;s<d/3;s++){double H[3],c[3],e[3],f[3],q[3];const double*m=z+3*s;field(p,z,s,H);for(int i=0;i<3;i++)q[i]=H[i]*dt+p[2]*w[3*s+i];cr(m,q,c);cr(m,H,e);cr(m,e,f);for(int i=0;i<3;i++)o[3*s+i]=-c[i]-p[1]*dt*f[i];}}
  else{double r=dt+p[0]*w[0];o[0]=cos(z[2])*r;o[1]=sin(z[2])*r;o[2]=-(z[2]+z[1])*dt+p[1]*w[1];}
  if(!k)for(int i=0;i<d;i++)y[i]=x[i]+a[i];}
 for(int i=0;i<d;i++)x[i]+=.5*(a[i]+b[i]);
 if(S==0)for(int s=0;s<d/3;s++){double*m=x+3*s,r=1/sqrt(m[0]*m[0]+m[1]*m[1]+m[2]*m[2]);m[0]*=r;m[1]*=r;m[2]*=r;}}
static inline void car(const double*p,const double*z,double h,const double*w,double A,double*o){double c=cos(z[2]),s=sin(z[2]),r=h+p[0]*w[0],b=p[0]*p[1]*A;o[0]=c*r+s*b;o[1]=s*r-c*b;o[2]=-(z[2]+z[1])*h+p[1]*w[1];}
/* E: n x L x 4 squared errors; solvers: one evaluation with / without area, two evaluations with / without area. V: n squared distance between two noises from one start */
void compare(int S,const double*p,int d,int q,const double*x0,int n,int m,double T,int L,const int*Ks,uint64_t seed,double*E,double*V){double dt=T/m,s0=sqrt(dt);
 #pragma omp parallel for schedule(dynamic,8)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*dW=malloc(8*(size_t)m*q),x[DM],y[DM];
  for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);memcpy(y,x0+(size_t)o*d,8*d);for(int l=0;l<m;l++)heun(p,S,d,y,dW+l*q,dt);
  for(int a=0;a<L;a++){int K=Ks[a],mm=m/K;double z[4][DM],h=T/K;for(int b=0;b<4;b++)memcpy(z[b],x0+(size_t)o*d,8*d);
   for(int j=0;j<K;j++){double W[DM]={0},A[DM]={0};
    for(int l=j*mm;l<(j+1)*mm;l++){const double*w=dW+l*q;if(S==0){for(int s=0;s<q/3;s++)for(int c=0;c<3;c++){int i=3*s+(c+1)%3,g=3*s+(c+2)%3;A[3*s+c]+=.5*(W[i]*w[g]-W[g]*w[i]);}}else A[0]+=.5*(W[0]*w[1]-W[1]*w[0]);for(int c=0;c<q;c++)W[c]+=w[c];}
    for(int b=0;b<4;b++){double t[DM],u[DM],v[DM];int area=!(b&1);
     if(S==0){if(b<2){mstep(p,d/3,z[b],z[b],h,W,area?A:0,1,t);memcpy(z[b],t,8*d);}
      else{mstep(p,d/3,z[b],z[b],h,W,area?A:0,.5,t);mstep(p,d/3,z[b],t,h,W,area?A:0,1,u);memcpy(z[b],u,8*d);}}
     else{car(p,z[b],h,W,area?A[0]:0,t);if(b<2){double c=cos(z[b][2]),s=sin(z[b][2]),g=.5*p[0]*p[1]*W[0]*W[1];z[b][0]+=t[0]-s*g;z[b][1]+=t[1]+c*g;z[b][2]+=t[2];}
      else{for(int i=0;i<3;i++)v[i]=z[b][i]+.5*t[i];car(p,v,h,W,area?A[0]:0,u);for(int i=0;i<3;i++)z[b][i]+=u[i];}}}}
   for(int b=0;b<4;b++){double e=0;for(int i=0;i<d;i++)e+=(z[b][i]-y[i])*(z[b][i]-y[i]);E[((size_t)o*L+a)*4+b]=e;}}
  memcpy(x,x0+(size_t)o*d,8*d);for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);for(int l=0;l<m;l++)heun(p,S,d,x,dW+l*q,dt);double e=0;for(int i=0;i<d;i++)e+=(x[i]-y[i])*(x[i]-y[i]);V[o]=.5*e;free(dW);}}
/* bring ring-coupled magnets to equilibrium */
void settle(const double*p,int d,double*x,int n,int m,double dt,uint64_t seed){
 #pragma omp parallel for
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double w[DM],s=sqrt(dt);for(int l=0;l<m;l++){for(int c=0;c<d;c++)w[c]=s*gs(&r);heun(p,0,d,x+(size_t)o*d,w,dt);}}}
'''
open("viability/solvers.c","w").write(C)
print(subprocess.run("gcc -O3 -march=native -fopenmp -shared -fPIC viability/solvers.c -o viability/solvers.so -lm",shell=True,capture_output=True,text=True).stderr[:1500])
L=ctypes.CDLL(os.path.abspath("viability/solvers.so")); P=lambda a: a.ctypes.data_as(ctypes.c_void_p); D=ctypes.c_double; U=ctypes.c_uint64
rng=np.random.default_rng(5)
def eq_start(n,delta):
    out=[]; 
    while sum(len(o) for o in out)<n: z=rng.uniform(-1,1,4*n); out.append(z[rng.random(4*n)<np.exp(delta*(z*z-1))])
    z=np.concatenate(out)[:n]; a=rng.uniform(0,2*np.pi,n); s=np.sqrt(1-z*z); return np.stack([s*np.cos(a),s*np.sin(a),z],1)
Ks=np.array([1,2,4,8,16,32,64,128,256],dtype=np.int32); saved=json.load(open("/home/claude/results/state_noise_candidates/left_over.json")); res={}
def need(err,target):  # steps at which the solver error falls to the target, by a straight line in logs
    for i in range(len(Ks)-1):
        if err[i]>=target>err[i+1]: f=np.log(err[i]/target)/np.log(err[i]/err[i+1]); return float(Ks[i]*2**f)
    return float("nan")
for name,S,p,d,q,n,T,key in (("one magnet, 1 kT",0,[1,.1,np.sqrt(.1/1),1.,0.],3,3,4000,4.,"magnet, barrier 1 kT"),("one magnet, 5 kT",0,[1,.1,np.sqrt(.1/5),1.,0.],3,3,4000,4.,"magnet, barrier 5 kT"),("8 coupled magnets, 1 kT",0,[8,.1,np.sqrt(.1/1),1.,.5],24,24,1500,4.,None),("vehicle 50% / 60 deg",2,[.5,np.pi/3],3,2,4000,1.,"vehicle 50% / 60 deg")):
    p=np.array(p+[0.]*3,dtype=float); x0=np.zeros((n,d))
    if S==0: x0=np.concatenate([eq_start(n,p[1]/p[2]**2) for _ in range(d//3)],1).copy()
    if S==0 and d>3: L.settle(P(p),d,P(x0),n,6000,D(.01),U(3))
    E=np.zeros((n,len(Ks),4)); V=np.zeros(n); t=time.time(); L.compare(S,P(p),d,q,P(x0),n,8192,D(T),len(Ks),P(Ks),U(11),P(E),P(V))
    sp=np.sqrt(V.mean()); e=100*np.sqrt(E.mean(0))/sp; se=100*np.sqrt(E.mean(0))*.5*(E.std(0)/np.sqrt(n)/E.mean(0))/sp
    fl={k:100*saved[key][k]["area"] for k in ("2","4","8")} if key else {"2":17.351,"4":5.697,"8":2.249}
    print("\n%s: spread %.4f (saved %s) %.1f s"%(name,sp,saved[key]["spread"] if key else "explicit .8300 per magnet",time.time()-t))
    print("   steps            "+" ".join("%7d"%k for k in Ks))
    for b,lab in enumerate(("1 eval, area","1 eval, none","2 evals, area","2 evals, none")): print("   %-15s %s"%(lab," ".join("%7.2f"%v for v in e[:,b])))
    print("   standard error, 2 evals with area: "+" ".join("%.2f"%v for v in se[:,2]))
    print("   best possible learned map with 3 coefficients + area at 2/4/8 steps: "+" / ".join("%.2f"%fl[k] for k in ("2","4","8")))
    for k in ("2","4","8"): print("     to match %s map steps: 1-eval solver %.1f steps, 2-eval solver %.1f steps (%.0f evaluations), without area: 2-eval %.0f steps"%(k,need(e[:,0],fl[k]),need(e[:,2],fl[k]),2*need(e[:,2],fl[k]),need(e[:,3],fl[k])))
    res[name]=dict(steps=Ks.tolist(),err=e.tolist(),spread=float(sp),best_map=fl,match_1eval={k:need(e[:,0],fl[k]) for k in fl},match_2eval={k:need(e[:,2],fl[k]) for k in fl})
json.dump(res,open("viability/solver_vs_map.json","w"),indent=1)
sec={}
for f in glob.glob("/home/claude/results/ssfm_area_test/main/*.json"):
    j=json.load(open(f)); sec.setdefault(os.path.basename(f).split("_")[0],[]).append(j["seconds"])
print("\ntraining seconds in test 1 by arm:",{k:(round(np.mean(v),1),round(np.std(v,ddof=1),1),len(v)) for k,v in sorted(sec.items())})

# ---- cell 3 of 7 ----
# (a) An ordinary solver fed the same inputs as the map: smooth path from 3 coefficients + area, then Runge-Kutta. (b) A cheaper way to draw the area. (c) Time of a whole step.
import os, json, subprocess, ctypes, numpy as np, time
src=open("viability/solvers.c").read()+r'''
static inline void rhs(int S,const double*p,int d,const double*z,double h,const double*w,const double*A,double*o){
 if(S==0){for(int s=0;s<d/3;s++){double H[3],e[3],O[3];const double*m=z+3*s;field(p,z,s,H);cr(m,H,e);for(int i=0;i<3;i++)O[i]=h*(H[i]+p[1]*e[i])+p[2]*w[3*s+i]-p[2]*p[2]*A[3*s+i];cr(O,m,o+3*s);}}
 else{double c=cos(z[2]),s=sin(z[2]),r=h+p[0]*w[0],b=p[0]*p[1]*A[0];o[0]=c*r+s*b;o[1]=s*r-c*b;o[2]=-(z[2]+z[1])*h+p[1]*w[1];}}
void path_ode(int S,const double*p,int d,int q,const double*x0,int n,int m,double T,int L,const int*Ks,int nS,const int*Ss,uint64_t seed,double*E){double dt=T/m,s0=sqrt(dt);
 #pragma omp parallel for schedule(dynamic,8)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*dW=malloc(8*(size_t)m*q),y[DM];
  for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);memcpy(y,x0+(size_t)o*d,8*d);for(int l=0;l<m;l++)heun(p,S,d,y,dW+l*q,dt);
  for(int a=0;a<L;a++)for(int u=0;u<nS;u++)for(int g=0;g<2;g++){int K=Ks[a],mm=m/K,Q=Ss[u];double z[DM],h=T/K;memcpy(z,x0+(size_t)o*d,8*d);
   for(int j=0;j<K;j++){double I[3][DM]={{0}},W[DM]={0},A[DM]={0};int na=S==0?q:1;
    for(int l=0;l<mm;l++){const double*w=dW+(j*mm+l)*q;double v=2*(l+.5)/mm-1,P2=1.5*v*v-.5;for(int c=0;c<q;c++){I[0][c]+=w[c];I[1][c]+=v*w[c];I[2][c]+=P2*w[c];}
     if(g==0)for(int c=0;c<na;c++){int i=S==0?3*(c/3)+(c+1)%3:0,k=S==0?3*(c/3)+(c+2)%3:1;A[c]+=.5*(W[i]*w[k]-W[k]*w[i]);}
     for(int c=0;c<q;c++)W[c]+=w[c];}
    if(g==0)for(int c=0;c<na;c++){int i=S==0?3*(c/3)+(c+1)%3:0,k=S==0?3*(c/3)+(c+2)%3:1;for(int e=1;e<3;e++)A[c]-=.5*h*sqrt((2*e-1)*(2*e+1.))/h*(I[e-1][i]*I[e][k]-I[e][i]*I[e-1][k])/sqrt(4*e*e-1.);}
    for(int f=0;f<Q;f++){double k1[DM],k2[DM],k3[DM],k4[DM],t[DM],wd[3][DM];
     for(int b=0;b<3;b++){double v=2*(f+.5*b)/Q-1;for(int c=0;c<q;c++)wd[b][c]=I[0][c]+3*v*I[1][c]+5*(1.5*v*v-.5)*I[2][c];}
     rhs(S,p,d,z,h,wd[0],A,k1);for(int i=0;i<d;i++)t[i]=z[i]+.5*k1[i]/Q;rhs(S,p,d,t,h,wd[1],A,k2);for(int i=0;i<d;i++)t[i]=z[i]+.5*k2[i]/Q;rhs(S,p,d,t,h,wd[1],A,k3);for(int i=0;i<d;i++)t[i]=z[i]+k3[i]/Q;rhs(S,p,d,t,h,wd[2],A,k4);
     for(int i=0;i<d;i++)z[i]+=(k1[i]+2*k2[i]+2*k3[i]+k4[i])/(6*Q);}
    if(S==0)for(int s=0;s<d/3;s++){double*M=z+3*s,c=1/sqrt(M[0]*M[0]+M[1]*M[1]+M[2]*M[2]);M[0]*=c;M[1]*=c;M[2]*=c;}}
   double e=0;for(int i=0;i<d;i++)e+=(z[i]-y[i])*(z[i]-y[i]);E[((((size_t)o*L+a)*nS+u)*2)+g]=e;}
  free(dW);}}
'''
open("viability/path_solver.c","w").write(src)
print(subprocess.run("gcc -O3 -march=native -fopenmp -shared -fPIC viability/path_solver.c -o viability/path_solver.so -lm",shell=True,capture_output=True,text=True).stderr[:1500])
L2=ctypes.CDLL(os.path.abspath("viability/path_solver.so")); P=lambda a: a.ctypes.data_as(ctypes.c_void_p); D=ctypes.c_double; U=ctypes.c_uint64
rng=np.random.default_rng(5); K3=np.array([1,2,4,8,16],dtype=np.int32); Ss=np.array([1,2,4],dtype=np.int32); out={}
sv=json.load(open("viability/solver_vs_map.json"))
for name,S,p,d,q,n,T,key in (("one magnet, 1 kT",0,[1,.1,np.sqrt(.1/1),1.,0.],3,3,4000,4.,"magnet, barrier 1 kT"),("one magnet, 5 kT",0,[1,.1,np.sqrt(.1/5),1.,0.],3,3,4000,4.,"magnet, barrier 5 kT"),("vehicle 50% / 60 deg",2,[.5,np.pi/3],3,2,4000,1.,"vehicle 50% / 60 deg")):
    p=np.array(p+[0.]*3,dtype=float); x0=np.zeros((n,d)); x0=eq_start(n,p[1]/p[2]**2).copy() if S==0 else x0
    E=np.zeros((n,len(K3),len(Ss),2)); L2.path_ode(S,P(p),d,q,P(x0),n,4096,D(T),len(K3),P(K3),len(Ss),P(Ss),U(11),P(E)); e=100*np.sqrt(E.mean(0))/sv[name]["spread"]
    f=saved[key]; print("\n%s, error in %% of spread, steps %s"%(name,K3.tolist()))
    for u,s in enumerate(Ss): print("   smooth path + area, Runge-Kutta %d evaluations per step: %s | without area: %s"%(4*s," ".join("%6.2f"%v for v in e[:,u,0])," ".join("%6.2f"%v for v in e[:,u,1])))
    print("   best possible map at 2/4/8 steps, 3 coefficients + area: %s | 3 coefficients: %s"%(" ".join("%.2f"%(100*f[k]["area"]) for k in "248")," ".join("%.2f"%(100*f[k]["c3"]) for k in "248"))); out[name]=e.tolist()
json.dump(out,open("viability/path_solver.json","w"),indent=1)
# (b) area from 3 coefficients + one more + a Gaussian remainder, against the exact law (density sech(pi a/2)/2, variance 1, kurtosis 5)
def draw(n,K,r): z=r.standard_normal((K,2,n)); return sum((z[k-1,0]*z[k,1]-z[k,0]*z[k-1,1])/np.sqrt(4*k*k-1) for k in range(1,K))+r.standard_normal(n)/np.sqrt(2*K-1)
r=np.random.default_rng(1); N=4_000_000; cdf=lambda a: 2/np.pi*np.arctan(np.exp(np.pi*a/2)); g=np.linspace(-4,4,801)
for K in (3,4,16): a=draw(N,K,r); h=np.searchsorted(np.sort(a),g)/N; print("area drawn with %2d coefficients + remainder: variance %.4f, kurtosis %.3f (exact 5), largest gap in the distribution %.4f (noise %.4f)"%(K,a.var(),(a**4).mean()/a.var()**2,np.abs(h-cdf(g)).max(),.5/np.sqrt(N)))

# ---- cell 4 of 7 ----
# Whole-step times: SSFM's step, our step with the cheap area draw, and ordinary solvers; plus the vehicle scored on position only, as before
import re
fix=lambda s: s.replace("for(int i=0;i<d;i++)e+=","for(int i=0;i<(S==2?2:d);i++)e+=")
s=fix(open("viability/path_solver.c").read()); open("viability/path_solver.c","w").write(s); print("lines patched:",s.count("(S==2?2:d)"))
print(subprocess.run("gcc -O3 -march=native -fopenmp -shared -fPIC viability/path_solver.c -o viability/path_solver2.so -lm",shell=True,capture_output=True,text=True).stderr[:500])
LL=ctypes.CDLL(os.path.abspath("viability/path_solver2.so")); p=np.array([.5,np.pi/3,0,0,0,0,0,0]); n=8000; x0=np.zeros((n,3)); K1=np.array([1,2,4,8,16,32,64,128],dtype=np.int32)
E=np.zeros((n,len(K1),4)); V=np.zeros(n); LL.compare(2,P(p),3,2,P(x0),n,4096,D(1.),len(K1),P(K1),U(11),P(E),P(V)); sp=np.sqrt(V.mean()); e1=100*np.sqrt(E.mean(0))/sp
E=np.zeros((n,len(K3),len(Ss),2)); LL.path_ode(2,P(p),3,2,P(x0),n,4096,D(1.),len(K3),P(K3),len(Ss),P(Ss),U(11),P(E)); e2=100*np.sqrt(E.mean(0))/sp
print("vehicle, position only: spread %.4f (saved %.4f)"%(sp,saved["vehicle 50% / 60 deg"]["spread"])); print("  1 evaluation per step, area, steps %s: %s"%(K1.tolist()," ".join("%.2f"%v for v in e1[:,0])))
for g,l in ((0,"with area"),(1,"without")): print("  smooth path, 8 evaluations per step, %s, steps %s: %s"%(l,K3.tolist()," ".join("%.2f"%v for v in e2[:,1,g])))
def match(ks,er,t):
    for i in range(len(ks)-1):
        if er[i]>=t>er[i+1]: return ks[i]*(ks[i+1]/ks[i])**(np.log(er[i]/t)/np.log(er[i]/er[i+1]))
    return np.nan
po=json.load(open("viability/path_solver.json")); sv=json.load(open("viability/solver_vs_map.json")); M4={}
for nm,key in (("one magnet, 1 kT","magnet, barrier 1 kT"),("one magnet, 5 kT","magnet, barrier 5 kT"),("vehicle","vehicle 50% / 60 deg")):
    b=[100*saved[key][k]["area"] for k in "248"]; a1=np.array(sv[nm]["err"])[:,0] if nm!="vehicle" else e1[:,0]; k1=sv[nm]["steps"] if nm!="vehicle" else K1; a2=np.array(po[nm])[:,1,0] if nm!="vehicle" else e2[:,1,0]
    M4[nm]=dict(best=b,simple=[float(match(k1,a1,t)) for t in b],smooth_evals=[float(8*match(K3,a2,t)) for t in b]); print("%-17s to match the best possible map at 2/4/8 steps (%s%%): simple solver %s evaluations; smooth-path solver %s evaluations"%(nm," / ".join("%.2f"%v for v in b)," / ".join("%.0f"%v for v in M4[nm]["simple"])," / ".join("%.0f"%v for v in M4[nm]["smooth_evals"])))
# timing
B=4096; sq=np.sqrt; cn=[0]+[1/sq(4*k*k-1) for k in range(1,17)]
def areas(z,i,j,N): return sum(cn[k]*(z[...,k-1,i]*z[...,k,j]-z[...,k,i]*z[...,k-1,j]) for k in range(1,N))
I3,J3=jnp.array([1,2,0]),jnp.array([2,0,1])
def T(f,x,impl,steps=10,rep=15):
    k0=jax.random.key(0,impl=impl); g=jax.jit(lambda k,x: jax.lax.scan(lambda x,k:(f(k,x),None),x,jax.random.split(k,steps))[0]); g(k0,x).block_until_ready(); t=[]
    for r in range(rep): s=time.perf_counter(); g(jax.random.fold_in(k0,r),x).block_until_ready(); t.append(time.perf_counter()-s)
    return float(np.median(t))/steps/B*1e6
def build(blocks,width,h=.5):
    m=blocks*3; H=lambda x: x*jnp.array([0,0,1.])+(.5*(jnp.roll(x,1,-2)+jnp.roll(x,-1,-2)) if blocks>1 else 0.)
    kk=jax.random.PRNGKey(3); s0,s1=[m+2+3*m,width,width,width],[m+2+4*m,width,width,width]; N0=[mlp_init(jax.random.fold_in(kk,a),s0+[o]) for a,o in ((0,m),(1,3*m))]; N1=[mlp_init(jax.random.fold_in(kk,a),s1+[o]) for a,o in ((2,m),(3,3*m))]
    nrm=lambda x: x/jnp.linalg.norm(x,axis=-1,keepdims=True)
    def net(N,x,z): i=jnp.concatenate([x.reshape(B,-1),jnp.ones((B,2)),z.reshape(B,-1)],1); return mlp(N[0],i).reshape(x.shape)+jnp.einsum("bnij,bnj->bni",mlp(N[1],i).reshape(B,blocks,3,3),z.reshape(B,blocks,-1,3)[:,:,0])
    drift=lambda x: H(x)+.1*jnp.cross(x,H(x))
    def ssfm(k,x): z=jax.random.normal(k,(B,blocks,3,3)); y=rotm(h*drift(x)+.316*sq(h)*z[:,:,0],x); return nrm(y+h**1.5*net(N0,x,z))
    def ours(k,x):
        k1,k2=jax.random.split(k); z=jax.random.normal(k1,(B,blocks,4,3)); al=areas(z,I3,J3,4)+jax.random.normal(k2,(B,blocks,3))/sq(7); y=rotm(h*drift(x)+.316*sq(h)*z[:,:,0]-.1*h/2*al,x); return nrm(y+h**1.5*net(N1,x,jnp.concatenate([z[:,:,:3],al[:,:,None]],2)))
    def simple(k,x): z=jax.random.normal(k,(B,blocks,3,3)); al=areas(z,I3,J3,2)+z[:,:,2]/sq(3); return rotm(h*drift(x)+.316*sq(h)*z[:,:,0]-.1*h/2*al,x)
    def smooth(k,x):
        k1,k2=jax.random.split(k); z=jax.random.normal(k1,(B,blocks,4,3)); miss=(cn[3]*(z[:,:,2][...,I3]*z[:,:,3][...,J3]-z[:,:,3][...,I3]*z[:,:,2][...,J3])+jax.random.normal(k2,(B,blocks,3))/sq(7))*h/2
        w=lambda t: sq(h)*(z[:,:,0]+sq(3)*(2*t-1)*z[:,:,1]+sq(5)*(1.5*(2*t-1)**2-.5)*z[:,:,2]); F=lambda x,t: jnp.cross(h*drift(x)+.316*w(t)-.1*miss,x)
        for s in (0.,.5): a=F(x,s); b=F(x+.25*a,s+.25); c=F(x+.25*b,s+.25); d=F(x+.5*c,s+.5); x=x+(a+2*b+2*c+d)/12
        return nrm(x)
    onlynet=lambda k,x: nrm(x+1e-3*net(N1,x,jnp.ones((B,blocks,4,3)))); W=nw(s1+[m])+nw(s1+[3*m]); return dict(ssfm=ssfm,ours=ours,simple=simple,smooth=smooth,net=onlynet),W
cost={}
for nm,blocks,width in (("one magnet",1,64),("64 magnets",64,512)):
    fs,W=build(blocks,width); x=jnp.tile(jnp.array([0.,.6,.8]),(B,blocks,1)); cost[nm]=dict(weights=W)
    for impl in ("threefry2x32","unsafe_rbg"):
        t={k:T(f,x,impl,steps=10 if blocks==1 else 2,rep=15 if blocks==1 else 7) for k,f in fs.items()}; cost[nm][impl]=t
        print("%s, network %s weights, %s generator, microseconds per path and step: network alone %.2f | SSFM step %.2f | our step %.2f (+%.0f%%) | simple solver step %.2f | smooth-path solver step (8 evaluations) %.2f"%(nm,format(W,","),impl,t["net"],t["ssfm"],t["ours"],100*(t["ours"]/t["ssfm"]-1),t["simple"],t["smooth"]),flush=True)
sec={}
for f in glob.glob("/home/claude/results/ssfm_area_test/main/*.json"):
    j=json.load(open(f)); j=j if isinstance(j,list) else [j]
    for r in j:
        if isinstance(r,dict) and "seconds" in r: sec.setdefault(os.path.basename(f).split("_")[0],[]).append(r["seconds"])
print("training seconds in test 1 by arm:",{k:(round(float(np.mean(v)),1),round(float(np.std(v,ddof=1)),1),len(v)) for k,v in sorted(sec.items())})
json.dump(dict(match=M4,cost=cost,training_seconds=sec,vehicle=dict(simple=e1.tolist(),smooth=e2.tolist(),spread=float(sp))),open("viability/summary.json","w"),indent=1)

# ---- cell 5 of 7 ----
# Cleaner timing, nothing else running: the area of a 3-channel block is a cross product, so write it that way; time each part on its own as well
def crs(a,b): return jnp.stack([a[...,1]*b[...,2]-a[...,2]*b[...,1],a[...,2]*b[...,0]-a[...,0]*b[...,2],a[...,0]*b[...,1]-a[...,1]*b[...,0]],-1)
def rot2(O,v): t2=(O**2).sum(-1,keepdims=True)+1e-20; t=jnp.sqrt(t2); s=jnp.sin(t)/t; c=(1-jnp.cos(t))/t2; q=crs(O,v); return v+s*q+c*crs(O,q)
def build2(blocks,width,h=.5):
    m=blocks*3; ez=jnp.array([0,0,1.]); H=lambda x: x*ez+(.5*(jnp.roll(x,1,-2)+jnp.roll(x,-1,-2)) if blocks>1 else 0.); kk=jax.random.PRNGKey(3)
    s0,s1=[m+2+3*m,width,width,width],[m+2+4*m,width,width,width]; N0=[mlp_init(jax.random.fold_in(kk,a),s0+[o]) for a,o in ((0,m),(1,3*m))]; N1=[mlp_init(jax.random.fold_in(kk,a),s1+[o]) for a,o in ((2,m),(3,3*m))]; one=jnp.ones((B,2)); nrm=lambda x: x*jax.lax.rsqrt((x*x).sum(-1,keepdims=True))
    def net(N,x,z,z0): i=jnp.concatenate([x.reshape(B,-1),one,z.reshape(B,-1)],1); g=mlp(N[1],i).reshape(B,blocks,3,3); return mlp(N[0],i).reshape(x.shape)+(g*z0[:,:,None]).sum(-1)
    drift=lambda x: H(x)+.1*crs(x,H(x))
    def ssfm(k,x): z=jax.random.normal(k,(B,3,blocks,3)); y=rot2(h*drift(x)+.316*sq(h)*z[:,0],x); return nrm(y+h**1.5*net(N0,x,z,z[:,0]))
    def noise(k): z=jax.random.normal(k,(B,5,blocks,3)); return z,cn[1]*crs(z[:,0],z[:,1])+cn[2]*crs(z[:,1],z[:,2])+cn[3]*crs(z[:,2],z[:,3])+z[:,4]/sq(7)
    def ours(k,x): z,al=noise(k); y=rot2(h*drift(x)+.316*sq(h)*z[:,0]-.05*h*al,x); return nrm(y+h**1.5*net(N1,x,jnp.concatenate([z[:,:3],al[:,None]],1),z[:,0]))
    def smooth(k,x):
        z=jax.random.normal(k,(B,5,blocks,3)); miss=(cn[3]*crs(z[:,2],z[:,3])+z[:,4]/sq(7))*h/2; w=lambda t: .316*sq(h)*(z[:,0]+sq(3)*(2*t-1)*z[:,1]+sq(5)*(1.5*(2*t-1)**2-.5)*z[:,2])-.1*miss; F=lambda x,wt: crs(h*drift(x)+wt,x)
        for s in (0.,.5): w0,w1,w2=w(s),w(s+.25),w(s+.5); a=F(x,w0); b=F(x+.25*a,w1); c=F(x+.25*b,w1); d=F(x+.5*c,w2); x=x+(a+2*b+2*c+d)/12
        return nrm(x)
    z1=jnp.ones((B,4,blocks,3)); return dict(net=lambda k,x: nrm(x+1e-3*net(N1,x,z1*x[:,:1],x)),draw3=lambda k,x: x+1e-9*jax.random.normal(k,(B,3,blocks,3)).sum(1),draw_area=lambda k,x: x+1e-9*(noise(k)[0].sum(1)+noise(k)[1]),ssfm=ssfm,ours=ours,smooth=smooth),nw(s1+[m])+nw(s1+[3*m])
cost2={}
for nm,blocks,width in (("one magnet",1,64),("64 magnets",64,512)):
    fs,W=build2(blocks,width); x=jnp.tile(jnp.array([0.,.6,.8]),(B,blocks,1)); cost2[nm]=dict(weights=W)
    for impl in ("threefry2x32","unsafe_rbg"):
        r=[{k:T(f,x,impl,steps=10 if blocks==1 else 2,rep=9 if blocks==1 else 5) for k,f in fs.items()} for _ in range(3 if blocks==1 else 2)]; t={k:float(np.median([q[k] for q in r])) for k in fs}; cost2[nm][impl]=dict(median=t,runs=r)
        print("%s (%s weights), %s: network %.2f | draw 3 coefficients %.2f | draw 3 + area %.2f | SSFM step %.2f | our step %.2f, so +%.0f%% (runs %s) | smooth-path solver step %.2f us"%(nm,format(W,","),impl,t["net"],t["draw3"],t["draw_area"],t["ssfm"],t["ours"],100*(t["ours"]/t["ssfm"]-1)," ".join("%+.0f%%"%(100*(q["ours"]/q["ssfm"]-1)) for q in r),t["smooth"]),flush=True)
json.dump(cost2,open("viability/cost_clean.json","w"),indent=1)

# ---- cell 6 of 7 ----
# Same timing with the shape slip fixed
def build2(blocks,width,h=.5):
    m=blocks*3; ez=jnp.array([0,0,1.]); H=lambda x: x*ez+(.5*(jnp.roll(x,1,-2)+jnp.roll(x,-1,-2)) if blocks>1 else 0.); kk=jax.random.PRNGKey(3)
    s0,s1=[m+2+3*m,width,width,width],[m+2+4*m,width,width,width]; N0=[mlp_init(jax.random.fold_in(kk,a),s0+[o]) for a,o in ((0,m),(1,3*m))]; N1=[mlp_init(jax.random.fold_in(kk,a),s1+[o]) for a,o in ((2,m),(3,3*m))]; one=jnp.ones((B,2)); nrm=lambda x: x*jax.lax.rsqrt((x*x).sum(-1,keepdims=True))
    def net(N,x,z,z0): i=jnp.concatenate([x.reshape(B,-1),one,z.reshape(B,-1)],1); g=mlp(N[1],i).reshape(B,blocks,3,3); return mlp(N[0],i).reshape(x.shape)+(g*z0[:,:,None]).sum(-1)
    drift=lambda x: H(x)+.1*crs(x,H(x))
    def ssfm(k,x): z=jax.random.normal(k,(B,3,blocks,3)); y=rot2(h*drift(x)+.316*sq(h)*z[:,0],x); return nrm(y+h**1.5*net(N0,x,z,z[:,0]))
    def noise(k): z=jax.random.normal(k,(B,5,blocks,3)); return z,cn[1]*crs(z[:,0],z[:,1])+cn[2]*crs(z[:,1],z[:,2])+cn[3]*crs(z[:,2],z[:,3])+z[:,4]/sq(7)
    def ours(k,x): z,al=noise(k); y=rot2(h*drift(x)+.316*sq(h)*z[:,0]-.05*h*al,x); return nrm(y+h**1.5*net(N1,x,jnp.concatenate([z[:,:3],al[:,None]],1),z[:,0]))
    def smooth(k,x):
        z=jax.random.normal(k,(B,5,blocks,3)); miss=(cn[3]*crs(z[:,2],z[:,3])+z[:,4]/sq(7))*h/2; w=lambda t: .316*sq(h)*(z[:,0]+sq(3)*(2*t-1)*z[:,1]+sq(5)*(1.5*(2*t-1)**2-.5)*z[:,2])-.1*miss; F=lambda x,wt: crs(h*drift(x)+wt,x)
        for s in (0.,.5): w0,w1,w2=w(s),w(s+.25),w(s+.5); a=F(x,w0); b=F(x+.25*a,w1); c=F(x+.25*b,w1); d=F(x+.5*c,w2); x=x+(a+2*b+2*c+d)/12
        return nrm(x)
    z1=jnp.ones((B,4,blocks,3)); return dict(net=lambda k,x: nrm(x+1e-3*net(N1,x,z1*x[:,None],x)),draw3=lambda k,x: x+1e-9*jax.random.normal(k,(B,3,blocks,3)).sum(1),draw_area=lambda k,x: x+1e-9*(noise(k)[0].sum(1)+noise(k)[1]),ssfm=ssfm,ours=ours,smooth=smooth),nw(s1+[m])+nw(s1+[3*m])
# the block formula and the pairwise one must give the same area
zz=jax.random.normal(jax.random.PRNGKey(1),(7,4,1,3)); print("area formulas agree to %.1e"%float(jnp.abs(sum(cn[k]*crs(zz[:,k-1],zz[:,k]) for k in (1,2,3))-areas(jnp.swapaxes(zz,1,2),I3,J3,4)).max()))
cost2={}
for nm,blocks,width in (("one magnet",1,64),("64 magnets",64,512)):
    fs,W=build2(blocks,width); x=jnp.tile(jnp.array([0.,.6,.8]),(B,blocks,1)); cost2[nm]=dict(weights=W)
    for impl in ("threefry2x32","unsafe_rbg"):
        r=[{k:T(f,x,impl,steps=10 if blocks==1 else 2,rep=9 if blocks==1 else 5) for k,f in fs.items()} for _ in range(3 if blocks==1 else 2)]; t={k:float(np.median([q[k] for q in r])) for k in fs}; cost2[nm][impl]=dict(median=t,runs=r)
        print("%s (%s weights), %s: network %.2f | draw 3 coefficients %.2f | draw 3 + area %.2f | SSFM step %.2f | our step %.2f, so +%.0f%% (runs %s) | smooth-path solver step %.2f us"%(nm,format(W,","),impl,t["net"],t["draw3"],t["draw_area"],t["ssfm"],t["ours"],100*(t["ours"]/t["ssfm"]-1)," ".join("%+.0f%%"%(100*(q["ours"]/q["ssfm"]-1)) for q in r),t["smooth"]),flush=True)
json.dump(cost2,open("viability/cost_clean.json","w"),indent=1)

# ---- cell 7 of 7 ----
# One random number per area: Gaussian remainder with the right spread given the third coefficient. Law check, then whole-step time. Also: how finely must a recorded noise signal be sampled?
def tail3(z2,xi):  # 3 channels: covariance |z2|^2/35 (I - uu') + I/7
    n2=(z2**2).sum(-1,keepdims=True); u=z2*jax.lax.rsqrt(n2+1e-20); pr=(u*xi).sum(-1,keepdims=True)*u; return pr/sq(7)+jnp.sqrt(1/7+n2/35)*(xi-pr)
r=np.random.default_rng(4); N=400000; z=r.standard_normal((5,N,3)); c_=lambda a,b: np.cross(a,b)
one=cn[1]*c_(z[0],z[1])+cn[2]*c_(z[1],z[2])+np.asarray(tail3(jnp.asarray(z[2]),jnp.asarray(z[3])))
ref=np.zeros((N,3)); prev=z[2]; ref+=cn[1]*c_(z[0],z[1])+cn[2]*c_(z[1],z[2])
for k in range(3,300): nxt=r.standard_normal((N,3)); ref+=c_(prev,nxt)/sq(4*k*k-1); prev=nxt
st=lambda a: (a.var(),(a**4).mean()/a.var()**2,(a[:,0]**2*a[:,1]**2).mean(),(a[:,0]*a[:,1]*z[0,:,0]*z[0,:,1]).mean(),(a[:,0]**2*z[0,:,0]**2).mean(),(a[:,0]**2*z[2,:,1]**2).mean())
print("three channels, one random number per area vs 300-term series: variance, kurtosis, joint 4th moments with each other and with the coefficients"); print("   ours   "+" ".join("%.3f"%v for v in st(one))); print("   series "+" ".join("%.3f"%v for v in st(ref)))
# recorded signal: M samples per step, area from the running sum of increments
F=4096; w=r.standard_normal((4000,F,2))/sq(F); W=np.concatenate([np.zeros((4000,1,2)),np.cumsum(w,1)],1); full=.5*(W[:,:-1,0]*w[:,:,1]-W[:,:-1,1]*w[:,:,0]).sum(1)
for M in (5,10,20,50,100): 
    e=np.linspace(0,F,M+1).round().astype(int); V=W[:,e]; d=np.diff(V,axis=1); a=.5*(V[:,:-1,0]*d[:,:,1]-V[:,:-1,1]*d[:,:,0]).sum(1); print("   %3d samples per step: %.1f%% of the area's variance is missed (rule 1/M: %.1f%%); SSFM's three coefficients miss 20%%"%(M,100*((full-a)**2).mean()*4,100/M))
def build3(blocks,width,h=.5):
    fs,W=build2(blocks,width,h); m=blocks*3; ez=jnp.array([0,0,1.]); H=lambda x: x*ez+(.5*(jnp.roll(x,1,-2)+jnp.roll(x,-1,-2)) if blocks>1 else 0.); kk=jax.random.PRNGKey(3); s1=[m+2+4*m,width,width,width]; N1=[mlp_init(jax.random.fold_in(kk,a),s1+[o]) for a,o in ((2,m),(3,3*m))]; one=jnp.ones((B,2)); nrm=lambda x: x*jax.lax.rsqrt((x*x).sum(-1,keepdims=True)); drift=lambda x: H(x)+.1*crs(x,H(x))
    def net(N,x,z,z0): i=jnp.concatenate([x.reshape(B,-1),one,z.reshape(B,-1)],1); g=mlp(N[1],i).reshape(B,blocks,3,3); return mlp(N[0],i).reshape(x.shape)+(g*z0[:,:,None]).sum(-1)
    def ours1(k,x): z=jax.random.normal(k,(B,4,blocks,3)); al=cn[1]*crs(z[:,0],z[:,1])+cn[2]*crs(z[:,1],z[:,2])+tail3(z[:,2],z[:,3]); y=rot2(h*drift(x)+.316*sq(h)*z[:,0]-.05*h*al,x); return nrm(y+h**1.5*net(N1,x,jnp.concatenate([z[:,:3],al[:,None]],1),z[:,0]))
    return dict(ssfm=fs["ssfm"],ours=ours1,smooth=fs["smooth"],net=fs["net"]),W
cost3={}
for nm,blocks,width in (("one magnet",1,64),("64 magnets",64,512)):
    fs,W=build3(blocks,width); x=jnp.tile(jnp.array([0.,.6,.8]),(B,blocks,1)); R=[{k:T(f,x,"unsafe_rbg",steps=10 if blocks==1 else 2,rep=9 if blocks==1 else 5) for k,f in fs.items()} for _ in range(5 if blocks==1 else 3)]; t={k:float(np.median([q[k] for q in R])) for k in fs}; cost3[nm]=dict(weights=W,median=t,runs=R)
    print("%s (%s weights): network %.2f | SSFM step %.2f | our step %.2f, +%.0f%% (runs %s) | smooth-path solver step %.2f us"%(nm,format(W,","),t["net"],t["ssfm"],t["ours"],100*(t["ours"]/t["ssfm"]-1)," ".join("%+.0f%%"%(100*(q["ours"]/q["ssfm"]-1)) for q in R),t["smooth"]),flush=True)
json.dump(cost3,open("viability/cost_one_number.json","w"),indent=1)
