"""Floors of the brief: nested simulation in C, all arms and systems.

Frozen record of the original session. Paths are those of that session.
"""

# ---- cell 1 of 4 ----
# Smallest path error each planned set of noise inputs allows, on the benchmarks of the brief. Nested simulation, no network is trained.
import os, json, subprocess, ctypes, time, numpy as np, scipy.linalg as sl
from numpy.polynomial import legendre as Lg
os.makedirs("ssfm_brief",exist_ok=True)
C=r'''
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
/* 0 magnet p=(damping, noise); 2 vehicle p=(speed noise, turning noise, c); 5 pilot: state plus Feynman-Kac weight */
static inline void inc(int S,const double*p,const double*x,const double*w,double dt,double*o){
 if(S==0){double h[3]={0,0,x[2]},b[3],c[3],e[3],f[3];for(int i=0;i<3;i++)b[i]=h[i]*dt+p[1]*w[i];cr(x,b,c);cr(x,h,e);cr(x,e,f);for(int i=0;i<3;i++)o[i]=-c[i]-p[0]*dt*f[i];}
 else if(S==2){o[0]=cos(x[2])*dt+p[0]*cos(p[2]*x[2])*w[0];o[1]=sin(x[2])*dt+p[0]*sin(p[2]*x[2])*w[0];o[2]=-(x[2]+x[1])*dt+p[1]*w[1];}
 else{double t=tanh(x[0]),u=tanh(x[1]);o[0]=(x[0]-x[0]*x[0]*x[0])*dt+w[0];o[1]=(x[1]-x[1]*x[1]*x[1])*dt+w[1];o[2]=-u*w[0]+t*w[1]-.5*(t*t+u*u)*dt;}}
static inline void heun(int S,const double*p,double*x,const double*w,double dt){double a[3],b[3],y[3];inc(S,p,x,w,dt,a);for(int i=0;i<3;i++)y[i]=x[i]+a[i];inc(S,p,y,w,dt,b);for(int i=0;i<3;i++)x[i]+=.5*(a[i]+b[i]);if(S==0){double r=1/sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);x[0]*=r;x[1]*=r;x[2]*=r;}}
/* For each of n starts: fix the N linear inputs per channel of every one of k map steps, draw M noise paths that share them. X: end points. F (optional): signature to level 3 of (t/h, W/sqrt h) on every map step */
void nestg(int S,const double*p,int q,const double*x0,int n,int M,int k,int N,int m,double T,const double*P,const double*Pi,uint64_t seed,double*X,float*F){
 int D=q+1,nf=D+D*D+D*D*D;double dt=T/k/m,s0=sqrt(dt),rh=1/sqrt(T/k);
 #pragma omp parallel for schedule(dynamic,1)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*I0=calloc(k*(N+1)*q,8),*dW=malloc(8*m*q),I[64];
  for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I0[(j*N+i)*q+c]+=P[i*m+l]*dW[l*q+c];}
  for(int e=0;e<M;e++){double x[3];memcpy(x,x0+3*o,24);
   for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);
    if(N){memset(I,0,sizeof I);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I[i*q+c]+=P[i*m+l]*dW[l*q+c];
     for(int i=0;i<N*q;i++)I[i]=I0[j*N*q+i]-I[i];for(int l=0;l<m;l++)for(int i=0;i<N;i++){double z=Pi[l*N+i];if(z!=0)for(int c=0;c<q;c++)dW[l*q+c]+=z*I[i*q+c];}}
    double s1[4]={0},s2[16]={0},s3[64]={0};
    for(int l=0;l<m;l++){const double*w=dW+l*q;heun(S,p,x,w,dt);if(F){double d[4];d[0]=1.0/m;for(int c=0;c<q;c++)d[c+1]=w[c]*rh;
     for(int a=0;a<D;a++)for(int b=0;b<D;b++){double u=s2[a*D+b]+.5*s1[a]*d[b]+d[a]*d[b]/6;for(int c=0;c<D;c++)s3[(a*D+b)*D+c]+=u*d[c];}
     for(int a=0;a<D;a++)for(int b=0;b<D;b++)s2[a*D+b]+=(s1[a]+.5*d[a])*d[b];for(int a=0;a<D;a++)s1[a]+=d[a];}}
    if(F){float*f=F+(((size_t)o*M+e)*k+j)*nf;for(int a=0;a<D;a++)f[a]=s1[a];for(int a=0;a<D*D;a++)f[D+a]=s2[a];for(int a=0;a<D*D*D;a++)f[D+D*D+a]=s3[a];}}
   memcpy(X+((size_t)o*M+e)*3,x,24);}
  free(I0);free(dW);}}
'''
open("ssfm_brief/nestg.c","w").write(C); print(subprocess.run("gcc -O3 -march=native -fopenmp -shared -fPIC ssfm_brief/nestg.c -o ssfm_brief/nestg.so -lm",shell=True,capture_output=True,text=True).stderr[:800])
L=ctypes.CDLL(os.path.abspath("ssfm_brief/nestg.so")); Pt=lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p); D_=ctypes.c_double; U_=ctypes.c_uint64
def basis(kind,N,m):
    if N==0: return np.zeros((1,m)),np.zeros((m,1))
    P=np.stack([Lg.legval(2*(np.arange(m)+.5)/m-1,np.eye(N)[i]) for i in range(N)]) if kind=="leg" else np.repeat(np.eye(N),m//N,1)
    return np.ascontiguousarray(P),np.ascontiguousarray(P.T@np.linalg.inv(P@P.T))
def nest(S,p,q,x0,M,k,kind,N,m,T,seed,sig=False):
    n=len(x0); nf=q+1+(q+1)**2+(q+1)**3; P,Pi=basis(kind,N,m); X=np.empty((n,M,3)); F=np.empty((n,M,k,nf),np.float32) if sig else None
    L.nestg(S,Pt(np.array(p,float)),q,Pt(np.ascontiguousarray(x0,float)),n,M,k,N,m,D_(T),Pt(P),Pt(Pi),U_(seed),Pt(X),Pt(F)); return X,F
rng=np.random.default_rng(12)
def eq(n,delta): z=rng.uniform(-1,1,40*n); z=z[rng.random(len(z))<np.exp(delta*(z*z-1))][:n]; a=rng.uniform(0,2*np.pi,n); s=np.sqrt(1-z*z); return np.stack([s*np.cos(a),s*np.sin(a),z],1).copy()
zero=lambda n: np.zeros((n,3)); normal=lambda n: np.column_stack([rng.standard_normal((n,2)),np.zeros(n)])
SYS={"vehicle c=1":(2,[.5,np.pi/3,1.],2,1.,[0,1],zero),"vehicle c=0.5":(2,[.5,np.pi/3,.5],2,1.,[0,1],zero),"vehicle c=0":(2,[.5,np.pi/3,0.],2,1.,[0,1],zero),
     "vehicle c=1, weak noise":(2,[.1,.35,1.],2,1.,[0,1],zero),"magnet":(0,[.1,np.sqrt(.1)],3,4.,[0,1,2],lambda n: eq(n,1.)),"pilot":(5,[0.],2,1.,[2],normal)}
def spread(name,k,kind,N,n=400,M=500,m=128,seed=3):
    S,p,q,T,comp,st=SYS[name]; X,_=nest(S,p,q,st(n),M,k,kind,N,m,T,seed); v=X[:,:,comp].var(1,ddof=1).sum(1); return float(np.sqrt(v.mean())),float(.5*v.std()/np.sqrt(n)/np.sqrt(v.mean()))
t0=time.time(); res={}
for name in SYS:
    ks=(1,2,4,8) if name=="pilot" else (2,4,8); tot=spread(name,4,"leg",0,n=1500 if name in("magnet","pilot") else 400,M=300); u=1. if name=="pilot" else 100/tot[0]; res[name]={"spread":tot,"unit":"absolute" if u==1 else "% of spread"}
    print("%-26s spread %.4f (+-%.4f)"%(name,*tot))
    for k in ks:
        r={}
        for lab,kind,N in (("A0: 3 coefficients","leg",3),("A+: 4 coefficients","leg",4),("C: 16 coefficients","leg",16),("E: 16 increments","blk",16)):
            v,e=spread(name,k,kind,N,n=1500 if name in("magnet","pilot") else 500,M=300 if name in("magnet","pilot") else 600); r[lab]=(u*v,u*e)
        res[name][str(k)]=r; print("   %d steps | "%k+" | ".join("%s %.3g (+-%.1g)"%(a,*b) for a,b in r.items())+" | %.0f s"%(time.time()-t0),flush=True)
    json.dump(res,open("ssfm_brief/limits_linear.json","w"),indent=1)

# ---- cell 2 of 4 ----
# Floors of the two signature input sets (areas; areas + free level-3 words) on every benchmark of the brief, plus checks of the floor formula. Nested simulation, no network.
import os, json, ctypes, time, numpy as np, scipy.linalg as sl
from numpy.polynomial import legendre as Lg
L=ctypes.CDLL(os.path.abspath("ssfm_brief/nestg.so")); Pt=lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p); D_=ctypes.c_double; U_=ctypes.c_uint64
def basis(kind,N,m):
    if N==0: return np.zeros((1,m)),np.zeros((m,1))
    P=np.stack([Lg.legval(2*(np.arange(m)+.5)/m-1,np.eye(N)[i]) for i in range(N)]) if kind=="leg" else np.repeat(np.eye(N),m//N,1)
    return np.ascontiguousarray(P),np.ascontiguousarray(P.T@np.linalg.inv(P@P.T))
def nest(S,p,q,x0,M,k,kind,N,m,T,seed,sig=False):
    n=len(x0); nf=q+1+(q+1)**2+(q+1)**3; P,Pi=basis(kind,N,m); X=np.empty((n,M,3)); F=np.empty((n,M,k,nf),np.float32) if sig else None
    L.nestg(S,Pt(np.array(p,float)),q,Pt(np.ascontiguousarray(x0,float)),n,M,k,N,m,D_(T),Pt(P),Pt(Pi),U_(seed),Pt(X),Pt(F)); return X,F
rng=np.random.default_rng(21)
def eq(n,delta): z=rng.uniform(-1,1,40*n); z=z[rng.random(len(z))<np.exp(delta*(z*z-1))][:n]; a=rng.uniform(0,2*np.pi,n); s=np.sqrt(1-z*z); return np.stack([s*np.cos(a),s*np.sin(a),z],1).copy()
zero=lambda n: np.zeros((n,3)); normal=lambda n: np.column_stack([rng.standard_normal((n,2)),np.zeros(n)])
SYS={"vehicle c=1":(2,[.5,np.pi/3,1.],2,1.,[0,1],zero),"vehicle c=0.5":(2,[.5,np.pi/3,.5],2,1.,[0,1],zero),"vehicle c=0":(2,[.5,np.pi/3,0.],2,1.,[0,1],zero),
     "vehicle c=1, weak noise":(2,[.1,.35,1.],2,1.,[0,1],zero),"magnet":(0,[.1,np.sqrt(.1)],3,4.,[0,1,2],lambda n: eq(n,1.)),"pilot":(5,[0.],2,1.,[2],normal)}
def words(q):
    D=q+1; w3=lambda a,b,c: D+D*D+(a*D+b)*D+c; pr=[(i,j) for i in range(1,D) for j in range(i+1,D)]
    noise3=[w3(i,i,j) for i,j in pr]+[w3(i,j,j) for i,j in pr]+([w3(1,2,3),w3(2,1,3)] if q==3 else []); mixed=[w3(0,i,i) for i in range(1,D)]+[w3(0,i,j) for i,j in pr]+[w3(i,0,j) for i,j in pr]
    return [(D+i*D+j,D+j*D+i) for i,j in pr],noise3,mixed
def left(B,Y):
    B=B-B.mean(0); s=B.std(0); B=B[:,s>1e-9*(1+np.abs(s).max())]; B=B/B.std(0); Y=Y-Y.mean(0); G=B.T@B; G[np.diag_indices_from(G)]+=1e-9*len(B); c=sl.cho_solve(sl.cho_factor(G,check_finite=False),B.T@Y,check_finite=False); return ((Y-B@c)**2).sum()/(len(B)-1-B.shape[1])
def allq(X): i,j=np.triu_indices(X.shape[1]); return np.column_stack([X,X[:,i]*X[:,j]])
def inq(U,V=None):
    M,k=U.shape[:2]
    if V is None: i,j=np.triu_indices(U.shape[2]); return (U[:,:,i]*U[:,:,j]).reshape(M,-1)
    return (U[:,:,:,None]*V[:,:,None,:]).reshape(M,-1)
# 1. the floor formula, one short step: measured spread left over / formula h*sqrt(sum |bracket|^2/(4(2N-1)))
br={"vehicle c=1":.5*np.pi/3,"magnet":np.sqrt(2)*.1}
for nm in br:
    S,p,q,T,comp,st=SYS[nm]
    for N in (3,4,16):
        out=[]
        for h in (.5,.25,.125,.0625,.03125,.015625):
            X,_=nest(S,p,q,st(600),400,1,"leg",N,128,h*(1 if S==2 else 2),7); v=X[:,:,comp].var(1,ddof=1).sum(1); H=h*(1 if S==2 else 2); out.append(np.sqrt(v.mean())/(H*br[nm]/np.sqrt(4*(2*N-1))))
        print("%-12s N=%2d measured/formula at step length %s: %s"%(nm,N,"1/2 ... 1/64" if S==2 else "1 ... 1/32"," ".join("%.3f"%o for o in out)))
# 2. the smooth path through N Legendre coefficients has exactly the estimated area
r=np.random.default_rng(0); x,w=np.polynomial.legendre.leggauss(40); u=(x+1)/2; w=w/2
for N in (2,3,4,8):
    z=r.standard_normal((2,N)); sq=np.sqrt(2*np.arange(N)+1); d=np.array([Lg.legval(x,z[c]*sq) for c in range(2)]); W=np.array([Lg.legval(x,Lg.legint(z[c]*sq,lbnd=-1))/2 for c in range(2)])
    print("N=%d: area of the smooth path %.12f, formula %.12f"%(N,.5*(w*(W[0]*d[1]-W[1]*d[0])).sum(),.5*sum((z[0,n-1]*z[1,n]-z[0,n]*z[1,n-1])/np.sqrt(4*n*n-1) for n in range(1,N))))
# 3. floors with the areas and with depth 3
lin=json.load(open("ssfm_brief/limits_linear.json")); res={}; t0=time.time()
for nm in SYS:
    S,p,q,T,comp,st=SYS[nm]; ar,n3,mx=words(q); D=q+1; ks=(1,2,4,8) if nm=="pilot" else (2,4,8); n=160 if nm in("magnet","pilot") else 96; M=4000 if q==3 else 3000; res[nm]={}
    for k in ks:
        tot={}
        for c in range(0,n,8):
            X,F=nest(S,p,q,st(8),M,k,"leg",3,128,T,5000+c,True)
            for o in range(8):
                Y=X[o][:,comp]; f=F[o].astype(float); z=lambda U: (U-U.mean(0))/(U.std(0)+1e-12); A=z(np.stack([.5*(f[:,:,a]-f[:,:,b]) for a,b in ar],2)); t3=z(f[:,:,n3]); tm=z(f[:,:,mx]); fl=lambda U: U.reshape(len(U),-1); qa=allq(fl(A)); lean=np.column_stack([qa,fl(t3),fl(tm)]); mid=np.column_stack([lean,inq(A,t3),inq(A,tm)])
                R={"none":((Y-Y.mean(0))**2).sum()/(M-1),"area":left(qa,Y),"depth 3 lean":left(lean,Y),"depth 3 mid":left(mid,Y)}
                if q==2 or k<=2: R["depth 3 rich"]=left(np.column_stack([mid,inq(np.concatenate([t3,tm],2))]),Y)
                for a,b in R.items(): tot.setdefault(a,[]).append(b)
        g={a:(float(np.sqrt(np.mean(b))),float(.5*np.std(b)/np.sqrt(len(b))/np.sqrt(np.mean(b)))) for a,b in tot.items()}; res[nm][str(k)]=g
        sp=lin[nm]["spread"][0] if nm in lin else 1.; v=100/sp if nm!="pilot" else 1.; d3=min((g[a] for a in g if a.startswith("depth")),key=lambda y:y[0])
        print("%-24s %d steps | 3 coefficients %.4g (+-%.2g) | + areas %.4g (+-%.2g) | + level 3 %.4g (+-%.2g) | %.0f s"%(nm,k,v*g["none"][0],v*g["none"][1],v*g["area"][0],v*g["area"][1],v*d3[0],v*d3[1],time.time()-t0),flush=True)
    json.dump(res,open("ssfm_brief/limits_signature.json","w"),indent=1)

# ---- cell 3 of 4 ----
# Final floors: finer small steps, more fixed inputs. (1) formula check, (2) resolution correction for the linear input sets, (3) pilot floors at the resolution of the pilot's test set, (4) floors with areas and with depth 3
assert 'nest' in globals() and 'left' in globals()
def sd_left(name,k,kind,N,n,M,m,seed,T=None):
    S,p,q,T0,comp,st=SYS[name]; X,_=nest(S,p,q,st(n),M,k,kind,N,m,T or T0,seed); v=X[:,:,comp].var(1,ddof=1).sum(1); return float(np.sqrt(v.mean())),float(.5*v.std()/np.sqrt(n)/np.sqrt(v.mean()))
t0=time.time(); chk={}
for nm,h in (("vehicle c=1",1/64),("magnet",1/32)):
    out=[]
    for N in (3,4,16): v,e=sd_left(nm,1,"leg",N,1500,100,1024,7,h); f=h*br[nm]/np.sqrt(4*(2*N-1)); out.append((v/f,e/f,np.sqrt(1-(2*N-1)/1024)))
    chk["formula "+nm]=out; print("%-12s one short step, measured / formula for N = 3, 4, 16: %s | expected from 1,024 small steps: %s | %.0f s"%(nm," ".join("%.4f (+-%.4f)"%o[:2] for o in out)," ".join("%.4f"%o[2] for o in out),time.time()-t0),flush=True)
fac={"A0: 3 coefficients":5,"A+: 4 coefficients":7,"C: 16 coefficients":31,"E: 16 increments":16}; cor=lambda lab,m: 1/np.sqrt(1-fac[lab]/m)
for nm in ("vehicle c=1","magnet"):
    for k in (2,4):
        for lab,kind,N in (("A0: 3 coefficients","leg",3),("C: 16 coefficients","leg",16),("E: 16 increments","blk",16)):
            v,e=sd_left(nm,k,kind,N,500,150,512,11); u=100/lin[nm]["spread"][0]; a=lin[nm][str(k)][lab][0]*cor(lab,128); b=u*v*cor(lab,512); chk["%s %d %s"%(nm,k,lab)]=(a,b,u*e); print("%-12s %d steps %-20s corrected from 128 small steps %.3f, from 512 %.3f (+-%.3f)"%(nm,k,lab,a,b,u*e),flush=True)
pf={}
for k,m in ((1,1024),(2,512),(4,256)):
    for lab,N in (("A0",3),("A+",4)): pf["%s %d"%(lab,k)]=sd_left("pilot",k,"leg",N,1500,150,m,13)
for lab,l2 in (("A0","A0: 3 coefficients"),("A+","A+: 4 coefficients")): pf[lab+" 8"]=tuple(lin["pilot"]["8"][l2])
print("pilot floors at 1,024 small steps in all, 1/2/4/8 map steps: A0 "+" ".join("%.4f (+-%.4f)"%pf["A0 %d"%k] for k in (1,2,4,8))+" | A+ "+" ".join("%.4f"%pf["A+ %d"%k][0] for k in (1,2,4,8))+" | %.0f s"%(time.time()-t0),flush=True)
json.dump(dict(check={a:[list(map(float,x)) if isinstance(x,tuple) else float(x) for x in b] for a,b in chk.items()},pilot=pf),open("ssfm_brief/floor_checks.json","w"),indent=1)
sig={}
for nm in ("vehicle c=1","vehicle c=0.5","vehicle c=0","vehicle c=1, weak noise","magnet"):
    S,p,q,T,comp,st=SYS[nm]; ar,n3,mx=words(q); D=q+1; n,M=(128,2500) if q==3 else (320,900); sig[nm]={}
    for k in (2,4,8):
        tot={}
        for c in range(0,n,8):
            X,F=nest(S,p,q,st(8),M,k,"leg",3,256,T,9000+c,True)
            for o in range(8):
                Y=X[o][:,comp]; f=F[o].astype(float); z=lambda U: (U-U.mean(0))/(U.std(0)+1e-12); A=z(np.stack([.5*(f[:,:,a]-f[:,:,b]) for a,b in ar],2)); t3=z(f[:,:,n3]); tm=z(f[:,:,mx]); fl=lambda U: U.reshape(len(U),-1); qa=allq(fl(A)); lean=np.column_stack([qa,fl(t3),fl(tm)]); mid=np.column_stack([lean,inq(A,t3),inq(A,tm)])
                R={"none":((Y-Y.mean(0))**2).sum()/(M-1),"area":left(qa,Y),"depth 3 lean":left(lean,Y),"depth 3 mid":left(mid,Y)}
                if q==2 or k<=2: R["depth 3 rich"]=left(np.column_stack([mid,inq(np.concatenate([t3,tm],2))]),Y)
                for a,b in R.items(): tot.setdefault(a,[]).append(b)
        g={a:(float(np.sqrt(np.mean(b))),float(.5*np.std(b)/np.sqrt(len(b))/np.sqrt(np.mean(b)))) for a,b in tot.items()}; sig[nm][str(k)]=g; v=100/lin[nm]["spread"][0]; d3=min((g[a] for a in g if a.startswith("depth")),key=lambda y:y[0])
        print("%-24s %d steps | 3 coefficients %.4g (+-%.2g), from the linear run %.4g | + areas %.4g (+-%.2g) | + level 3 %.4g (+-%.2g) | %.0f s"%(nm,k,v*g["none"][0],v*g["none"][1],lin[nm][str(k)]["A0: 3 coefficients"][0]*np.sqrt((1/5-1/256)/(1/5-1/128)) if "c=0" !=nm[-3:] else lin[nm][str(k)]["A0: 3 coefficients"][0],v*g["area"][0],v*g["area"][1],v*d3[0],v*d3[1],time.time()-t0),flush=True)
        json.dump(sig,open("ssfm_brief/limits_signature.json","w"),indent=1)

# ---- cell 4 of 4 ----
# Floors of the signature to level 2 used alone (information: zeta_0, zeta_1 and the areas), by the same nested simulation as the brief's other floors. No network.
import os, json, ctypes, time, numpy as np, scipy.linalg as sl
from numpy.polynomial import legendre as Lg
print("start folder:", os.getcwd())
L=ctypes.CDLL(os.path.abspath("ssfm_brief/nestg.so")); Pt=lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p); D_=ctypes.c_double; U_=ctypes.c_uint64
def basis(N,m):
    P=np.stack([Lg.legval(2*(np.arange(m)+.5)/m-1,np.eye(N)[i]) for i in range(N)]); return np.ascontiguousarray(P),np.ascontiguousarray(P.T@np.linalg.inv(P@P.T))
def nest(S,p,q,x0,M,k,N,m,T,seed):
    n=len(x0); nf=q+1+(q+1)**2+(q+1)**3; P,Pi=basis(N,m); X=np.empty((n,M,3)); F=np.empty((n,M,k,nf),np.float32)
    L.nestg(S,Pt(np.array(p,float)),q,Pt(np.ascontiguousarray(x0,float)),n,M,k,N,m,D_(T),Pt(P),Pt(Pi),U_(seed),Pt(X),Pt(F)); return X,F
rng=np.random.default_rng(21)
def eq(n,delta): z=rng.uniform(-1,1,40*n); z=z[rng.random(len(z))<np.exp(delta*(z*z-1))][:n]; a=rng.uniform(0,2*np.pi,n); s=np.sqrt(1-z*z); return np.stack([s*np.cos(a),s*np.sin(a),z],1).copy()
zero=lambda n: np.zeros((n,3)); normal=lambda n: np.column_stack([rng.standard_normal((n,2)),np.zeros(n)])
SYS={"vehicle c=1":(2,[.5,np.pi/3,1.],2,1.,[0,1],zero),"vehicle c=0.5":(2,[.5,np.pi/3,.5],2,1.,[0,1],zero),"vehicle c=0":(2,[.5,np.pi/3,0.],2,1.,[0,1],zero),
     "vehicle c=1, weak noise":(2,[.1,.35,1.],2,1.,[0,1],zero),"magnet":(0,[.1,np.sqrt(.1)],3,4.,[0,1,2],lambda n: eq(n,1.)),"pilot":(5,[0.],2,1.,[2],normal)}
def left(B,Y):
    B=B-B.mean(0); s=B.std(0); B=B[:,s>1e-9*(1+np.abs(s).max())]; B=B/B.std(0); Y=Y-Y.mean(0); G=B.T@B; G[np.diag_indices_from(G)]+=1e-9*len(B); c=sl.cho_solve(sl.cho_factor(G,check_finite=False),B.T@Y,check_finite=False); return ((Y-B@c)**2).sum()/(len(B)-1-B.shape[1])
def allq(X): i,j=np.triu_indices(X.shape[1]); return np.column_stack([X,X[:,i]*X[:,j]])
lin=json.load(open("ssfm_brief/limits_linear.json")); tab=json.load(open("ssfm_brief/floor_table.json")); res={}; t0=time.time()
def floors(nm,k,N,n,M,m,seed):
    S,p,q,T,comp,st=SYS[nm]; D=q+1; ar=[(D+i*D+j,D+j*D+i) for i in range(1,D) for j in range(i+1,D)]; none=[]; area=[]; cub=[]
    for c in range(0,n,8):
        X,F=nest(S,p,q,st(8),M,k,N,m,T,seed+c)
        for o in range(8):
            Y=X[o][:,comp]; f=F[o].astype(float); A=np.stack([.5*(f[:,:,a]-f[:,:,b]) for a,b in ar],2); A=((A-A.mean(0))/A.std(0)).reshape(M,-1)
            none.append(((Y-Y.mean(0))**2).sum()/(M-1)); area.append(left(allq(A),Y)); cub.append(left(np.column_stack([allq(A),A**3]),Y))
    g=lambda b: (float(np.sqrt(np.mean(b))),float(.5*np.std(b)/np.sqrt(len(b))/np.sqrt(np.mean(b)))); return dict(none=g(none),area=g(area),cubic=g(cub))
for nm in ("vehicle c=1","vehicle c=0.5","vehicle c=0","vehicle c=1, weak noise","magnet"):
    n,M=(128,2500) if SYS[nm][2]==3 else (320,900); res[nm]={}; u=100/lin[nm]["spread"][0]
    for i,k in enumerate((2,4,8)):
        r=floors(nm,k,2,n,M,256,19000); res[nm][str(k)]=r; b=tab["B"][nm][i]; a0=tab["A0"][nm][i]
        print("%-24s %d steps | 2 coefficients only %.4g | signature to level 2: %.4g (+-%.2g), with cubic terms %.4g | A0 %.4g, B %.4g | ratio to B %.2f, to A0 %.2f | %.0f s"%(nm,k,u*r["none"][0],u*r["area"][0],u*r["area"][1],u*r["cubic"][0],a0,b,u*r["area"][0]/b,u*r["area"][0]/a0,time.time()-t0),flush=True)
    json.dump(res,open("ssfm_brief/limits_level2.json","w"),indent=1)
res["pilot"]={}
pil=json.load(open("ssfm_brief/pilot_floors.json"))
for k,m in ((1,1024),(2,512),(4,256),(8,128)):
    r=floors("pilot",k,2,320,900,m,23000); res["pilot"][str(k)]=r; print("pilot %d steps: signature to level 2 %.4f (+-%.4f) | with areas and 3 coefficients %.4f | A0 %.4f | %.0f s"%(k,r["area"][0],r["area"][1],pil["area"][str(k)][0],pil["A0"][str(k)][0],time.time()-t0),flush=True)
json.dump(res,open("ssfm_brief/limits_level2.json","w"),indent=1)
