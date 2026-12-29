"""Second screen: collisions, converter, qubit, quadrotor, aquifer, fibre, mixing, tank, room.

Frozen record of the original session. Paths are those of that session.
"""

# ---- cell 1 of 6 ----
# Screen of new engineering problems with state-dependent noise. For each one: how much of the end-point spread stays undetermined
# when the noise inputs of every map step are fixed (nested simulation, no network). Same method as state_noise_candidates/left_over.json.
import os, subprocess, ctypes, json, time, numpy as np
from numpy.polynomial import legendre as Lg
from scipy.special import erf
os.chdir("/home/claude/results"); os.makedirs("new_problems",exist_ok=True)
SRC=r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define DM 24
#define QM 8
typedef struct{uint64_t s[4];int has;double g;}R;
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(R*r){uint64_t*s=r->s,u=rl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return u;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void sd(R*r,uint64_t s){for(int i=0;i<4;i++)r->s[i]=sm(&s);r->has=0;}
static inline double un(R*r){return (nx(r)>>11)*0x1.0p-53;}
static inline double gs(R*r){if(r->has){r->has=0;return r->g;}double u,v,s;do{u=2*un(r)-1;v=2*un(r)-1;s=u*u+v*v;}while(s>=1||s==0);double f=sqrt(-2*log(s)/s);r->g=v*f;r->has=1;return u*f;}
static inline void cr(const double*a,const double*b,double*c){c[0]=a[1]*b[2]-a[2]*b[1];c[1]=a[2]*b[0]-a[0]*b[2];c[2]=a[0]*b[1]-a[1]*b[0];}
static inline double tab(const double*t,int n,double dv,double v){double z=v/dv;int i=(int)z;if(i>n-2)return t[n-1];double f=z-i;return t[i]*(1-f)+t[i+1]*f;}
static inline void rot(const double*q,const double*a,double*o){double t[3],u[3];cr(q+1,a,t);for(int i=0;i<3;i++)t[i]*=2;cr(q+1,t,u);for(int i=0;i<3;i++)o[i]=a[i]+q[0]*t[i]+u[i];}
/* o = Stratonovich drift*dt + sum_i V_i w_i */
static inline void inc(int S,const double*p,const double*x,const double*w,double dt,double*o){
 if(S==0){ /* Coulomb collisions, speed and pitch angle (Rosin et al. eqs 50-54). tables: sqrt(2Dv), F-Dv'/2, Da */
  int n=(int)p[0];double dv=p[1],v=fabs(x[0]);const double*T=p+2;double Da=tab(T+2*n,n,dv,v),u=1-x[1]*x[1];if(u<0)u=0;
  o[0]=tab(T+n,n,dv,v)*dt+tab(T,n,dv,v)*w[0];o[1]=-Da*x[1]*dt+sqrt(2*Da*u)*w[1];}
 else if(S==1){ /* Coulomb collisions, velocity vector. tables: b_perp, (b_par-b_perp)/v^2, drift/v */
  int n=(int)p[0];double dv=p[1],v=sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);const double*T=p+2;double b=tab(T,n,dv,v),c=tab(T+n,n,dv,v),a=tab(T+2*n,n,dv,v),d=x[0]*w[0]+x[1]*w[1]+x[2]*w[2];
  for(int i=0;i<3;i++)o[i]=a*x[i]*dt+b*w[i]+c*x[i]*d;}
 else if(S==2){ /* averaged boost converter: current, voltage; duty and source noise. p=(D,Q,duty,source) */
  double e=(1-p[0])*dt-p[2]*w[0];o[0]=dt+p[3]*w[1]-e*x[1];o[1]=e*x[0]-x[1]/p[1]*dt;}
 else if(S==3){ /* qubit measured along x and z at once: Bloch vector. p=(amplitude 2 sqrt(kappa), drive) ; dr = sum V_i o (dW_i + a r_i dt) */
  double a=p[0],y0=w[0]+a*x[0]*dt,y1=w[1]+a*x[2]*dt,s=x[0]*y0+x[2]*y1;o[0]=a*(y0-s*x[0])+p[1]*x[2]*dt;o[1]=-a*s*x[1];o[2]=a*(y1-s*x[2])-p[1]*x[0]*dt;}
 else if(S==4){ /* quadrotor: position, velocity, quaternion. p=(thrust acc, sd thrust, sd roll/pitch rate, sd yaw rate, drag, yaw rate cmd, pitch rate cmd) */
  const double*q=x+6;double g[3]={p[2]*w[1],p[2]*w[2]+p[6]*dt,p[3]*w[3]+p[5]*dt},f[3]={0,0,p[0]*dt+p[1]*w[0]},t[3];
  for(int i=0;i<3;i++)o[i]=x[3+i]*dt;rot(q,f,t);for(int i=0;i<3;i++)o[3+i]=t[i]-p[4]*x[3+i]*dt;o[5]-=9.81*dt;
  o[6]=-.5*(q[1]*g[0]+q[2]*g[1]+q[3]*g[2]);cr(q+1,g,t);for(int i=0;i<3;i++)o[7+i]=.5*(q[0]*g[i]+t[i]);}
 else if(S==5){ /* solute particle in a random aquifer: p=(aL,aT,Dm,nm, then kx,ky,ph,amp per mode). mean flow 1 along x. noise along and across the local flow */
  int n=(int)p[3];const double*m=p+4;double u[2]={1,0},du[4]={0,0,0,0};
  for(int i=0;i<n;i++){const double*k=m+4*i;double a=k[0]*x[0]+k[1]*x[1]+k[2],c=k[3]*cos(a),s=-k[3]*sin(a),kk=k[0]*k[0]+k[1]*k[1],e0=1-k[0]*k[0]/kk,e1=-k[0]*k[1]/kk;u[0]+=e0*c;u[1]+=e1*c;du[0]+=e0*s*k[0];du[1]+=e0*s*k[1];du[2]+=e1*s*k[0];du[3]+=e1*s*k[1];}
  double U=sqrt(u[0]*u[0]+u[1]*u[1])+1e-9,h[2]={u[0]/U,u[1]/U},A=sqrt(2*(p[0]*U+p[2])),B=sqrt(2*(p[1]*U+p[2]));
  double gU[2]={h[0]*du[0]+h[1]*du[2],h[0]*du[1]+h[1]*du[3]};
  /* physical (Ito) drift u + div D; turn into Stratonovich by subtracting half sum DV V. V1=A h, V2=B n, n=(-h1,h0); th=angle of flow */
  double gt[2]={(h[0]*du[2]-h[1]*du[0])/U,(h[0]*du[3]-h[1]*du[1])/U},nn[2]={-h[1],h[0]};
  double hU=h[0]*gU[0]+h[1]*gU[1],nU=nn[0]*gU[0]+nn[1]*gU[1],ht=h[0]*gt[0]+h[1]*gt[1],nt=nn[0]*gt[0]+nn[1]*gt[1],DL=A*A/2,DT=B*B/2;
  /* div D with D=DL hh+DT nn : (h.grad DL) h + DL[(div h)h+(h.grad)h] + (n.grad DT) n + DT[(div n)n+(n.grad)n]; div h = nt, (h.grad)h = ht n, div n = -ht, (n.grad)n = -nt h */
  double al=p[0]*hU+DL*nt-DT*nt, an=DL*ht+p[1]*nU-DT*ht;
  /* half DV1 V1 = .5(A (h.grad A) h + A^2 ht n), A h.grad A = aL hU ; half DV2 V2 = .5(aT nU n - B^2 nt h) */
  al-=.5*p[0]*hU-.5*B*B*nt; an-=.5*A*A*ht+.5*p[1]*nU;
  for(int i=0;i<2;i++)o[i]=(u[i]+al*h[i]+an*nn[i])*dt+A*h[i]*w[0]+B*nn[i]*w[1];}
 else if(S==6){ /* polarisation in a long fibre at n frequencies that share one birefringence path: ds_j = a f_j dW x s_j. p=(n,a) */
  int n=(int)p[0];for(int j=0;j<n;j++){double b[3];for(int i=0;i<3;i++)b[i]=p[1]*(j+1.)/n*w[i];cr(b,x+3*j,o+3*j);}}
 else if(S==7){ /* two particles in one flow made of 6 random modes. p=(amp, then kx,ky,ph per mode) */
  for(int a=0;a<2;a++){const double*y=x+2*a;o[2*a]=o[2*a+1]=0;for(int i=0;i<6;i++){const double*k=p+1+3*i;double z=p[0]*cos(k[0]*y[0]+k[1]*y[1]+k[2])*w[i]/sqrt(k[0]*k[0]+k[1]*k[1]);o[2*a]-=k[1]*z;o[2*a+1]+=k[0]*z;}}}
 else if(S==8){ /* stirred tank: conversion, temperature; flow and coolant noise. p=(Da,B,beta,Tc,flow,coolant) */
  double r=p[0]*(1-x[0])*exp(x[1]),f=dt+p[4]*w[0],c=p[2]*dt+p[5]*w[1];o[0]=-x[0]*f+r*dt;o[1]=-x[1]*f+p[1]*r*dt-(x[1]-p[3])*c;}
 else if(S==9){ /* room temperature above outdoors: random ventilation and solar gain. p=(loss,gain,vent noise,solar noise) */
  o[0]=p[1]*dt+p[3]*w[1]-x[0]*(p[0]*dt+p[2]*w[0]);}
 else { /* attitude + velocity from gyro and accelerometer paths: repeats the earlier screen */
  double g[3]={p[0]*w[0],p[0]*w[1],p[0]*w[2]},a[3]={p[1]*w[3],p[1]*w[4],p[1]*w[5]+p[2]*dt},t[3];const double*v=x+1;
  o[0]=-.5*(v[0]*g[0]+v[1]*g[1]+v[2]*g[2]);cr(v,g,t);for(int i=0;i<3;i++)o[1+i]=.5*(x[0]*g[i]+t[i]);rot(x,a,o+4);o[6]-=p[2]*dt;}
}
static inline void nrm(double*v,int n){double s=0;for(int i=0;i<n;i++)s+=v[i]*v[i];s=1/sqrt(s);for(int i=0;i<n;i++)v[i]*=s;}
static inline void step(int S,const double*p,int d,double*x,const double*w,double dt){double a[DM],b[DM],y[DM];
 inc(S,p,x,w,dt,a);for(int i=0;i<d;i++)y[i]=x[i]+a[i];if(S==0){if(y[1]>1)y[1]=1;if(y[1]<-1)y[1]=-1;}
 inc(S,p,y,w,dt,b);for(int i=0;i<d;i++)x[i]+=.5*(a[i]+b[i]);
 if(S==0){if(x[0]<0)x[0]=-x[0];if(x[1]>1)x[1]=1;if(x[1]<-1)x[1]=-1;}
 if(S==3)nrm(x,3);if(S==4)nrm(x+6,4);if(S==6)for(int j=0;j<d/3;j++)nrm(x+3*j,3);if(S==10)nrm(x,4);}
void run(int S,const double*p,int d,int q,double*x,int n,int m,double dt,uint64_t seed){
 #pragma omp parallel for
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double w[QM],s=sqrt(dt);for(int l=0;l<m;l++){for(int c=0;c<q;c++)w[c]=s*gs(&r);step(S,p,d,x+(size_t)o*d,w,dt);}}}
void nest(int S,const double*p,int d,int q,const double*x0,int n,int M,int k,int N,int m,double T,const double*P,const double*Pi,uint64_t seed,double*X,double*A){
 int na=q*(q-1)/2;double dt=T/k/m,s0=sqrt(dt);
 #pragma omp parallel for schedule(dynamic,2)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*I0=calloc(k*(N+1)*q,8),*dW=malloc(8*m*q),*I=malloc(8*(N+1)*q),W[QM];
  for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I0[(j*N+i)*q+c]+=P[i*m+l]*dW[l*q+c];}
  for(int e=0;e<M;e++){double x[DM];memcpy(x,x0+(size_t)o*d,8*d);
   for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);
    if(N){memset(I,0,8*N*q);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I[i*q+c]+=P[i*m+l]*dW[l*q+c];
     for(int i=0;i<N*q;i++)I[i]=I0[j*N*q+i]-I[i];
     for(int l=0;l<m;l++)for(int i=0;i<N;i++){double z=Pi[l*N+i];for(int c=0;c<q;c++)dW[l*q+c]+=z*I[i*q+c];}}
    double*a=A?A+(((size_t)o*M+e)*k+j)*na:0;if(a)memset(a,0,8*na);memset(W,0,sizeof W);
    for(int l=0;l<m;l++){const double*w=dW+l*q;
     if(a){int u=0;for(int i=0;i<q;i++)for(int h=i+1;h<q;h++)a[u++]+=.5*(W[i]*w[h]-W[h]*w[i]);for(int c=0;c<q;c++)W[c]+=w[c];}
     step(S,p,d,x,w,dt);}}
   memcpy(X+((size_t)o*M+e)*d,x,8*d);}
  free(I0);free(dW);free(I);}}
'''
open("new_problems/screen.c","w").write(SRC)
print(subprocess.run("gcc -O3 -march=native -fopenmp -shared -fPIC -o new_problems/screen.so new_problems/screen.c -lm",shell=True,capture_output=True,text=True).stderr[:1500])
L=ctypes.CDLL(os.path.abspath("new_problems/screen.so")); D=ctypes.c_double; I=ctypes.c_int; U=ctypes.c_uint64
ptr=lambda a: a.ctypes.data_as(ctypes.POINTER(D)) if a is not None else None
def run(S,p,x,q,T,dt,seed): p=np.array(p,float); x=np.ascontiguousarray(x,float).copy(); L.run(I(S),ptr(p),I(x.shape[1]),I(q),ptr(x),I(len(x)),I(int(round(T/dt))),D(dt),U(seed)); return x
def nest(S,p,x0,q,M,k,N,m,T,seed,area=False):
    p=np.array(p,float); x0=np.ascontiguousarray(x0,float); n,d=x0.shape; u=(np.arange(m)+.5)/m
    P=np.ascontiguousarray(np.stack([Lg.legval(2*u-1,np.eye(max(N,1))[i]) for i in range(max(N,1))])); Pi=np.ascontiguousarray(P.T@np.linalg.inv(P@P.T))
    X=np.empty((n,M,d)); A=np.empty((n,M,k,q*(q-1)//2)) if area else None
    L.nest(I(S),ptr(p),I(d),I(q),ptr(x0),I(n),I(M),I(k),I(N),I(m),D(T),ptr(P),ptr(Pi),U(seed),ptr(X),ptr(A)); return X,A
rng=np.random.default_rng(5)
# --- tables for Coulomb collisions (normalised as in Rosin et al.: background exp(-v^2/2))
nv=8001; dv=1e-3; v=np.maximum(np.arange(nv)*dv,1e-3); y=v/np.sqrt(2); Ph=erf(y); dPh=2/np.sqrt(np.pi)*np.exp(-y*y)
G=np.where(y<.02,2*y/(3*np.sqrt(np.pi))*(1-.6*y*y),(Ph-y*dPh)/(2*y*y)); Dv=G/v; Dav2=(Ph-G)/(2*v)          # Dv and v^2 Da
vc=np.maximum(v,.05); yc=vc/np.sqrt(2); Gc=np.interp(vc,v,G); Dvc=Gc/vc; Da=(erf(yc)-Gc)/(2*vc**3); F=2*vc*(Da-Dvc); dDv=np.gradient(Dvc,dv)
pol=np.r_[nv,dv,np.sqrt(2*Dvc),F-.5*dDv,Da]
bpar=np.sqrt(2*Dv); bper=np.sqrt(2*Dav2); c=(bpar-bper)/v**2; c[:30]=c[30]; db=np.gradient(bper,dv); dc=np.gradient(c,dv)
cor=.5*(db*bpar/v+dc*v*bpar+c*bpar+c*(bpar+2*bper)); car=np.r_[nv,dv,bper,c,-2*Dv-cor]
# --- checks of the physics
x=run(1,car,rng.normal(0,.3,(20000,3)),3,30.,.004,1); print("Coulomb: variance per velocity component after 30 collision times %.3f (Maxwellian: 1), mean speed %.3f (%.3f)"%((x**2).mean(),np.linalg.norm(x,axis=1).mean(),np.sqrt(8/np.pi)))

# ---- cell 2 of 6 ----
def fit(y,A):  # residual variance after a linear + quadratic fit on the areas, for each fixed set of inputs
    n,M,_=y.shape; k,na=A.shape[2:]; B=A.reshape(n,M,-1); B=B-B.mean(1,keepdims=True); B=B/B.std(1,keepdims=True); a=B.shape[-1]; F=[np.ones((n,M,1)),B]
    if a*(a+1)//2+a+1<M/4: i,j=np.triu_indices(a); F.append(B[...,i]*B[...,j])
    elif k*(na*(na+1)//2)+a+1<M/4:                                                  # many channels: products of areas of the same step only
        i,j=np.triu_indices(na); F+=[B[...,s*na+i]*B[...,s*na+j] for s in range(k)]
    F=np.concatenate(F,-1); out=[]
    for o in range(n):
        G=F[o].T@F[o]; c=np.linalg.solve(G,F[o].T@y[o]); out.append(((y[o]-F[o]@c)**2).sum(0)/(M-F.shape[-1]))
    return np.array(out)
# --- problem set-ups
n=160; r2=np.random.default_rng(11)
nm=12; kv=np.round(r2.normal(0,1,(200,2))*3)/3; kv=kv[(kv**2).sum(1)>.2][:nm]; modes=np.column_stack([kv,r2.uniform(0,2*np.pi,nm),np.full(nm,np.sqrt(.5)*np.sqrt(2/nm))])   # flow on a periodic box of side 6 pi, log-conductivity variance 0.5
aq=np.r_[.1,.01,.002,nm,modes.ravel()]
fk=r2.uniform(0,2*np.pi,6); fm=r2.uniform(1,2,6); flow=np.r_[.5,np.column_stack([fm*np.cos(fk),fm*np.sin(fk),r2.uniform(0,2*np.pi,6)]).ravel()]
hover=lambda: np.tile([0,0,0,0,0,0,1.,0,0,0],(n,1))
def pure(): z=r2.normal(size=(n,3)); return z/np.linalg.norm(z,axis=1,keepdims=True)
s=np.sqrt(.1); q1=(np.sqrt(.60)/1.21*s,np.sqrt(.15)*s,np.sqrt(.05)*s)   # control noise of Minarik et al. 2024 (covariance per 0.1 s step, mass 1.21 kg)
sep=lambda X: X[...,2:]-X[...,:2]
SYS={
 "check: gyro attitude, as in the first screen":(10,[1.,1.,9.81],lambda:np.tile([1.,0,0,0,0,0,0],(n,1)),6,1.,lambda X:X[...,:4],1200),
 "Coulomb, published beam test, pitch angle":(0,pol,lambda:np.tile([.5,.8],(n,1)),2,.02,lambda X:X[...,1:],700),
 "Coulomb, published beam test x10 longer, pitch angle":(0,pol,lambda:np.tile([.5,.8],(n,1)),2,.2,lambda X:X[...,1:],700),
 "Coulomb, fast beam slows and scatters, velocity vector":(1,car,lambda:np.tile([0,0,2.],(n,1)),3,3.,lambda X:X,1000),
 "Boost converter, 5% duty and 10% source noise per cycle":(2,[.5,10,.05*s,.1*s],lambda:np.tile([.4,2.],(n,1)),2,10.,lambda X:X,700),
 "Qubit read along two axes, rates of the 2016 experiment, 1 us":(3,[np.sqrt(1.5),0.],pure,2,1.,lambda X:X,700),
 "Qubit read along two axes, 3 us":(3,[np.sqrt(1.5),0.],pure,2,3.,lambda X:X,700),
 "Quadrotor, published control noise, velocity":(4,[9.81,*q1,0,0,0],hover,4,1.5,lambda X:X[...,3:6],1600),
 "Quadrotor, published control noise, attitude":(4,[9.81,*q1,0,0,0],hover,4,1.5,lambda X:X[...,6:],1600),
 "Quadrotor in a 2 g turn, control noise x4, velocity":(4,[20.,*[4*a for a in q1],0,0,2.],hover,4,1.5,lambda X:X[...,3:6],1600),
 "Quadrotor in a 2 g turn, control noise x4, attitude":(4,[20.,*[4*a for a in q1],0,0,2.],hover,4,1.5,lambda X:X[...,6:],1600),
 "Aquifer, solute particle over 4 correlation lengths":(5,aq,lambda:r2.uniform(0,6*np.pi,(n,2)),2,4.,lambda X:X,500),
 "Fibre polarisation, band edge turns 1 rad":(6,[4,.63],lambda:np.tile([1.,0,0]*4,(n,1)),3,1.,lambda X:X,1000),
 "Fibre polarisation, band edge turns 3 rad":(6,[4,1.88],lambda:np.tile([1.,0,0]*4,(n,1)),3,1.,lambda X:X,1000),
 "Mixing by 6 random flow modes, separation of two particles":(7,flow,lambda:(lambda a:np.column_stack([a,a+[.3,0]]))(r2.uniform(0,6,(n,2))),6,1.,sep,2400),
 "Stirred tank, flow and coolant noise":(8,[.072,8.,.3,-1.,.1,.1],lambda:np.tile([.2,.9],(n,1)),2,3.,lambda X:X,700),
 "Room, random ventilation and solar gain":(9,[1.,10.,.3,3.],lambda:np.tile([10.],(n,1)),2,2.,lambda X:X,700)}
# --- checks: a uniform cloud must stay uniform in the aquifer; pure qubit states spread at the measured rate; converter rests at its operating point
x=run(5,aq,r2.uniform(0,6*np.pi,(60000,2)),2,20.,.01,3)%(6*np.pi); h=np.histogram2d(x[:,0],x[:,1],bins=8)[0]; print("aquifer: chi2 of a uniform cloud after 20 time units %.0f for 63 degrees of freedom"%(((h-h.mean())**2/h.mean()).sum()))
x=run(3,[np.sqrt(1.5),0.],np.tile([1.,0,0],(40000,1)),2,.1,.001,4); print("qubit: angular spread rate %.2f per us (experiment: 1.5 expected, 1.4 measured)"%(np.arctan2(x[:,2],x[:,0]).var()/.1))
x=run(2,[.5,10,0,0],[[.4,2.]],2,10.,.01,5); print("converter operating point",x)
res={}; t00=time.time()
for name,(S,p,st,q,T,sel,M) in SYS.items():
    t0=time.time(); x0=st(); X,_a=nest(S,p,x0,q,M,1,0,512,T,21); sp2=sel(X).var(1,ddof=1).sum(-1).mean(); out={"spread":float(np.sqrt(sp2)),"channels":q,"T":T}; line=[]
    for k in (2,4,8):
        m=max(64,512//k); X3,A=nest(S,p,x0,q,M,k,3,m,T,22+k,True); X4,_a=nest(S,p,x0,q,M,k,4,m,T,42+k); e3=sel(X3).var(1,ddof=1).sum(-1); e4=sel(X4).var(1,ddof=1).sum(-1); ea=fit(sel(X3),A).sum(-1)
        b=np.random.default_rng(0).integers(0,n,(2000,n)); se=lambda e: float(np.sqrt(e[b].mean(1)/sp2).std())
        out[str(k)]=dict(c3=float(np.sqrt(e3.mean()/sp2)),c4=float(np.sqrt(e4.mean()/sp2)),area=float(np.sqrt(ea.mean()/sp2)),se=[se(e3),se(e4),se(ea)]); o=out[str(k)]; line.append("%d: %.2f / %.2f / %.2f"%(k,100*o["c3"],100*o["c4"],100*o["area"]))
    res[name]=out; json.dump(res,open("new_problems/screen.json","w"),indent=1)
    print("%-62s spread %.3g | left over, %% of spread, 3 coefs / 4 coefs / 3 + area at "%(name,out["spread"])+" | ".join(line)+"  (%.0f s)"%(time.time()-t0),flush=True)
print("total %.0f s"%(time.time()-t00))

# ---- cell 3 of 6 ----
# Light in a long optical fibre: i dX + (1/2) X_xx dt + i sqrt(g) sum_k sigma_k X_x o dW_k + |X|^2 X dt = 0 (Berg, Cohen, Dujardin 2020, eq. 9; Gazeau 2013, eq. 1.1 up to the factor 1/2).
# (a) nested simulation as before; (b) path-wise error of Strang splitting against the number of steps, without and with the area in the rotation of each frequency.
SRC2=r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <complex.h>
typedef double complex C;
typedef struct{uint64_t s[4];int has;double g;}R;
static inline uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(R*r){uint64_t*s=r->s,u=rl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return u;}
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void sd(R*r,uint64_t s){for(int i=0;i<4;i++)r->s[i]=sm(&s);r->has=0;}
static inline double un(R*r){return (nx(r)>>11)*0x1.0p-53;}
static inline double gs(R*r){if(r->has){r->has=0;return r->g;}double u,v,s;do{u=2*un(r)-1;v=2*un(r)-1;s=u*u+v*v;}while(s>=1||s==0);double f=sqrt(-2*log(s)/s);r->g=v*f;r->has=1;return u*f;}
#define N 128
static C tw[N/2];static int rv[N];static double xi[N];
void init(double L){for(int i=0;i<N/2;i++)tw[i]=cexp(-2*M_PI*I*i/N);for(int i=0;i<N;i++){int r=0;for(int b=1,j=i;b<N;b<<=1,j>>=1)r=(r<<1)|(j&1);rv[i]=r;xi[i]=2*M_PI/L*(i<N/2?i:i-N);}xi[N/2]=0;}
static void fft(C*a,int inv){for(int i=0;i<N;i++)if(rv[i]>i){C t=a[i];a[i]=a[rv[i]];a[rv[i]]=t;}
 for(int l=2;l<=N;l<<=1){int h=l/2,s=N/l;for(int i=0;i<N;i+=l)for(int j=0;j<h;j++){C w=inv?conj(tw[j*s]):tw[j*s];double br=creal(a[i+j+h]),bi=cimag(a[i+j+h]),wr=creal(w),wi=cimag(w);C v=(br*wr-bi*wi)+I*(br*wi+bi*wr),u=a[i+j];a[i+j]=u+v;a[i+j+h]=u-v;}}
 if(inv)for(int i=0;i<N;i++)a[i]/=N;}
static void nl(C*X,double dt){for(int j=0;j<N;j++){double p=creal(X[j])*creal(X[j])+cimag(X[j])*cimag(X[j])+creal(X[N+j])*creal(X[N+j])+cimag(X[N+j])*cimag(X[N+j]);C e=cos(p*dt)+I*sin(p*dt);X[j]*=e;X[N+j]*=e;}}
/* linear part of one step: phase and, at each frequency, one rotation. A: areas (A23,A31,A12) or 0 */
static void lin(C*X,double g,double dt,const double*w,const double*A){double s=sqrt(g);fft(X,0);fft(X+N,0);
 for(int j=0;j<N;j++){double k=xi[j],b[3];for(int i=0;i<3;i++)b[i]=s*k*w[i]+(A?2*g*k*k*A[i]:0);double t=sqrt(b[0]*b[0]+b[1]*b[1]+b[2]*b[2]),c=cos(t),q=t>1e-14?sin(t)/t:1;C ph=cos(.5*k*k*dt)-I*sin(.5*k*k*dt),u=X[j],v=X[N+j];
  X[j]=ph*(c*u-I*q*(b[2]*u+(b[0]-I*b[1])*v));X[N+j]=ph*(c*v-I*q*((b[0]+I*b[1])*u-b[2]*v));}
 fft(X,1);fft(X+N,1);}
void nest(double g,const C*X0,int n,int M,int k,int Nc,int m,double T,const double*P,const double*Pi,uint64_t seed,float*Y,double*Ar){
 double dt=T/k/m,s0=sqrt(dt);
 #pragma omp parallel for schedule(dynamic,1)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*I0=calloc(k*(Nc+1)*3,8),*dW=malloc(24*m),*J=malloc(24*(Nc+1));C X[2*N];
  for(int j=0;j<k;j++){for(int l=0;l<m*3;l++)dW[l]=s0*gs(&r);for(int i=0;i<Nc;i++)for(int l=0;l<m;l++)for(int c=0;c<3;c++)I0[(j*Nc+i)*3+c]+=P[i*m+l]*dW[l*3+c];}
  for(int e=0;e<M;e++){memcpy(X,X0,sizeof X);
   for(int j=0;j<k;j++){for(int l=0;l<m*3;l++)dW[l]=s0*gs(&r);
    if(Nc){memset(J,0,24*Nc);for(int i=0;i<Nc;i++)for(int l=0;l<m;l++)for(int c=0;c<3;c++)J[i*3+c]+=P[i*m+l]*dW[l*3+c];for(int i=0;i<Nc*3;i++)J[i]=I0[j*Nc*3+i]-J[i];
     for(int l=0;l<m;l++)for(int i=0;i<Nc;i++)for(int c=0;c<3;c++)dW[l*3+c]+=Pi[l*Nc+i]*J[i*3+c];}
    double*a=Ar?Ar+(((size_t)o*M+e)*k+j)*3:0,W[3]={0,0,0};if(a)a[0]=a[1]=a[2]=0;
    for(int l=0;l<m;l++){const double*w=dW+3*l;if(a){a[0]+=.5*(W[1]*w[2]-W[2]*w[1]);a[1]+=.5*(W[2]*w[0]-W[0]*w[2]);a[2]+=.5*(W[0]*w[1]-W[1]*w[0]);for(int c=0;c<3;c++)W[c]+=w[c];}
     nl(X,.5*dt);lin(X,g,dt,w,0);nl(X,.5*dt);}}
   float*y=Y+((size_t)o*M+e)*4*N;for(int j=0;j<2*N;j++){y[2*j]=creal(X[j]);y[2*j+1]=cimag(X[j]);}}
  free(I0);free(dW);free(J);}}
/* squared path-wise errors of splitting with K steps: E[n][L][3] = no area, +area, -area(sign check) */
void solve(double g,const C*X0,int n,int m,double T,int L,const int*Ks,uint64_t seed,double*E,double*mass){double dt=T/m,s0=sqrt(dt),dx=2*M_PI/xi[1]/N;
 #pragma omp parallel for schedule(dynamic,1)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*dW=malloc(24*m);C Z[2*N],X[2*N];for(int l=0;l<3*m;l++)dW[l]=s0*gs(&r);
  memcpy(Z,X0,sizeof Z);for(int l=0;l<m;l++){nl(Z,.5*dt);lin(Z,g,dt,dW+3*l,0);nl(Z,.5*dt);}double q=0;for(int j=0;j<2*N;j++)q+=creal(Z[j]*conj(Z[j]))*dx;mass[o]=q;
  for(int a=0;a<L;a++)for(int v=0;v<3;v++){int K=Ks[a],mm=m/K;double h=T/K;memcpy(X,X0,sizeof X);
   for(int j=0;j<K;j++){double W[3]={0,0,0},A[3]={0,0,0};for(int l=j*mm;l<(j+1)*mm;l++){const double*w=dW+3*l;A[0]+=.5*(W[1]*w[2]-W[2]*w[1]);A[1]+=.5*(W[2]*w[0]-W[0]*w[2]);A[2]+=.5*(W[0]*w[1]-W[1]*w[0]);for(int c=0;c<3;c++)W[c]+=w[c];}
    if(v==2)for(int c=0;c<3;c++)A[c]=-A[c];nl(X,.5*h);lin(X,g,h,W,v?A:0);nl(X,.5*h);}
   double e=0;for(int j=0;j<2*N;j++)e+=creal((X[j]-Z[j])*conj(X[j]-Z[j]))*dx;E[((size_t)o*L+a)*3+v]=e;}
  free(dW);}}
'''
open("new_problems/manakov.c","w").write(SRC2)
print(subprocess.run("gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o new_problems/manakov.so new_problems/manakov.c -lm",shell=True,capture_output=True,text=True).stderr[:1500])
Q=ctypes.CDLL(os.path.abspath("new_problems/manakov.so")); vp=lambda a: a.ctypes.data_as(ctypes.c_void_p) if a is not None else None
def field(L_,eta,th): x=(np.arange(128)/128-.5)*L_; f=eta/np.cosh(eta*x); return np.concatenate([np.cos(th/2)*f,np.sin(th/2)*f]).astype(complex)
def mnest(g,X0,n,M,k,Nc,m,T,seed,area=False):
    u=(np.arange(m)+.5)/m; P=np.ascontiguousarray(np.stack([Lg.legval(2*u-1,np.eye(max(Nc,1))[i]) for i in range(max(Nc,1))])); Pi=np.ascontiguousarray(P.T@np.linalg.inv(P@P.T))
    Y=np.empty((n,M,512),np.float32); A=np.empty((n,M,k,3)) if area else None; Q.nest(D(g),vp(X0),n,M,k,Nc,m,D(T),vp(P),vp(Pi),U(seed),vp(Y),vp(A)); return Y.astype(float),A
fib={}; t0=time.time()
for name,g,T,Lb,eta,th in (("published convergence test of 2020 (noise 1, length 1)",1.,1.,32.,1.,np.pi/4),("published test of 2013 (noise 0.1, length 4)",.1*2,4./2*1.,64.,.5,-np.pi/2)):
    # the 2013 paper has X_xx without the factor 1/2: x -> x/sqrt(2) gives the same equation with noise 0.1*1/... handled below
    pass

# ---- cell 4 of 6 ----
# 1. The published collision test again, but with the velocity written in Cartesian components (same physics, other noise channels)
extra={}
for T in (.02,.2):
    n=160; x0=np.tile([.5*.6,0,.5*.8],(n,1)); mu=lambda X:(X[...,2]/np.linalg.norm(X,axis=-1))[...,None]
    X,_a=nest(1,car,x0,3,1000,1,0,512,T,21); sv=X.var(1,ddof=1).sum(-1).mean(); sm_=mu(X).var(1,ddof=1).sum(-1).mean()
    for k in (2,4,8):
        X3,A=nest(1,car,x0,3,1000,k,3,max(64,512//k),T,22+k,True); o=[np.sqrt(X3.var(1,ddof=1).sum(-1).mean()/sv),np.sqrt(fit(X3,A).sum(-1).mean()/sv),np.sqrt(mu(X3).var(1,ddof=1).sum(-1).mean()/sm_),np.sqrt(fit(mu(X3),A).sum(-1).mean()/sm_)]
        extra["Coulomb Cartesian T=%g, %d steps"%(T,k)]=[float(v) for v in o]; print("collisions in Cartesian velocity, T=%-4g %d steps | velocity: 3 coefs %.2f%%, + area %.2f%% | pitch angle: %.2f%%, %.2f%%"%(T,k,*[100*v for v in o]),flush=True)
json.dump(extra,open("new_problems/collisions_cartesian.json","w"),indent=1)
# 2. The fibre. 2020 test: noise 1, length 1, sech pulse. 2013 test: noise 0.1, length 4 with X_xx (no 1/2); x = sqrt(2) y turns it into this form with noise 0.05
SET={"2020 test, strong polarisation noise":(1.,1.,32.,1.,1.,np.pi/4),"2013 test, moderate polarisation noise":(.05,4.,64.,.5,.5*np.sqrt(2),-np.pi/2)}
fib={}; Ks=np.array([1,2,4,8,16,32,64,128,256,512],dtype=np.int32)
for name,(g,T,Lb,amp,wid,th) in SET.items():
    t0=time.time(); Q.init(D(Lb)); x=(np.arange(128)/128-.5)*Lb; f=amp/np.cosh(wid*x); X0=np.ascontiguousarray(np.r_[np.cos(th/2)*f,np.sin(th/2)*f].astype(complex)); dx=Lb/128; m0=(abs(X0)**2).sum()*dx
    p=abs(np.fft.fft(f))**2; k_=np.abs(2*np.pi*np.fft.fftfreq(128,dx)); srt=np.argsort(k_); half=np.interp(-.5,-(p[srt]/p.max()),k_[srt]); turn=2*np.sqrt(g)*half*np.sqrt(8/np.pi)*np.sqrt(T)
    E=np.zeros((200,len(Ks),3)); ma=np.zeros(200); Q.solve(D(g),vp(X0),200,4096,D(T),len(Ks),vp(Ks),U(77),vp(E),vp(ma)); n,M=24,500
    Y,_a=mnest(g,X0,n,M,1,0,512,T,31); sp2=Y.var(1,ddof=1).sum(-1).mean()*dx; out={"mass error":float(abs(ma-m0).max()/m0),"spread / size":float(np.sqrt(sp2/m0)),"turn at half power (rad)":float(turn),"K":Ks.tolist()}
    for j,l in enumerate(("splitting","splitting + area","wrong sign")): out[l]=[float(np.sqrt(v/sp2)) for v in E[:,:,j].mean(0)]
    print("%s | mass kept to %.0e | mean turn at the half-power frequency %.2f rad | spread %.2f of the pulse"%(name,out["mass error"],turn,out["spread / size"]))
    for l in ("splitting","splitting + area","wrong sign"): print("   path error, %% of spread, %-17s"%l," ".join("%d:%.2f"%(k,100*v) for k,v in zip(Ks,out[l])),flush=True)
    for k in (2,4,8):
        m=max(64,512//k); Y3,A=mnest(g,X0,n,M,k,3,m,T,32+k,True); e3=Y3.var(1,ddof=1).sum(-1)*dx; ea=fit(Y3,A).sum(-1)*dx; Y4,_a=mnest(g,X0,n,M,k,4,m,T,52+k); e4=Y4.var(1,ddof=1).sum(-1)*dx
        b=np.random.default_rng(0).integers(0,n,(2000,n)); se=lambda e: float(np.sqrt(e[b].mean(1)/sp2).std()); out[str(k)]=dict(c3=float(np.sqrt(e3.mean()/sp2)),c4=float(np.sqrt(e4.mean()/sp2)),area=float(np.sqrt(ea.mean()/sp2)),se=[se(e3),se(e4),se(ea)]); o=out[str(k)]
        print("   %d steps | left over: 3 coefs %.2f%% (+-%.2f) | 4 coefs %.2f%% | 3 + area %.2f%% (+-%.2f) | %.0f s"%(k,100*o["c3"],100*o["se"][0],100*o["c4"],100*o["area"],100*o["se"][2],time.time()-t0),flush=True)
    fib[name]=out; json.dump(fib,open("new_problems/fibre.json","w"),indent=1)

# ---- cell 5 of 6 ----
# 1 us of readout, amplitude from the experiment (1.5 rad^2 per us), ideal detector. Inputs per bin: average only (1 coefficient), 3 coefficients, average + area
def linfit(y,A):
    n,M,_=y.shape; B=A.reshape(n,M,-1); out=[]
    for o in range(n): F=np.c_[np.ones(M),B[o]/B[o].std(0)]; c=np.linalg.lstsq(F,y[o],rcond=None)[0]; out.append(((y[o]-F@c)**2).sum()/(M-F.shape[1]))
    return np.array(out)
qb={}; n=200; z=np.random.default_rng(3).normal(size=(n,3)); eq=z.copy(); eq[:,1]=0; pures={"any pure state":z/np.linalg.norm(z,axis=1,keepdims=True),"state in the measured plane":eq/np.linalg.norm(eq,axis=1,keepdims=True)}
for lab,x0 in pures.items():
    X,_a=nest(3,[np.sqrt(1.5),0.],x0,2,800,1,0,1024,1.,5); sp=X.var(1,ddof=1).sum(-1).mean()
    for k in (4,16,64):
        m=1024//k; X1,A1=nest(3,[np.sqrt(1.5),0.],x0,2,800,k,1,m,1.,6+k,True); X3,_a=nest(3,[np.sqrt(1.5),0.],x0,2,800,k,3,m,1.,7+k)
        o=[float(np.sqrt(v/sp)) for v in (X1.var(1,ddof=1).sum(-1).mean(),X3.var(1,ddof=1).sum(-1).mean(),linfit(X1,A1).mean())]; qb["%s, %d bins"%(lab,k)]=o
        print("%-28s %2d bins of %3.0f ns | bin averages only %.1f%% | 3 coefs %.1f%% | average + area %.1f%% of the spread"%(lab,k,1000/k,*[100*v for v in o]),flush=True)
json.dump(qb,open("new_problems/qubit_bins.json","w"),indent=1)

# ---- cell 6 of 6 ----
# In the first run the area entered with the opposite sign (its "wrong sign" column is the one that converges). Correct the source, rebuild under a new name, relabel the saved numbers.
src=open("new_problems/manakov.c").read(); assert src.count("(A?2*g*k*k*A[i]:0)")==1; src=src.replace("s*k*w[i]+(A?2*g*k*k*A[i]:0)","s*k*w[i]-(A?2*g*k*k*A[i]:0)"); open("new_problems/manakov.c","w").write(src)
print(subprocess.run("gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o new_problems/manakov2.so new_problems/manakov.c -lm",shell=True,capture_output=True,text=True).stderr[:500])
Q2=ctypes.CDLL(os.path.abspath("new_problems/manakov2.so")); fib=json.load(open("new_problems/fibre.json"))
for v in fib.values():
    if "wrong sign" in v: v["splitting + area, opposite sign"]=v.pop("splitting + area"); v["splitting + area"]=v.pop("wrong sign")
def need(err,target):
    for i in range(len(Ks)-1):
        if err[i]>=target>err[i+1]: return float(Ks[i]*2**(np.log(err[i]/target)/np.log(err[i]/err[i+1])))
    return float("nan")
for name,(g,T,Lb,amp,wid,th) in SET.items():
    Q2.init(D(Lb)); x=(np.arange(128)/128-.5)*Lb; f=amp/np.cosh(wid*x); X0=np.ascontiguousarray(np.r_[np.cos(th/2)*f,np.sin(th/2)*f].astype(complex)); m0=(abs(X0)**2).sum()*Lb/128; sp2=(fib[name]["spread / size"]**2)*m0
    n=300; E=np.zeros((n,len(Ks),3)); ma=np.zeros(n); Q2.solve(D(g),vp(X0),n,8192,D(T),len(Ks),vp(Ks),U(901),vp(E),vp(ma)); r=lambda e: np.sqrt(e.mean(0)/sp2)
    pl,ar=r(E[:,:,0]),r(E[:,:,1]); b=np.random.default_rng(0).integers(0,n,(1000,n)); out={}
    for K0 in (64,256,512):
        i=list(Ks).index(K0); s=need(ar,pl[i]); bs=[need(r(E[q,:,1]),r(E[q,:,0])[i]) for q in b]; out[K0]=(s,*np.percentile(bs,[2.5,97.5]))
    fib[name]["check, 300 new paths, reference 8192 steps"]=dict(splitting=pl.tolist(),area=ar.tolist(),steps_with_area_for_plain={str(k):list(map(float,v)) for k,v in out.items()})
    print(name); print("   plain ",np.round(100*pl,2)); print("   + area",np.round(100*ar,2)); print("   order between 64 and 512 steps: plain %.2f, with area %.2f"%(np.log2(pl[6]/pl[9])/3,np.log2(ar[6]/ar[9])/3)); print("   steps with area that match plain splitting: "+"; ".join("%d -> %.1f [%.1f, %.1f]"%(k,*v) for k,v in out.items()),flush=True)
json.dump(fib,open("new_problems/fibre.json","w"),indent=1)
# strength of the 2013 test in link terms: 0.05 ps/sqrt(km) (typical modern fibre, Pilori et al. 2019), 100 GBd channel, half-power offset 50 GHz
for nm in fib: tau=fib[nm]["turn at half power (rad)"]/(2*np.pi*50e9)*1e12; print(nm,"= mean delay %.2f ps at 50 GHz offset = %.0f km at 0.05 ps/sqrt(km)"%(tau,(tau/.05)**2))
