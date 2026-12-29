
/* Fine solver and exact noise features for the 2-D SSFM path-weight test.
   State   dX = (X - X^3) dt + dW                         (SSFM toy drift in each coordinate, constant additive noise)
   Weight  dw = b(X).dW - |b|^2/2 dt  (Ito)               log dP/dQ for the target drift  x - x^3 + b(x)
   curl    b = kap(-tanh x2, tanh x1)     gradient  b = kap(tanh x1, tanh x2)                                         */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static inline uint64_t nx(uint64_t*s){uint64_t z=(*s+=0x9E3779B97F4A7C15ULL);z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);}
#define B 16                                             /* paths simulated together */
static inline void normals(uint64_t*s,double*restrict z){ double u[B],v[B]; for(int i=0;i<B/2;i++){uint64_t r=nx(s),q=nx(s); u[i]=((r>>11)+1)*1.1102230246251565e-16; v[i]=(q>>11)*1.1102230246251565e-16*6.283185307179586;}
 for(int i=0;i<B/2;i++){double a=sqrt(-2*log(u[i])); z[i]=a*cos(v[i]); z[i+B/2]=a*sin(v[i]);} }
/* one fine step. mode 0: proposal Q with both weights. mode 1: target with curl drift. mode 2: target with gradient drift */
static inline void step(int mode,double kap,double d,double*restrict x,double*restrict y,double*restrict wc,double*restrict wg,const double*restrict p,const double*restrict q){
 #pragma omp simd
 for(int i=0;i<B;i++){ double tx=tanh(x[i]),ty=tanh(y[i]); double c1=mode==1?-kap*ty:mode==2?kap*tx:0, c2=mode==1?kap*tx:mode==2?kap*ty:0;
  double f1=x[i]-x[i]*x[i]*x[i]+c1,f2=y[i]-y[i]*y[i]*y[i]+c2; double a=x[i]+f1*d+p[i],b=y[i]+f2*d+q[i];
  double ta=tanh(a),tb=tanh(b); double e1=mode==1?-kap*tb:mode==2?kap*ta:0,e2=mode==1?kap*ta:mode==2?kap*tb:0;
  double xn=x[i]+.5*(f1+a-a*a*a+e1)*d+p[i], yn=y[i]+.5*(f2+b-b*b*b+e2)*d+q[i];
  if(mode==0){ double mt=tanh(.5*(x[i]+xn)),nt=tanh(.5*(y[i]+yn)); double n2=.5*kap*kap*(mt*mt+nt*nt); wc[i]+=kap*(-nt*p[i]+mt*q[i])-n2*d; wg[i]+=kap*(mt*p[i]+nt*q[i])-(n2+.5*kap*(2-mt*mt-nt*nt))*d; }
  x[i]=xn; y[i]=yn; } }
/* n paths from x0; base = number of base intervals; returns per base interval 8 normalised Legendre coefficients, 1 normalised area; states at interval ends; weights at T */
void paths(long n,int base,int nf,double kap,const float*x0,uint64_t seed,float*feat,float*st,float*w){
 int m=nf/base; double d=1.0/nf,h=1.0/base,sd=sqrt(d); double (*P)[4]=malloc(sizeof(double)*4*m);
 for(int k=0;k<m;k++){ double u=(k+.5)/m,z=2*u-1; P[k][0]=1;P[k][1]=z;P[k][2]=.5*(3*z*z-1);P[k][3]=.5*(5*z*z*z-3*z); }
 #pragma omp parallel for schedule(static)
 for(long g=0;g<n/B;g++){ uint64_t s=seed*1000003ULL+(uint64_t)g*104729ULL+17ULL; double x[B],y[B],wc[B]={0},wg[B]={0},p[B],q[B];
  for(int i=0;i<B;i++){x[i]=x0[2*(g*B+i)];y[i]=x0[2*(g*B+i)+1];}
  for(int j=0;j<base;j++){ double I[8][B],A[B],W1[B],W2[B]; memset(I,0,sizeof I); memset(A,0,sizeof A); memset(W1,0,sizeof W1); memset(W2,0,sizeof W2);
   for(int k=0;k<m;k++){ normals(&s,p); normals(&s,q); for(int i=0;i<B;i++){p[i]*=sd;q[i]*=sd;}
    for(int i=0;i<B;i++){ A[i]+=.5*(W1[i]*q[i]-W2[i]*p[i]); W1[i]+=p[i]; W2[i]+=q[i]; for(int c=0;c<4;c++){I[2*c][i]+=P[k][c]*p[i];I[2*c+1][i]+=P[k][c]*q[i];} }
    step(0,kap,d,x,y,wc,wg,p,q); }
   for(int i=0;i<B;i++){ float*o=feat+((g*B+i)*base+j)*9; for(int c=0;c<4;c++){double r=sqrt((2*c+1)/h);o[2*c]=I[2*c][i]*r;o[2*c+1]=I[2*c+1][i]*r;} o[8]=2*A[i]/h; float*t=st+((g*B+i)*base+j)*2; t[0]=x[i];t[1]=y[i]; } }
  for(int i=0;i<B;i++){w[2*(g*B+i)]=wc[i];w[2*(g*B+i)+1]=wg[i];} }
 free(P); }
/* end points only, for the target process (mode 1 or 2) or the proposal (mode 0) */
void ends(long n,int nf,int mode,double kap,const float*x0,uint64_t seed,float*xT){ double d=1.0/nf,sd=sqrt(d);
 #pragma omp parallel for schedule(static)
 for(long g=0;g<n/B;g++){ uint64_t s=seed*1000003ULL+(uint64_t)g*104729ULL+17ULL; double x[B],y[B],wc[B]={0},wg[B]={0},p[B],q[B]; for(int i=0;i<B;i++){x[i]=x0[2*(g*B+i)];y[i]=x0[2*(g*B+i)+1];}
  for(int k=0;k<nf;k++){ normals(&s,p); normals(&s,q); for(int i=0;i<B;i++){p[i]*=sd;q[i]*=sd;} step(mode,kap,d,x,y,wc,wg,p,q); }
  for(int i=0;i<B;i++){xT[2*(g*B+i)]=x[i];xT[2*(g*B+i)+1]=y[i];} } }
/* exact joint draws of 4 Legendre coefficients per channel and the area on a unit interval: Legendre series to order KM plus a Gaussian tail */
void noise(long n,int KM,uint64_t seed,float*o){ double tail=sqrt(1.0/(2*KM-1));
 #pragma omp parallel for schedule(static)
 for(long g=0;g<n/B;g++){ uint64_t s=seed*1000003ULL+(uint64_t)g*104729ULL+17ULL; double p[B],q[B],a[B],b[B],A[B]={0};
  for(int k=0;k<KM;k++){ normals(&s,p); normals(&s,q); if(k>0){double r=1/sqrt(4.0*k*k-1); for(int i=0;i<B;i++)A[i]+=(a[i]*q[i]-p[i]*b[i])*r;} if(k<4)for(int i=0;i<B;i++){o[(g*B+i)*9+2*k]=p[i];o[(g*B+i)*9+2*k+1]=q[i];} memcpy(a,p,sizeof a);memcpy(b,q,sizeof b); }
  normals(&s,p); for(int i=0;i<B;i++)o[(g*B+i)*9+8]=A[i]+tail*p[i]; } }
