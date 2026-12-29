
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
/* 0 magnet p=(damping, noise), 2 vehicle p=(speed noise, turning noise), 5 the Feynman-Kac weight of test 1 */
static inline void inc(int S,const double*p,const double*x,const double*w,double dt,double*o){
 if(S==0){double h[3]={0,0,x[2]},b[3],c[3],e[3],f[3];for(int i=0;i<3;i++)b[i]=h[i]*dt+p[1]*w[i];cr(x,b,c);cr(x,h,e);cr(x,e,f);for(int i=0;i<3;i++)o[i]=-c[i]-p[0]*dt*f[i];}
 else if(S==2){double r=dt+p[0]*w[0];o[0]=cos(x[2])*r;o[1]=sin(x[2])*r;o[2]=-(x[2]+x[1])*dt+p[1]*w[1];}
 else{double t=tanh(x[0]),u=tanh(x[1]);o[0]=(x[0]-x[0]*x[0]*x[0])*dt+w[0];o[1]=(x[1]-x[1]*x[1]*x[1])*dt+w[1];o[2]=-u*w[0]+t*w[1]-.5*(t*t+u*u)*dt;}}
static inline void heun(int S,const double*p,double*x,const double*w,double dt){double a[3],b[3],y[3];inc(S,p,x,w,dt,a);for(int i=0;i<3;i++)y[i]=x[i]+a[i];inc(S,p,y,w,dt,b);for(int i=0;i<3;i++)x[i]+=.5*(a[i]+b[i]);if(S==0){double r=1/sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);x[0]*=r;x[1]*=r;x[2]*=r;}}
/* F: per step the whole signature of (t/h, W/sqrt h) to level 3: D + D^2 + D^3 numbers, D = q+1.  G: 3 numbers of the motion driven by the noise alone */
void nestsig(int S,const double*p,int q,const double*x0,int n,int M,int k,int N,int m,double T,const double*P,const double*Pi,uint64_t seed,double*X,float*F,double*G){
 int D=q+1,nf=D+D*D+D*D*D;double dt=T/k/m,s0=sqrt(dt),rh=1/sqrt(T/k);
 #pragma omp parallel for schedule(dynamic,1)
 for(int o=0;o<n;o++){R r;sd(&r,seed*1000003ULL+o);double*I0=calloc(k*N*q,8),*dW=malloc(8*m*q),I[16];
  for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I0[(j*N+i)*q+c]+=P[i*m+l]*dW[l*q+c];}
  for(int e=0;e<M;e++){double x[3];memcpy(x,x0+3*o,24);
   for(int j=0;j<k;j++){for(int l=0;l<m*q;l++)dW[l]=s0*gs(&r);memset(I,0,sizeof I);for(int i=0;i<N;i++)for(int l=0;l<m;l++)for(int c=0;c<q;c++)I[i*q+c]+=P[i*m+l]*dW[l*q+c];
    for(int i=0;i<N*q;i++)I[i]=I0[j*N*q+i]-I[i];for(int l=0;l<m;l++)for(int i=0;i<N;i++){double z=Pi[l*N+i];for(int c=0;c<q;c++)dW[l*q+c]+=z*I[i*q+c];}
    double s1[4]={0},s2[16]={0},s3[64]={0},g[4]={0,0,0,1},th=0;
    for(int l=0;l<m;l++){const double*w=dW+l*q;heun(S,p,x,w,dt);double d[4];d[0]=1.0/m;for(int c=0;c<q;c++)d[c+1]=w[c]*rh;
     for(int a=0;a<D;a++)for(int b=0;b<D;b++){double u=s2[a*D+b]+.5*s1[a]*d[b]+d[a]*d[b]/6;for(int c=0;c<D;c++)s3[(a*D+b)*D+c]+=u*d[c];}
     for(int a=0;a<D;a++)for(int b=0;b<D;b++)s2[a*D+b]+=(s1[a]+.5*d[a])*d[b];for(int a=0;a<D;a++)s1[a]+=d[a];
     if(S==2){double t=th+.5*p[1]*w[1];g[0]+=cos(t)*p[0]*w[0];g[1]+=sin(t)*p[0]*w[0];th+=p[1]*w[1];}
     if(S==0){double v[3]={.5*p[1]*w[0],.5*p[1]*w[1],.5*p[1]*w[2]},a=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]),sn=a>1e-12?sin(a)/a:1,cs=cos(a),z[3];for(int i=0;i<3;i++)v[i]*=sn;cr(v,g,z);double g3=g[3],dtv=v[0]*g[0]+v[1]*g[1]+v[2]*g[2];for(int i=0;i<3;i++)g[i]=cs*g[i]+g3*v[i]+z[i];g[3]=cs*g3-dtv;}}
    float*f=F+(((size_t)o*M+e)*k+j)*nf;for(int a=0;a<D;a++)f[a]=s1[a];for(int a=0;a<D*D;a++)f[D+a]=s2[a];for(int a=0;a<D*D*D;a++)f[D+D*D+a]=s3[a];
    double*gg=G+(((size_t)o*M+e)*k+j)*3;for(int i=0;i<3;i++)gg[i]=g[i];}
   memcpy(X+((size_t)o*M+e)*3,x,24);}
  free(I0);free(dW);}}
