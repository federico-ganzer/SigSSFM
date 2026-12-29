
/* Many fine paths that share the same first N Legendre coefficients (exact Gaussian conditioning), one step of length h from x0.
   Returns for every inner path: curl weight, gradient weight, normalised area, end point.                                    */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static inline uint64_t nx(uint64_t*s){uint64_t z=(*s+=0x9E3779B97F4A7C15ULL);z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);}
#define B 16
static inline void normals(uint64_t*s,double*restrict z){ double u[B],v[B]; for(int i=0;i<B/2;i++){uint64_t r=nx(s),q=nx(s); u[i]=((r>>11)+1)*1.1102230246251565e-16; v[i]=(q>>11)*1.1102230246251565e-16*6.283185307179586;}
 for(int i=0;i<B/2;i++){double a=sqrt(-2*log(u[i])); z[i]=a*cos(v[i]); z[i+B/2]=a*sin(v[i]);} }
void cond(long n,long M,int m,int N,double h,double kap,const float*x0,const float*zg,uint64_t seed,float*out){
 double d=h/m,sd=sqrt(d); double (*P)[4]=malloc(sizeof(double)*4*m);
 for(int k=0;k<m;k++){ double u=(k+.5)/m,z=2*u-1; P[k][0]=1;P[k][1]=z;P[k][2]=.5*(3*z*z-1);P[k][3]=.5*(5*z*z*z-3*z); }
 #pragma omp parallel for schedule(dynamic,4)
 for(long o=0;o<n;o++){ uint64_t s=seed*1000003ULL+(uint64_t)o*104729ULL+17ULL; double (*dw)[2][B]=malloc(sizeof(double)*2*B*m);
  for(long g=0;g<M/B;g++){ double I[4][2][B]; memset(I,0,sizeof I);
   for(int k=0;k<m;k++)for(int c=0;c<2;c++){ normals(&s,dw[k][c]); for(int i=0;i<B;i++)dw[k][c][i]*=sd; for(int q=0;q<N;q++)for(int i=0;i<B;i++)I[q][c][i]+=P[k][q]*dw[k][c][i]; }
   for(int q=0;q<N;q++)for(int c=0;c<2;c++){ double t=zg[o*9+2*q+c]*sqrt(h/(2*q+1)); for(int i=0;i<B;i++)I[q][c][i]=(t-I[q][c][i])*(2*q+1)/m; }
   double x[B],y[B],wc[B]={0},wg[B]={0},A[B]={0},W1[B]={0},W2[B]={0}; for(int i=0;i<B;i++){x[i]=x0[2*o];y[i]=x0[2*o+1];}
   for(int k=0;k<m;k++){ double*p=dw[k][0],*q=dw[k][1]; for(int r=0;r<N;r++)for(int i=0;i<B;i++){p[i]+=P[k][r]*I[r][0][i];q[i]+=P[k][r]*I[r][1][i];}
    #pragma omp simd
    for(int i=0;i<B;i++){ A[i]+=.5*(W1[i]*q[i]-W2[i]*p[i]);W1[i]+=p[i];W2[i]+=q[i]; double f1=x[i]-x[i]*x[i]*x[i],f2=y[i]-y[i]*y[i]*y[i],a=x[i]+f1*d+p[i],b=y[i]+f2*d+q[i];
     double xn=x[i]+.5*(f1+a-a*a*a)*d+p[i],yn=y[i]+.5*(f2+b-b*b*b)*d+q[i],mt=tanh(.5*(x[i]+xn)),nt=tanh(.5*(y[i]+yn)),n2=.5*kap*kap*(mt*mt+nt*nt);
     wc[i]+=kap*(-nt*p[i]+mt*q[i])-n2*d; wg[i]+=kap*(mt*p[i]+nt*q[i])-(n2+.5*kap*(2-mt*mt-nt*nt))*d; x[i]=xn;y[i]=yn; } }
   for(int i=0;i<B;i++){ float*r=out+(o*M+g*B+i)*5; r[0]=wc[i];r[1]=wg[i];r[2]=2*A[i]/h;r[3]=x[i];r[4]=y[i]; } }
  free(dw); } free(P); }
