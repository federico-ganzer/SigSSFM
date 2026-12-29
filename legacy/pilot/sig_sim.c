
#include "/home/claude/results/ssfm_area_test/sim.c"
/* running signature to level 3 of (t/h, W1/sqrt h, W2/sqrt h) for B paths: one straight segment (e, p, q) appended */
static inline void sigadd(double (*restrict s1)[B],double (*restrict s2)[B],double (*restrict s3)[B],double e,const double*restrict p,const double*restrict q){
 double d[3][B];for(int i=0;i<B;i++){d[0][i]=e;d[1][i]=p[i];d[2][i]=q[i];}
 for(int a=0;a<3;a++)for(int b=0;b<3;b++){double u[B];
  #pragma omp simd
  for(int i=0;i<B;i++)u[i]=s2[a*3+b][i]+(.5*s1[a][i]+d[a][i]*(1./6))*d[b][i];
  for(int c=0;c<3;c++){double*restrict t=s3[(a*3+b)*3+c];
   #pragma omp simd
   for(int i=0;i<B;i++)t[i]+=u[i]*d[c][i];}}
 for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int i=0;i<B;i++)s2[a*3+b][i]+=(s1[a][i]+.5*d[a][i])*d[b][i];
 for(int a=0;a<3;a++)for(int i=0;i<B;i++)s1[a][i]+=d[a][i];}
static inline void put(double (*s1)[B],double (*s2)[B],double (*s3)[B],int i,float*o){for(int a=0;a<3;a++)o[a]=s1[a][i];for(int a=0;a<9;a++)o[3+a]=s2[a][i];for(int a=0;a<27;a++)o[12+a]=s3[a][i];}
void paths_sig(long n,int base,int nf,double kap,const float*x0,uint64_t seed,float*out,float*st,float*w){int m=nf/base;double d=1.0/nf,h=1.0/base,sd=sqrt(d),r=1/sqrt(h);
 #pragma omp parallel for schedule(static)
 for(long g=0;g<n/B;g++){uint64_t s=seed*1000003ULL+(uint64_t)g*104729ULL+17ULL;double x[B],y[B],wc[B]={0},wg[B]={0},p[B],q[B],u[B],v[B];for(int i=0;i<B;i++){x[i]=x0[2*(g*B+i)];y[i]=x0[2*(g*B+i)+1];}
  for(int j=0;j<base;j++){double s1[3][B]={{0}},s2[9][B]={{0}},s3[27][B]={{0}};
   for(int k=0;k<m;k++){normals(&s,p);normals(&s,q);for(int i=0;i<B;i++){p[i]*=sd;q[i]*=sd;u[i]=p[i]*r;v[i]=q[i]*r;}sigadd(s1,s2,s3,1.0/m,u,v);step(0,kap,d,x,y,wc,wg,p,q);}
   for(int i=0;i<B;i++){put(s1,s2,s3,i,out+((g*B+i)*base+j)*39);float*t=st+((g*B+i)*base+j)*2;t[0]=x[i];t[1]=y[i];}}
  for(int i=0;i<B;i++){w[2*(g*B+i)]=wc[i];w[2*(g*B+i)+1]=wg[i];}}}
void noise_sig(long n,int m,uint64_t seed,float*out){double sd=1/sqrt((double)m);
 #pragma omp parallel for schedule(static)
 for(long g=0;g<n/B;g++){uint64_t s=seed*1000003ULL+(uint64_t)g*104729ULL+17ULL;double p[B],q[B],s1[3][B]={{0}},s2[9][B]={{0}},s3[27][B]={{0}};
  for(int k=0;k<m;k++){normals(&s,p);normals(&s,q);for(int i=0;i<B;i++){p[i]*=sd;q[i]*=sd;}sigadd(s1,s2,s3,1.0/m,p,q);}
  for(int i=0;i<B;i++)put(s1,s2,s3,i,out+(g*B+i)*39);}}
