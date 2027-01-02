#include <string.h>
#include <math.h>
typedef unsigned long long U;
typedef struct{int j,t,add,cut,half,xh,dead;double q,q0,paid,got,avg,p0,w;}Pos;
typedef struct{int p;int typ;double v;}Od; /* typ 1 sell 2 buy */
/* pr: hard,soft,halfstop,use120,addon,cuts,gateX,actX,cost,kS,kX */
int sim(int T,int N,const float*O,const float*C,const double*M,const U*B,const int*es,const int*ej,int a,int b,U mS,U mX,const double*pr,double*eq,double*out,double*tr){
 double hard=pr[0],soft=pr[1],hs=pr[2],u120=pr[3],addon=pr[4],cuts=pr[5],gX=pr[6],aX=pr[7],cost=pr[8];int kS=(int)pr[9],kX=(int)pr[10],SL=5;
 static __thread Pos P[4096];int np=0,L[16],nl=0;static __thread Od od[256],nx[256];int no=0,nn;double cash=1.,pk=1.,mdd=0.,e=1.;int nt=0,win=0;
 for(int t=a;t<b;t++){
  nn=0;
  for(int i=0;i<no;i++){Pos*p=&P[od[i].p];if(p->dead)continue;double o=O[(long)t*N+p->j];if(!(o>0)){nx[nn++]=od[i];continue;}
   if(od[i].typ==1){double q=od[i].v>=.999?p->q:p->q0*od[i].v;if(q>p->q)q=p->q;cash+=q*o*(1-cost);p->got+=q*o*(1-cost);p->q-=q;
     if(p->q<=1e-12){p->dead=1;double r=p->got/p->paid-1;if(tr&&nt<3000){tr[nt*4]=p->j;tr[nt*4+1]=p->t;tr[nt*4+2]=t;tr[nt*4+3]=r;}nt++;win+=r>0;for(int k=0;k<nl;k++)if(L[k]==od[i].p){for(int z=k;z<nl-1;z++)L[z]=L[z+1];nl--;break;}}
   }else{double m=cash<od[i].v?cash:od[i].v;if(m>1e-6){double q=m*(1-cost)/o;cash-=m;p->paid+=m;p->q+=q;p->q0+=q;p->avg=p->paid/p->q0;}}}
  memcpy(od,nx,nn*sizeof(Od));no=nn;
  double E=cash;for(int k=0;k<nl;k++)E+=P[L[k]].q*C[(long)(t-1)*N+P[L[k]].j];
  for(int i=es[t-1];i<es[t];i++){int j=ej[i];if(nl>=SL)break;int h=0;for(int k=0;k<nl;k++)h|=P[L[k]].j==j;if(h)continue;double o=O[(long)t*N+j];if(!(o>0)||o/C[(long)(t-1)*N+j]>1.29)continue;
   double w=E/SL,m=cash<w?cash:w;if(m<E*.02)continue;if(np>=4095)break;Pos*p=&P[np];memset(p,0,sizeof(Pos));p->j=j;p->t=t;p->q=p->q0=m*(1-cost)/o;cash-=m;p->paid=m;p->avg=o;p->p0=o;p->w=w;L[nl++]=np++;}
  for(int k=0;k<nl;k++){int id=L[k];Pos*p=&P[id];int full=0;for(int i=0;i<no;i++)full|=od[i].p==id&&od[i].typ==1&&od[i].v>=.999;if(full)continue;
   double c=C[(long)t*N+p->j],g=c/p->avg-1,m=M[(long)t*N+p->j];U x=B[(long)t*N+p->j];int ex=0;
   if(hard>0&&g<=-hard)ex=1;if(kS&&g<=-soft&&__builtin_popcountll(x&mS)>=kS)ex=1;if(u120&&c<m&&m>0)ex=1;
   int xs=kX&&g>=gX&&__builtin_popcountll(x&mX)>=kX;if(xs&&aX>.999)ex=1;
   if(ex){int z=0;for(int i=0;i<no;i++)if(od[i].p!=id)od[z++]=od[i];no=z;od[no++]=(Od){id,1,1.};continue;}
   if(no>240)continue;
   if(xs&&!p->xh){p->xh=1;od[no++]=(Od){id,1,aX};}
   if(hs>0&&!p->half&&g<=-soft){p->half=1;od[no++]=(Od){id,1,hs};}
   if(cuts)for(int i=0;i<3;i++)if(!(p->cut>>i&1)&&g>=i+1){p->cut|=1<<i;od[no++]=(Od){id,1,.25};}
   if(addon&&!p->add&&c/p->p0-1>=.2){od[no++]=(Od){id,2,p->w*.5};p->add=1;}}
  e=cash;for(int k=0;k<nl;k++)e+=P[L[k]].q*C[(long)t*N+P[L[k]].j];if(eq){eq[t]=e;eq[T+t]=cash/e;}if(e>pk)pk=e;if(e/pk-1<mdd)mdd=e/pk-1;}
 for(int k=0;k<nl;k++){Pos*p=&P[L[k]];double r=(p->got+p->q*C[(long)(b-1)*N+p->j])/p->paid-1;if(tr&&nt<3000){tr[nt*4]=p->j;tr[nt*4+1]=p->t;tr[nt*4+2]=b-1;tr[nt*4+3]=r;}nt++;win+=r>0;}
 out[0]=e;out[1]=mdd;out[2]=win;return nt;}
