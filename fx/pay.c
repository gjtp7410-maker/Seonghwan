#include <math.h>
#include <string.h>
/* 종목×날짜 배열(T*N, 행=날짜). 주마다 산다고 보고 거래 하나의 결과를 잰다 */
void pay(int T,int N,const float*o,const float*h,const float*l,const float*c,const float*cf,const float*ma,const int*last,int n,const int*wi,const int*ki,const double*p,float*r,int*dd){
 double hard=p[0],trail=p[1],arm=p[2],uma=p[3],mx=p[4],fee=p[5];
 for(int q=0;q<n;q++){int j=ki[q],g=wi[q]+1;r[q]=NAN;dd[q]=0;if(g>=T)continue;double px=o[(long)g*N+j];
  if(!(px>0))continue;double pc=cf[(long)(g-1)*N+j];if(px/pc-1>=.285)continue;
  double st=px*(1-hard),hi=px,out=-1;int pend=0,t;
  for(t=g;t<T;t++){long i=(long)t*N+j;double C=c[i];if(!(C==C)){if(t>last[j]){out=cf[i];break;}continue;}
   double O=o[i],H=h[i],L=l[i];double y=t>g?cf[i-N]:pc;int lock=(C/y-1<=-.285&&H==L)||!(O>0);
   if(pend&&!lock){out=O;break;}
   if(!lock&&!pend){if(t>g&&O<=st){out=O;break;}if(L<=st){out=st;break;}} else if(L<=st)pend=1;
   if(H>hi)hi=H;if(trail>0&&hi>=px*(1+arm)){double s=hi*(1-trail);if(s>st)st=s;}
   if(uma&&C<ma[i])pend=1;if(t-g+1>=mx)pend=1;if(t>=last[j]&&last[j]<T-1){out=C;break;}}
  if(t>=T){dd[q]=-(T-g);r[q]=cf[(long)(T-1)*N+j]/px*(1-fee)/(1+fee)-1;continue;}
  dd[q]=t-g+1;r[q]=out/px*(1-fee)/(1+fee)-1;}}
