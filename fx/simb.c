#include <math.h>
#include <string.h>
#include <stdlib.h>
#define NS 64
/* 주마다 점수 순으로 사고, 날마다 손절·이탈을 본다. 행=날짜 T, 열=종목 N
 ord[w*K+i]: 그 주(끝날) 점수 순 종목 번호(-1 끝). rk[w*N+j]: 순위(0부터, 자격 없으면 30000) 
 mk[t]: 1이면 새로 살 수 있음. mo[t]: 1이면 다음 날 모두 팖 */
int sim(int T,int N,const float*O,const float*H,const float*L,const float*C,const float*CF,const float*MA,const int*last,int nw,const int*we,int K,const short*ord,const short*rk,const unsigned char*mk,const unsigned char*mo,const float*V,int a,int b,const double*p,const unsigned char*skip,double*eq,double*out,double*tr,int mt){
 int S=p[0];double ns=p[1],hard=p[2],trail=p[3],arm=p[4];int uma=p[5];double mx=p[6],fee=p[7],addat=p[8],addw=p[9],hst=p[10],cut=p[11];int volw=p[12];double soft=p[13];
 int J[NS];double q[NS],px[NS],cost[NS],got[NS],hi[NS],st[NS];int g0[NS],pend[NS],ad[NS],cu[NS],sf[NS];int n=0,nt=0,win=0;double cash=1,pk=1,mdd=0,use=0;int wi=0;while(wi<nw&&we[wi]<a)wi++;
 int buy[256],nb=0;double bw[256];double val=1;
 for(int t=a;t<b;t++){
  long r=(long)t*N;
  /* 시가: 팔기 */
  for(int i=0;i<n;i++){int j=J[i];float o=O[r+j],c=C[r+j];double y=CF[r-N+j];int dead=t>last[j];int lock=!(o>0)||(c/y-1<=-.285&&H[r+j]==L[r+j]);
   double out1=-1;
   if(dead)out1=CF[r+j];
   else if(pend[i]&&!lock)out1=o;
   else if(c==c&&!lock){ if(o<=st[i])out1=o; else if(sf[i]==1){double z=q[i]*hst;cash+=z*o*(1-fee);got[i]+=z*o*(1-fee);q[i]-=z;sf[i]=2;}
     if(out1<0&&cu[i]&1){double z=q[i]*cut;cash+=z*o*(1-fee);got[i]+=z*o*(1-fee);q[i]-=z;cu[i]+=1;}
     if(out1<0&&ad[i]==1){double w=addw*px[i]*q[i]/px[i]*o;if(w>cash)w=cash;if(w>0){double z=w/(o*(1+fee));cash-=w;cost[i]+=w;q[i]+=z;}ad[i]=2;}
   }
   if(out1>0){double v=q[i]*out1*(1-fee);cash+=v;got[i]+=v;double rr=got[i]/cost[i]-1;if(nt<mt){tr[nt*4]=j;tr[nt*4+1]=g0[i];tr[nt*4+2]=t;tr[nt*4+3]=rr;}nt++;win+=rr>0;
    n--;J[i]=J[n];q[i]=q[n];px[i]=px[n];cost[i]=cost[n];got[i]=got[n];hi[i]=hi[n];st[i]=st[n];g0[i]=g0[n];pend[i]=pend[n];ad[i]=ad[n];cu[i]=cu[n];sf[i]=sf[n];i--;}
  }
  /* 시가: 사기 */
  for(int x=0;x<nb&&n<S;x++){int j=buy[x];float o=O[r+j];if(!(o>0)||o/CF[r-N+j]-1>=.285)continue;int h=0;for(int i=0;i<n;i++)if(J[i]==j)h=1;if(h)continue;
   double w=val/S*bw[x];if(w>cash)w=cash;if(w<val/S*.3)break;
   J[n]=j;px[n]=o;q[n]=w/(o*(1+fee));cost[n]=w;got[n]=0;hi[n]=o;st[n]=o*(1-hard);g0[n]=t;pend[n]=0;ad[n]=0;cu[n]=0;sf[n]=0;cash-=w;n++;}
  nb=0;
  /* 장중 손절 */
  for(int i=0;i<n;i++){int j=J[i];float l=L[r+j],o=O[r+j],c=C[r+j];if(!(c==c)||!(o>0))continue;double y=CF[r-N+j];int lock=(c/y-1<=-.285&&H[r+j]==l);
   if(l<=st[i]){ if(lock){pend[i]=1;continue;} double z=o<st[i]?o:st[i];double v=q[i]*z*(1-fee);cash+=v;got[i]+=v;double rr=got[i]/cost[i]-1;if(nt<mt){tr[nt*4]=j;tr[nt*4+1]=g0[i];tr[nt*4+2]=t;tr[nt*4+3]=rr;}nt++;win+=rr>0;
    n--;J[i]=J[n];q[i]=q[n];px[i]=px[n];cost[i]=cost[n];got[i]=got[n];hi[i]=hi[n];st[i]=st[n];g0[i]=g0[n];pend[i]=pend[n];ad[i]=ad[n];cu[i]=cu[n];sf[i]=sf[n];i--;}
  }
  /* 종가 */
  int isw=wi<nw&&we[wi]==t;val=cash;
  for(int i=0;i<n;i++){int j=J[i];double c=CF[r+j];val+=q[i]*c;if(!(C[r+j]==C[r+j]))continue;
   if(H[r+j]>hi[i])hi[i]=H[r+j];if(trail>0&&hi[i]>=px[i]*(1+arm)){double s=hi[i]*(1-trail);if(s>st[i])st[i]=s;}
   if(uma&&c<MA[r+j])pend[i]=1;if(mx>0&&t-g0[i]+1>=mx)pend[i]=1;if(mo&&mo[t])pend[i]=1;
   if(soft>0&&sf[i]==0&&c<=px[i]*(1-soft))sf[i]=1;
   if(addw>0&&ad[i]==0&&c>=px[i]*(1+addat))ad[i]=1;
   if(cut>0){int lv=cu[i]/2;if(lv<3&&!(cu[i]&1)&&c>=px[i]*(2+lv))cu[i]+=1;}
   if(isw&&ns>0&&rk[(long)wi*N+j]>=ns)pend[i]=1;}
  if(isw){ if(mk[t]){for(int x=0;x<K&&nb<200;x++){int j=ord[(long)wi*K+x];if(j<0)break;if(skip&&skip[j])continue;int h=0;for(int i=0;i<n;i++)if(J[i]==j)h=1;if(h)continue;buy[nb]=j;bw[nb]=1;if(volw){double v=V[(long)wi*N+j];double z=.025/(v>0?v:.03);bw[nb]=z>1.5?1.5:z<.4?.4:z;}nb++;}}wi++;}
  eq[t-a]=val;eq[T+t-a]=cash/val;if(val>pk)pk=val;double d=val/pk-1;if(d<mdd)mdd=d;use+=1-cash/val;}
 for(int i=0;i<n;i++){double rr=(got[i]+q[i]*CF[(long)(b-1)*N+J[i]])/cost[i]-1;if(nt<mt){tr[nt*4]=J[i];tr[nt*4+1]=g0[i];tr[nt*4+2]=-1;tr[nt*4+3]=rr;}nt++;win+=rr>0;}
 out[0]=val;out[1]=mdd;out[2]=nt;out[3]=win;out[4]=use/(b-a);return nt<mt?nt:mt;}
