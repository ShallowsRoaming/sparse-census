// Native entry points appended to original TRW-S implementation by generate_native.py.
#include <cstdint>
#include <memory>
#include <omp.h>
static inline double penalty(int a,int b,double p1,double p2){int q=std::abs(a-b);return q==0?0:(q==1?p1:p2);}
static double energy_value(const float* c,const int16_t* pred,int h,int w,int d,double p1,double p2,int diagonal){
 double e=0;const int dx[4]={1,0,1,-1},dy[4]={0,1,1,1};
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){
  int p=y*w+x;e+=c[int64_t(p)*d+pred[p]];
  for(int k=0;k<(diagonal?4:2);k++){int yy=y+dy[k],xx=x+dx[k];if(xx>=0&&xx<w&&yy<h)e+=penalty(pred[p],pred[yy*w+xx],p1,p2);}
 }
 return e;
}
extern "C" {
void sgm_transform(const double* a,int d,double p1,double p2,double* out){
 double m=*std::min_element(a,a+d);
 for(int k=0;k<d;k++){double v=std::min(a[k],m+p2);if(k)v=std::min(v,a[k-1]+p1);if(k+1<d)v=std::min(v,a[k+1]+p1);out[k]=v-m;}
}
void build_unary(const uint64_t* left,const uint64_t* right,int words,int h,int w,int dmax,int k,float invalid,float* cost){
 int oh=h-14,ow=w-14;int64_t n=int64_t(h)*w;
 std::fill(cost,cost+int64_t(oh)*ow*dmax,invalid);
 std::vector<uint8_t> mismatch(n);std::vector<uint16_t> horizontal(n);
 for(int d=0;d<std::min(dmax,ow);d++){
  #pragma omp parallel for schedule(static)
  for(int y=0;y<h;y++){
   for(int x=0;x<w;x++){int v=0;if(x>=d)for(int j=0;j<words;j++)v+=__builtin_popcountll(left[j*n+int64_t(y)*w+x]^right[j*n+int64_t(y)*w+x-d]);mismatch[int64_t(y)*w+x]=v;}
   int rolling=0;for(int x=0;x<std::min(w,4);x++)rolling+=mismatch[int64_t(y)*w+x];
   for(int x=0;x<w;x++){if(x+4<w)rolling+=mismatch[int64_t(y)*w+x+4];if(x-5>=0)rolling-=mismatch[int64_t(y)*w+x-5];horizontal[int64_t(y)*w+x]=rolling;}
  }
  #pragma omp parallel for schedule(static)
  for(int x=d+7;x<w-7;x++){
   int rolling=0;for(int y=0;y<std::min(h,4);y++)rolling+=horizontal[int64_t(y)*w+x];
   for(int y=0;y<h;y++){if(y+4<h)rolling+=horizontal[int64_t(y+4)*w+x];if(y-5>=0)rolling-=horizontal[int64_t(y-5)*w+x];if(y>=7 && y<h-7)cost[(int64_t(y-7)*ow+x-7)*dmax+d]=float(rolling)/float(81*k);}
  }
 }
}
int solve_sgm(const float* cost,int h,int w,int d,double p1,double p2,int diagonal,int16_t* pred,double* info){
 if(h<1||w<1||d<1||p1<0||p2<p1)return -1;
 int64_t n=int64_t(h)*w;std::vector<double> sum(n*d,0.0);
 const int dx[8]={1,-1,0,0,1,-1,-1,1},dy[8]={0,0,1,-1,1,-1,1,-1};
 for(int r=0;r<(diagonal?8:4);r++){
  // One path per boundary point with predecessor outside the graph.
  std::vector<int> starts;
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){int px=x-dx[r],py=y-dy[r];if(px<0||px>=w||py<0||py>=h)starts.push_back(y*w+x);}
  #pragma omp parallel for schedule(dynamic,1)
  for(int j=0;j<int(starts.size());j++){
   std::vector<double> prev(d),cur(d),v(d);int p=starts[j],y=p/w,x=p%w;bool first=true;
   while(x>=0&&x<w&&y>=0&&y<h){p=y*w+x;auto c=cost+int64_t(p)*d;auto s=sum.data()+int64_t(p)*d;
    if(first){for(int z=0;z<d;z++)cur[z]=c[z];first=false;}
    else{sgm_transform(prev.data(),d,p1,p2,v.data());for(int z=0;z<d;z++)cur[z]=double(c[z])+v[z];}
    for(int z=0;z<d;z++)s[z]+=cur[z];prev.swap(cur);x+=dx[r];y+=dy[r];
   }
  }
  fprintf(stdout,"SGM_DIRECTION_COMPLETE %d/%d\n",r+1,diagonal?8:4);fflush(stdout);
 }
 for(int64_t p=0;p<n;p++)pred[p]=std::min_element(sum.data()+p*d,sum.data()+(p+1)*d)-(sum.data()+p*d);
 info[0]=energy_value(cost,pred,h,w,d,p1,p2,diagonal);return 0;
}
int solve_trws(const float* cost,int h,int w,int d,double p1,double p2,int diagonal,int maxiter,double eps,int16_t* pred,double* info){
 try{
  if(h<1||w<1||d<1||p1<0||p2<p1||maxiter<1)return -1;
  typedef MRFEnergy<TypeSGMPenalty> M;std::unique_ptr<M> m(new M(TypeSGMPenalty::GlobalSize(d)));
  int64_t n=int64_t(h)*w;std::vector<M::NodeId> nodes(n);std::vector<double> v(d);
  for(int64_t p=0;p<n;p++){for(int z=0;z<d;z++)v[z]=cost[p*d+z];nodes[p]=m->AddNode(TypeSGMPenalty::LocalSize(),TypeSGMPenalty::NodeData(v.data()));}
  const int dx[4]={1,0,1,-1},dy[4]={0,1,1,1};
  for(int y=0;y<h;y++)for(int x=0;x<w;x++)for(int k=0;k<(diagonal?4:2);k++){int xx=x+dx[k],yy=y+dy[k];if(xx>=0&&xx<w&&yy<h)m->AddEdge(nodes[y*w+x],nodes[yy*w+xx],TypeSGMPenalty::EdgeData(p1,p2));}
  fprintf(stdout,"TRWS_GRAPH_READY nodes=%lld labels=%d maxiter=%d\n",(long long)n,d,maxiter);fflush(stdout);
  M::Options opt;opt.m_iterMax=maxiter;opt.m_eps=eps;opt.m_printMinIter=1;opt.m_printIter=1;
  double lb,en;int iterations=m->Minimize_TRW_S(opt,lb,en);
  for(int64_t p=0;p<n;p++)pred[p]=m->GetSolution(nodes[p]);
  info[0]=en;info[1]=lb;info[2]=iterations;info[3]=energy_value(cost,pred,h,w,d,p1,p2,diagonal);
  return 0;
 }catch(const std::exception& e){fprintf(stderr,"TRWS_ERROR %s\n",e.what());fflush(stderr);return -2;}
}
double evaluate_energy(const float* cost,const int16_t* pred,int h,int w,int d,double p1,double p2,int diagonal){return energy_value(cost,pred,h,w,d,p1,p2,diagonal);}
}
