#include <cstdint>
#include <algorithm>
#include <vector>
#include <omp.h>
static constexpr int M=136,D=256;
extern "C" {
void pair_scores(const int8_t* z,const int16_t* cur,const uint8_t* group,int64_t n,const uint8_t* used,int threshold,int den,int64_t* out){
 int nt=omp_get_max_threads();std::vector<int64_t> tmp(nt*9*M,0);
 #pragma omp parallel
 {
 auto sums=tmp.data()+omp_get_thread_num()*9*M;
 #pragma omp for schedule(static)
 for(int64_t p=0;p<n;p++){
  auto dst=sums+group[p]*M;int base=cur[p];auto zz=z+p*M;
  #pragma omp simd
  for(int e=0;e<M;e++)if(!used[e])dst[e]+=std::max(0,threshold-den*(base+int(zz[e])));
 }
 }
 std::fill(out,out+9*M,0);
 for(int t=0;t<nt;t++)for(int j=0;j<9*M;j++)out[j]+=tmp[t*9*M+j];
}
void full_scores(const uint8_t* costs,const int16_t* cur,const uint8_t* errors,const int16_t* maxd,int64_t n,const uint8_t* used,int threshold,int den,int mode,int64_t* out){
 int nt=omp_get_max_threads();std::vector<int64_t> tmp(nt*M,0);
 #pragma omp parallel
 {
 auto sums=tmp.data()+omp_get_thread_num()*M;
 #pragma omp for schedule(static)
 for(int64_t p=0;p<n;p++){
  auto base=cur+p*D;auto err=errors+p*D;int hi=maxd[p];
  for(int e=0;e<M;e++)if(!used[e]){
   auto c=costs+(p*M+e)*D;
   if(mode==0){
    int key=2147483647;
    #pragma omp simd reduction(min:key)
    for(int d=0;d<=hi;d++)key=std::min(key,(int(base[d])+int(c[d]))*D+d);
    sums[e]+=err[key%D];
   }else{
    int good=32767,bad=32767;
    #pragma omp simd reduction(min:good,bad)
    for(int d=0;d<=hi;d++){
     int v=int(base[d])+int(c[d]);if(err[d])bad=std::min(bad,v);else good=std::min(good,v);
    }
    if(bad!=32767)sums[e]+=std::max(0,threshold-den*(bad-good));
   }
  }
 }
 }
 std::fill(out,out+M,0);for(int t=0;t<nt;t++)for(int e=0;e<M;e++)out[e]+=tmp[t*M+e];
}
void update_full(const uint8_t* costs,int16_t* cur,int64_t n,int edge){
 #pragma omp parallel for schedule(static)
 for(int64_t p=0;p<n;p++){
  auto c=costs+(p*M+edge)*D;auto dst=cur+p*D;
  #pragma omp simd
  for(int d=0;d<D;d++)dst[d]+=c[d];
 }
}
void selected_metrics(const int16_t* cur,const uint8_t* errors,const int16_t* maxd,int64_t n,int threshold,int den,int64_t* out){
 int64_t mistakes=0,hinge=0,ties=0;
 #pragma omp parallel for reduction(+:mistakes,hinge,ties) schedule(static)
 for(int64_t p=0;p<n;p++){
  auto base=cur+p*D;auto err=errors+p*D;int key=2147483647,good=32767,bad=32767;
  for(int d=0;d<=maxd[p];d++){
   int v=base[d];key=std::min(key,v*D+d);if(err[d])bad=std::min(bad,v);else good=std::min(good,v);
  }
  mistakes+=err[key%D];if(bad!=32767){hinge+=std::max(0,threshold-den*(bad-good));ties+=bad==good;}
 }
 out[0]=mistakes;out[1]=hinge;out[2]=ties;
}
void kitti_errors(const float* gt,int64_t n,uint8_t* out){
 #pragma omp parallel for schedule(static)
 for(int64_t p=0;p<n;p++)for(int d=0;d<D;d++){
  float estimate=d?float(d):1.0f/256.0f;float err=__builtin_fabsf(gt[p]-estimate);
  out[p*D+d]=err>3.0 && (err/__builtin_fabsf(gt[p]))>0.05;
 }
}
void wta_packed(const uint64_t* left,const uint64_t* right,int words,int h,int w,int dmax,int16_t* pred){
 int64_t n=int64_t(h)*w;std::vector<uint8_t> mismatch(n);std::vector<uint16_t> horizontal(n);std::vector<int16_t> best(n,32767);
 std::fill(pred,pred+n,-1);
 for(int d=0;d<std::min(dmax,w-7);d++){
  #pragma omp parallel for schedule(static)
  for(int y=0;y<h;y++){
   for(int x=0;x<w;x++){
    int sum=0;if(x>=d)for(int j=0;j<words;j++)sum+=__builtin_popcountll(left[j*n+int64_t(y)*w+x]^right[j*n+int64_t(y)*w+x-d]);
    mismatch[int64_t(y)*w+x]=sum;
   }
   int rolling=0;for(int x=0;x<std::min(w,4);x++)rolling+=mismatch[int64_t(y)*w+x];
   for(int x=0;x<w;x++){
    if(x+4<w)rolling+=mismatch[int64_t(y)*w+x+4];if(x-5>=0)rolling-=mismatch[int64_t(y)*w+x-5];horizontal[int64_t(y)*w+x]=rolling;
   }
  }
  #pragma omp parallel for schedule(static)
  for(int x=d+7;x<w-7;x++){
   int rolling=0;for(int y=0;y<std::min(h,4);y++)rolling+=horizontal[int64_t(y)*w+x];
   for(int y=0;y<h;y++){
    if(y+4<h)rolling+=horizontal[int64_t(y+4)*w+x];if(y-5>=0)rolling-=horizontal[int64_t(y-5)*w+x];
    auto idx=int64_t(y)*w+x;if(y>=7 && y<h-7 && rolling<best[idx]){best[idx]=rolling;pred[idx]=d;}
   }
  }
 }
}
}
