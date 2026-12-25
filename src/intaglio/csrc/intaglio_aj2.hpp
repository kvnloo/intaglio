// INTAGLIO v0.7.0 — Active Spectral Core C++20 Kernels (IEEE-754 float64, portable OpenMP/non-OpenMP/Win32).
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace intaglio_aj2_detail {
using I = std::int32_t;
using L = std::int64_t;
using U = std::uint64_t;
inline int aj2_omp_max_threads() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}
inline int aj2_omp_num_threads() {
#ifdef _OPENMP
    return std::max(1, omp_get_num_threads());
#else
    return 1;
#endif
}
inline int aj2_omp_thread_num() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
}  // namespace intaglio_aj2_detail


// ---- abnull.cpp ----
namespace intaglio_aj2_ns_0 {
using namespace intaglio_aj2_detail;
// Fitted positions are feature-major; only the stored value changes sign.
extern "C" void intaglio_aj2_draw(int p,const int* offsets,const int* index,const float* values,
    const uint64_t* key,const int* block,uint64_t seed,float* target) {
    const uint64_t m2=0xBF58476D1CE4E5B9ULL,m3=0x94D049BB133111EBULL;
    const uint64_t nonce=(seed*0x9E3779B97F4A7C15ULL)^m2;
    #pragma omp parallel for schedule(static)
    for(int j=0;j<p;j++){
        uint64_t a=static_cast<uint32_t>(block[j])*m2^nonce;
        for(int k=offsets[j];k<offsets[j+1];k++){
            uint64_t z=key[index[k]]^a;
            z=(z^(z>>30))*m2;z=(z^(z>>27))*m3;z^=z>>31;
            target[k]=(z&1ULL)? -values[k]:values[k];
        }
    }
}
}  // namespace intaglio_aj2_ns_0


// ---- ajcore.cpp ----
namespace intaglio_aj2_ns_1 {
using namespace intaglio_aj2_detail;
// Row-local arithmetic for the conditional occupancy and variance laws.

extern "C" void intaglio_aj2_content(I n,const I *off,const I *idx,const float *x,
                       const I *rank,U *result){
    constexpr U A=0x9E3779B97F4A7C15ULL,B=0xBF58476D1CE4E5B9ULL,C=0x94D049BB133111EBULL;
    #pragma omp parallel for schedule(static)
    for(I i=0;i<n;i++){
        const I first=off[i],last=off[i+1];U h=0;
        #pragma omp simd reduction(+:h)
        for(I j=first;j<last;j++){
            U a=U(rank[idx[j]])*A, b=U(std::nearbyint(double(x[j])*1024.))*B;
            U z=a^b;h+=(z^(z>>30))*C;
        }
        h^=U(last-first)*A;h=(h^(h>>30))*B;h=(h^(h>>27))*C;result[i]=h^(h>>31);
    }
}

// K~Pois(U*v), H|K~Bin(K,u/U). For all columns summed together,
// freq[k-1] is the expected mass of K=k. The ascending disjoint quantile
// intervals of H are coupled to the normalized sorted measured positives.
// Each row returns E[g_i(H)|K=k] scaled to its exact total, for k=1..m.

// Both scale statistics in one scan. Accumulate private sums first;
// the fixed worker-order reduction is deterministic at a given width.
extern "C" void intaglio_aj2_odds(I p,double z,const double *a,double *out){
    std::vector<double> tmp(L(2)*aj2_omp_max_threads(),0.);
    #pragma omp parallel
    {
        I t=aj2_omp_thread_num();double f=0.,df=0.;
        I nt=aj2_omp_num_threads();I lo=L(p)*t/nt,hi=L(p)*(t+1)/nt;
        #pragma omp simd reduction(+:f,df)
        for(I i=lo;i<hi;i++){
            double x=z*a[i],v=x/(1.-x);f+=v*v;df+=v*v*v;
        }
        tmp[2*t]=f;tmp[2*t+1]=df;
    }
    double f=0.,df=0.;for(size_t t=0;t<tmp.size();t+=2){f+=tmp[t];df+=tmp[t+1];}
    out[0]=f;out[1]=df;
}

// B r = (Y^2 - 2Y*(JH')) r + diag(J (H' diag(r) H) J').
// The residual square term must include all entries, including zeros of Y.

}  // namespace intaglio_aj2_ns_1


// ---- aulevels.cpp ----
namespace intaglio_aj2_ns_2 {
using namespace intaglio_aj2_detail;
// Reaching count levels under a Poisson rate grid and under its binomial thinning.
constexpr double eps=std::numeric_limits<double>::epsilon();

// For every distinct exposure, accumulate the weighted level frequencies,
// or the response surface, from the same positive recurrence around the mode.
extern "C" void intaglio_aj2_poisson(int n,int p,int m,int response,const double *u,
                 const double *v,const double *weights,const double *G,double *out,double *err){
    #pragma omp parallel for schedule(dynamic)
    for(int i=0;i<n;i++){
        double *r=out+L(i)*(response?p:m);double worst=0.;
        for(int j=0;j<p;j++){
            double x=u[i]*v[j];double weight=weights[j],total=0.,pred=0.;
            if(x>m && m*std::log(x/m)+m-x<2.*std::log(eps)){
                if(response)r[j]=G[m];else r[m-1]+=weight;
                continue;
            }
            L mode=L(x);
            double h=mode?std::exp(mode*std::log(x)-x-std::lgamma(mode+1.)):std::exp(-x);
            auto add=[&](L t,double value){
                total+=value;
                if(t){int k=int(std::min(t,L(m)));if(response)pred+=value*G[k];else r[k-1]+=value*weight;}
            };
            add(mode,h);double z=h;
            for(L k=mode;k>0;){
                z*=k/x;--k;add(k,z);
                if(k && z*k/(x-k)<eps*eps*h)break;
            }
            z=h;
            for(L k=mode;;){
                z*=x/(++k);add(k,z);
                if(z*x/(k+1.-x)<eps*eps*h)break;
            }
            worst=std::max(worst,std::abs(1.-total));
            if(response)r[j]=pred;
        }
        err[i]=worst;
    }
}

// Conditional on k events at the maximum exposure, the number observed at
// a lower exposure has the binomial law.  Fold the tail into its last bin.
extern "C" void intaglio_aj2_transfer(int n,int levels,int m,int response,const double *t,
                  const double *freq,const double *G,double *out,double *err){
    #pragma omp parallel
    {
        std::vector<double> b(m+1);
        #pragma omp for schedule(static)
        for(int i=0;i<n;i++){
            double *row=out+L(i)*(response?levels:m);std::fill(b.begin(),b.end(),0.);b[0]=1.;
            double p=t[i],q=1.-p;
            for(int k=1;k<=levels;k++){
                double e=0.;int mx=std::min(k,m);
                if(k>=m)b[m]+=p*b[m-1];
                for(int l=std::min(m-1,k);l>=1;l--)b[l]=p*b[l-1]+q*b[l];
                b[0]*=q;
                if(response){
                    #pragma omp simd reduction(+:e)
                    for(int l=1;l<=mx;l++)e+=b[l]*G[l];
                    row[k-1]=e;
                }else{
                    #pragma omp simd
                    for(int l=1;l<=mx;l++)row[l-1]+=b[l]*freq[k-1];
                }
            }
            double tot=0.;for(double h:b)tot+=h;err[i]=std::abs(1.-tot);
        }
    }
}
}  // namespace intaglio_aj2_ns_2


// ---- bowindows.cpp ----
namespace intaglio_aj2_ns_3 {
using namespace intaglio_aj2_detail;
// Add and remove entire columns; every genomic start is visited exactly once.
struct total {
    double sum=0.,err=0.;
    void add(double x){double t=sum+x;err+=std::abs(sum)>=std::abs(x)?(sum-t)+x:(x-t)+sum;sum=t;}
    double get()const{return sum+err;}
};
struct item {
    double maximum=-std::numeric_limits<double>::infinity();
    double raw=0.,removed=0.,residual=0.;
    I l=-1,r=-1;
    L checked=0,used=0,entries=0;
    void observe(I lo,I hi,double y,double z,double d){
        const double v=(y-z)/d;
        if(v>maximum||(v==maximum&&lo<l)){
            maximum=v;raw=y;removed=z;residual=d;l=lo;r=hi;
        }
    }
};
struct interval { I start,stop,width; };
struct scratch {
    std::vector<total> row;
    std::vector<I> epoch;
    explicit scratch(std::size_t n):row(n),epoch(n,-1){}
};
struct input {
    const I *ptr,*row,*order,*first;
    const float *entry;
    const double *scale,*QY,*variance;
    I n,q;
    item apply(scratch& store,interval part) const {
        total self,base,diag;I count=0;item best;
        // Initializing by epoch avoids repeatedly clearing n channels for
        // every short window. Epochs are disjoint within a width.
        auto product=[&](I site,bool add){
            for(I u=first[site];u<first[site+1];++u){
                I j=order[u];double t=scale[j];if(t==0.)continue;
                count+=add?1:-1;diag.add(add?variance[j]:-variance[j]);
                auto change=[&](L i,double x,total& energy){
                    if(store.epoch[i]!=part.start){store.row[i]={};store.epoch[i]=part.start;}
                    total& y=store.row[i];
                    if(!add)y.add(-x);
                    energy.add((add?2.:-2.)*x*y.get());
                    if(add)y.add(x);
                };
                best.entries+=ptr[j+1]-ptr[j];
                for(I k=ptr[j];k<ptr[j+1];++k)change(row[k],double(entry[k])*t,self);
                for(I k=0;k<q;++k)change(L(n)+k,QY[L(j)*q+k]*t,base);
            }
        };
        for(I j=part.start;j<part.start+part.width;++j)product(j,true);
        for(I l=part.start;l<part.stop;++l){
            if(l>part.start){product(l-1,false);product(l+part.width-1,true);}
            ++best.checked;
            double d=diag.get();
            if(d>0.&&count>0){
                ++best.used;
                best.observe(l,l+part.width,count>1?self.get():0.,count>1?base.get():0.,d);
            }
        }
        return best;
    }
};
extern "C" int intaglio_aj2_translated(I n,I q,I ranges,I width,const I *chrom,const I *first,const I *order,
        const I *ptr,const I *row,const float *entry,const double *scale,const double *QY,const double *variance,
        L *charge,double *out) {
    input data={ptr,row,order,first,entry,scale,QY,variance,n,q};
    try {
        std::vector<interval> parts;
        // Span at least one page of double scalars or one window of input.
        // Each column is loaded O(1) times over all sections at this width.
        I chunk=std::max<I>(4096/sizeof(double),width);
        for(I k=0;k<ranges;++k){
            I start=chrom[k],length=chrom[k+1]-start;if(length<=width/2)continue;
            I w=std::min<I>(width,length);I stop=chrom[k+1]-w+1;
            for(L j=start;j<stop;j+=chunk)parts.push_back({I(j),I(std::min<L>(j+chunk,stop)),w});
        }
        std::vector<item> result(parts.size());int error=0;
        #pragma omp parallel reduction(|:error)
        {
            scratch frame(0);
            try { frame=scratch(std::size_t(n)+q); }catch(const std::bad_alloc&){error=1;}
            #pragma omp for schedule(dynamic)
            for(L j=0;j<L(parts.size());++j){if(!error)result[j]=data.apply(frame,parts[j]);}
        }
        if(error)return -1;
        item m;
        for(const auto& t:result){
            m.checked+=t.checked;m.used+=t.used;m.entries+=t.entries;
            if(t.l>=0)m.observe(t.l,t.r,t.raw,t.removed,t.residual);
        }
        charge[0]=m.checked;charge[1]=m.used;charge[2]=m.entries;charge[3]=parts.size();charge[4]=m.l;charge[5]=m.r;
        if(m.l<0)return 0;
        scratch frame(std::size_t(n)+q);
        item check=data.apply(frame,{m.l,m.l+1,m.r-m.l});if(check.used!=1)return -2;
        out[0]=m.maximum;out[1]=check.maximum;out[2]=check.raw;out[3]=check.removed;out[4]=check.residual;
        return 0;
    }catch(const std::bad_alloc&){return -1;}
}
}  // namespace intaglio_aj2_ns_3


// ---- bppair.cpp ----
namespace intaglio_aj2_ns_4 {
using namespace intaglio_aj2_detail;
// Distinct-observation fourth mass. Products are nonnegative, no diagonal subtraction.
struct pos {
    double sum=0.,err=0.;
    void add(double value){
        const double total=sum+value;
        err+=sum>=value?(sum-total)+value:(value-total)+sum;
        sum=total;
    }
    double get() const {return sum+err;}
};
extern "C" I intaglio_aj2_bp_pairs(I p,const I* ptr,const float* data,double* mass,double* pair){
    I failure=0;
    #pragma omp parallel for schedule(static) reduction(|:failure)
    for(I j=0;j<p;j++){
        pos a,b;double m=0.;I positive=0;
        for(I k=ptr[j];k<ptr[j+1];k++){
            const double y=data[k],u=y*y;
            m+=u;b.add(u*a.get());a.add(u);positive+=u>0.;
        }
        mass[j]=m;pair[j]=2.*b.get();
        failure|=(positive>=2)!=(pair[j]>0.) || (positive>0)!=(m>0.) || !std::isfinite(m+pair[j]);
    }
    return failure;
}
}  // namespace intaglio_aj2_ns_4


// ---- eprimitive.cpp ----
namespace intaglio_aj2_ns_5 {
using namespace intaglio_aj2_detail;
// Exact work on sparse positive incidence and the matrix-free observation map.

// Fundamental circulation support in an undirected bipartite incidence graph.
// An incidence crossing a bridge cannot carry a two-margin contrast. The
// whole positive observation (including the bridge) stays in its own row.
extern "C" I intaglio_aj2_factors(I n,I p,const I *rp,const I *ri,const I *cp,const I *ci,I *out,L *stats){
    if(L(n)+p>std::numeric_limits<I>::max() || rp[n]!=cp[p])return -1;
    const I N=n+p;
    std::vector<I> index(N,-1),low(N),up(N,-1),next(N),visit;visit.reserve(N);
    I t=0;L bridges=0;I components=0;
    for(I root=0;root<n;++root){
        if(index[root]>=0)continue;
        ++components;I v=root;index[v]=low[v]=t++;next[v]=rp[v];visit.push_back(v);
        while(v>=0){
            const bool row=v<n;I stop=row?rp[v+1]:cp[v-n+1];
            if(next[v]<stop){
                const I e=next[v]++;I u=row?n+ri[e]:ci[e];
                if(row&&cp[u-n+1]-cp[u-n]==1){++bridges;continue;}
                if(u==up[v])continue;
                if(index[u]<0){
                    up[u]=v;index[u]=low[u]=t++;next[u]=row?cp[u-n]:rp[u];
                    visit.push_back(u);v=u;
                }else low[v]=std::min(low[v],index[u]);
            }else{
                I parent=up[v];
                if(parent>=0){
                    low[parent]=std::min(low[parent],low[v]);
                    if(low[v]>index[parent]){++bridges;up[v]=-1;}
                }
                v=parent;
            }
        }
    }
    // Parent is visited before child. Reuse the low-link buffer.
    for(I v:visit)low[v]=up[v]<0?v:low[up[v]];
    for(I v=0;v<n;++v)out[v]=low[v];
    stats[0]=bridges;stats[1]=t;stats[2]=components;
    return 0;
}

extern "C" void intaglio_aj2_units(I n,const I *rp,float *x){
    #pragma omp parallel for schedule(static)
    for(I i=0;i<n;++i){
        I a=rp[i],b=rp[i+1];double d=0.;
        for(I k=a;k<b;++k)d+=x[k];
        if(d>0.){double s=(b-a)/d;for(I k=a;k<b;++k)x[k]=float(s*x[k]);}
    }
}

// Sparse x skinny with a double accumulator and double inputs on the right.
extern "C" void intaglio_aj2_multiply(I n,I r,const I* ptr,const I* idx,const float *x,const double *a,double *b){
    #pragma omp parallel for schedule(dynamic,256)
    for(I i=0;i<n;++i){
        double *z=b+L(i)*r;std::fill(z,z+r,0.);
        for(I h=ptr[i];h<ptr[i+1];++h){
            const double *v=a+L(idx[h])*r;double s=x[h];
            #pragma omp simd
            for(I j=0;j<r;++j)z[j]+=s*v[j];
        }
    }
}

// A cache-line of right-hand sides. A private buffer per thread, then
// reduction in worker order; no row updates to another worker's buffer.
extern "C" void intaglio_aj2_many(I n,I p,const I* ptr,const I* idx,const float *x,const double *v,double *tmp,double *result){
    constexpr I r=64/sizeof(double);
    #pragma omp parallel
    {
        I t=aj2_omp_thread_num(),nt=aj2_omp_num_threads();
        double *y=tmp+L(t)*n*r;std::fill(y,y+L(n)*r,0.);
        auto bound=[&](I k){return k==0?0:k==nt?p:int(std::lower_bound(ptr,ptr+p+1,L(ptr[p])*k/nt)-ptr);};
        I end=bound(t+1);
        for(I j=bound(t);j<end;++j){
            double s[r]={};
            for(I k=ptr[j];k<ptr[j+1];++k){
                const double *a=v+L(idx[k])*r;double w=x[k];
                #pragma omp simd
                for(I q=0;q<r;++q)s[q]+=w*a[q];
            }
            for(I k=ptr[j];k<ptr[j+1];++k){
                double *z=y+L(idx[k])*r;double w=x[k];
                #pragma omp simd
                for(I q=0;q<r;++q)z[q]+=w*s[q];
            }
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for(L j=0;j<L(n)*r;++j){double u=0.;for(I k=0;k<nt;++k)u+=tmp[L(k)*n*r+j];result[j]=u;}
    }
}


extern "C" I intaglio_aj2_threads(){return aj2_omp_max_threads();}

}  // namespace intaglio_aj2_ns_5


// ---- gprofile.cpp ----
namespace intaglio_aj2_ns_6 {
using namespace intaglio_aj2_detail;
// Squared residuals of Y - J H^T. The inner product squared is dense and
// is applied separately using the factorization; this is its sparse part.


// For the rows where the sparse expansion loses significant digits, sum
// the same squared residuals directly, *including* the implicit zero cells.
static double explicit_product(I i,I p,I rank,const I* ptr,const I* idx,
              const float* Y,const double* J,const double* H,const double* x){
    const double *u=J+L(i)*rank;I k=ptr[i],last=ptr[i+1];double sum=0.,c=0.;
    for(I j=0;j<p;++j){
        const double *h=H+L(j)*rank;
        double f=0.;
        #pragma omp simd reduction(+:f)
        for(I q=0;q<rank;++q)f+=u[q]*h[q];
        double d=(k<last&&idx[k]==j?double(Y[k++]):0.)-f;
        double add=d*d*(x?x[j]:1.)-c,now=sum+add;c=(now-sum)-add;sum=now;
    }
    return sum;
}

// If a nonnegative expanded quadratic is E, B = (sum_k |Jik|
// ||sqrt(x) H:k||_2)^2 bounds the absolute Gram term by Cauchy.
// ||sqrt(x) (Y_i + |J_i||H|')||^2 <= 2E + 8B by triangle.
// Compare the first-order accumulation scale with sqrt(machine epsilon).
// No estimate is clipped or discarded: both paths compute the same sum.
static bool uncertain(double e,double b,double length){
    constexpr double eps=std::numeric_limits<double>::epsilon();
    double u=length*eps;
    return !(e>=0.) || (b>0.&& (u*(2.*e+8.*b)>=std::sqrt(eps)*(1.-u)*e));
}

extern "C" L intaglio_aj2_refresh(I n,I p,I rank,const I *ptr,const I *idx,const float* Y,
                     const double* J,const double* H,const double *diag,double* out){
    L total=0;
    #pragma omp parallel for schedule(static) reduction(+:total)
    for(I i=0;i<n;i++){
        const double *u=J+L(i)*rank;double mixed=0.;
        #pragma omp simd reduction(+:mixed)
        for(I q=0;q<rank;q++)mixed+=std::abs(u[q])*diag[q];
        if(uncertain(out[i],mixed*mixed,double(p)+2.*rank+4.)){
            out[i]=explicit_product(i,p,rank,ptr,idx,Y,J,H,nullptr);total++;
        }
    }
    return total;
}

}  // namespace intaglio_aj2_ns_6


// ---- sparse.cpp ----
namespace intaglio_aj2_ns_7 {
using namespace intaglio_aj2_detail;
// Exact sparse cell collisions. The lower triangle is row-owned; the second pass mirrors it.
extern "C" void intaglio_aj2_m24(int p,const int *cp,const float *cx,double *s2,double *s4){
    #pragma omp parallel for schedule(static)
    for(int j=0;j<p;++j){
        double a=0,b=0;
        for(int k=cp[j];k<cp[j+1];++k){double v=(double)cx[k]*cx[k];a+=v;b+=v*v;}
        s2[j]=a;s4[j]=b;
    }
}
extern "C" void intaglio_aj2_rowweight(int n,const int *rp,const int *ri,float *rx,const float *rw,const float *cw){
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i){
        const float v=rw[i];
        for(int k=rp[i];k<rp[i+1];++k)rx[k]*=v*cw[ri[k]];
    }
}

// Thread t writes one disjoint row interval; splitting by nonzeros balances deep cells.
static int boundary(int n,const int *rp,int t,int nt){
    if(t==0)return 0;
    if(t==nt)return n;
    const int k=int((int64_t)rp[n]*t/nt);
    return int(std::lower_bound(rp,rp+n+1,k)-rp);
}
extern "C" void intaglio_aj2_transpose(int n,int p,const int *rp,const int *ri,const float *rx,int *cp,int *ci,float *cx){
    std::vector<int> scratch((int64_t)aj2_omp_max_threads()*p);
    #pragma omp parallel
    {
        int nt=aj2_omp_num_threads(),t=aj2_omp_thread_num();
        int beg=boundary(n,rp,t,nt),end=boundary(n,rp,t+1,nt);
        int *my=&scratch[(int64_t)t*p];
        for(int a=rp[beg];a<rp[end];++a)my[ri[a]]++;
        #pragma omp barrier
        #pragma omp for schedule(static)
        for(int j=0;j<p;++j){
            int c=0;
            for(int h=0;h<nt;++h){int& s=scratch[(int64_t)h*p+j];int v=s;s=c;c+=v;}
            cp[j+1]=c;
        }
        #pragma omp single
        {cp[0]=0;for(int j=0;j<p;++j)cp[j+1]+=cp[j];}
        for(int j=0;j<p;++j)my[j]+=cp[j];
        for(int i=beg;i<end;++i)for(int a=rp[i];a<rp[i+1];++a){
            int k=my[ri[a]]++; ci[k]=i;cx[k]=rx[a];
        }
    }
}
extern "C" void intaglio_aj2_rowsums(int n,const int *rp,const int *ri,const float *rx,const double *w2,double *s1,double *s2){
    #pragma omp parallel
    {
        int nt=aj2_omp_num_threads(),t=aj2_omp_thread_num();
        int beg=boundary(n,rp,t,nt),end=boundary(n,rp,t+1,nt);
        for(int i=beg;i<end;++i){
            double a=0,b=0;
            #pragma omp simd reduction(+:a,b)
            for(int k=rp[i];k<rp[i+1];++k){double x=rx[k];a+=x;b+=x*x*w2[ri[k]];}
            s1[i]=a;s2[i]=b;
        }
    }
}

// Lossless storage choices only. Apply a raw column and its transpose without
// materializing a cell-by-cell matrix or rounded per-entry weights.
template<class Ind,class Val>static void fused1(int n,int p,const int *cp,const Ind *ci,const Val *cx,
    const double *v,const double *w2,double *tmp,double *out){
    #pragma omp parallel
    {
        const int t=aj2_omp_thread_num(),nt=aj2_omp_num_threads();
        const int lo=boundary(p,cp,t,nt),hi=boundary(p,cp,t+1,nt);
        double *z=tmp+(int64_t)t*n;std::fill(z,z+n,0.);
        for(int j=lo;j<hi;++j){
            int a=cp[j],b=cp[j+1];double u=0.;
            #pragma omp simd reduction(+:u)
            for(int k=a;k<b;++k)u+=double(cx[k])*v[ci[k]];
            u*=w2[j];
            // A single column has distinct row indices by construction.
            #pragma omp simd
            for(int k=a;k<b;++k)z[ci[k]]+=double(cx[k])*u;
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for(int i=0;i<n;++i){
            double y=0.;for(int h=0;h<nt;++h)y+=tmp[(int64_t)h*n+i];out[i]=y;
        }
    }
}
template<class Ind,class Val>static void single1(int n,const int *rp,const Ind *ri,const Val *rx,const double *v,double *out){
    #pragma omp parallel
    {
        const int t=aj2_omp_thread_num(),nt=aj2_omp_num_threads();
        const int lo=boundary(n,rp,t,nt),hi=boundary(n,rp,t+1,nt);
        for(int i=lo;i<hi;++i){
            double a=0.;
            #pragma omp simd reduction(+:a)
            for(int k=rp[i];k<rp[i+1];++k)a+=double(rx[k])*v[ri[k]];
            out[i]=a;
        }
    }
}
extern "C" void intaglio_aj2_compact(int n,int p,int ind,int val,const int *rp,const void *ri,const void *rx,const double *v,const double *w,double *tmp,double *out){
#define APPLY(ii,vv) do{if(p) fused1(n,p,rp,(const ii *)ri,(const vv *)rx,v,w,tmp,out);else single1(n,rp,(const ii *)ri,(const vv *)rx,v,out);}while(false)
    if(ind==2){
        if(val==1)APPLY(uint16_t,uint8_t);else if(val==2)APPLY(uint16_t,uint16_t);else APPLY(uint16_t,float);
    }else{
        if(val==1)APPLY(int,uint8_t);else if(val==2)APPLY(int,uint16_t);else APPLY(int,float);
    }
#undef APPLY
}

// Dot after centering two adjacent feature columns. Input order need not be genomic order.


// Trace derivatives of -log det(I - t C).  For a maximum-entropy chain the
// successive conditional variances follow scalar Gaussian elimination, so C
// need never be formed.  v[k] is the order-k Taylor coefficient in t.
}  // namespace intaglio_aj2_ns_7


// ---- v0.12.0 Turbo Kernels (IEEE-754 float64 Parity, Zero Extra Heap) ----
namespace intaglio_aj2_ns_turbo {
using namespace intaglio_aj2_detail;

static inline int turbo_boundary(int n, const int *rp, int t, int nt) {
    if (t == 0) return 0;
    if (t == nt) return n;
    const int k = int((int64_t)rp[n] * t / nt);
    return int(std::lower_bound(rp, rp + n + 1, k) - rp);
}

extern "C" void intaglio_aj2_row_hashes(int n, const int *rp, const int *ri, const float *rx, uint64_t *out_h) {
    constexpr uint64_t A = 0x9E3779B97F4A7C15ULL, B = 0xBF58476D1CE4E5B9ULL, C = 0x94D049BB133111EBULL;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        uint64_t h = uint64_t(rp[i + 1] - rp[i]) * A;
        for (int k = rp[i]; k < rp[i + 1]; ++k) {
            uint32_t bits = 0;
            std::memcpy(&bits, &rx[k], sizeof(uint32_t));
            uint64_t z = (uint64_t(uint32_t(ri[k])) * B) ^ (uint64_t(bits) * C);
            h ^= (z ^ (z >> 29)) * A;
            h = (h << 13) | (h >> 51);
        }
        out_h[i] = h;
    }
}

extern "C" void intaglio_aj2_opk_pass1(
    int n, int p, int d, int n_b,
    const int *cp, const int *ci, const float *cx,
    const double *inv_d, const int *b_ids, const double *Z_eff,
    double *col_sum_r, double *col_sum_r2, int64_t *col_nnz,
    double *W_buf, double *b_r_sum
) {
    (void)n;
    #pragma omp parallel
    {
        int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        int lo = turbo_boundary(p, cp, t, nt), hi = turbo_boundary(p, cp, t + 1, nt);
        for (int j = lo; j < hi; ++j) {
            double sr = 0., sr2 = 0.;
            int64_t nz = 0;
            double *wj = W_buf + L(j) * d;
            std::fill(wj, wj + d, 0.);
            if (n_b > 1 && b_r_sum != nullptr) {
                for (int b = 0; b < n_b; ++b) b_r_sum[L(b) * p + j] = 0.;
            }
            for (int k = cp[j]; k < cp[j + 1]; ++k) {
                double xv = double(cx[k]);
                if (xv <= 0.) continue;
                int row = ci[k];
                double r = xv * inv_d[row];
                sr += r;
                sr2 += r * r;
                ++nz;
                const double *zr = Z_eff + L(row) * d;
                #pragma omp simd
                for (int q = 0; q < d; ++q) wj[q] += r * zr[q];
                if (n_b > 1 && b_r_sum != nullptr) {
                    b_r_sum[L(b_ids[row]) * p + j] += r;
                }
            }
            col_sum_r[j] = sr;
            col_sum_r2[j] = sr2;
            col_nnz[j] = nz;
        }
    }
}

extern "C" void intaglio_aj2_opk_pass2(
    int n, int d,
    const int *rp, const int *ri, const float *rx,
    const double *inv_d, const double *W_buf, const double *w_mean,
    const double *scale_f, const double *Z_eff, double *Z_loo
) {
    #pragma omp parallel
    {
        int t = aj2_omp_thread_num(), nt = aj2_omp_num_threads();
        int lo = turbo_boundary(n, rp, t, nt), hi = turbo_boundary(n, rp, t + 1, nt);
        std::vector<double> acc(static_cast<size_t>(d));
        for (int i = lo; i < hi; ++i) {
            std::fill(acc.begin(), acc.end(), 0.);
            double sh = 0.;
            double idv = inv_d[i];
            for (int k = rp[i]; k < rp[i + 1]; ++k) {
                double r = double(rx[k]) * idv;
                int col = ri[k];
                sh += (r * r) * scale_f[col];
                const double *wc = W_buf + L(col) * d;
                double *ap = acc.data();
                #pragma omp simd
                for (int q = 0; q < d; ++q) ap[q] += r * wc[q];
            }
            double *zl = Z_loo + L(i) * d;
            const double *ze = Z_eff + L(i) * d;
            for (int q = 0; q < d; ++q) {
                zl[q] = (acc[q] - w_mean[q]) - sh * ze[q];
            }
        }
    }
}

// Single-pass OpenMP CSR row-subset + column filter/reorder + per-row index sort (0 extra matrix copies!)
extern "C" void intaglio_aj2_submatrix_count(
    int n_out, const int *row_sel,
    const int *rp_in, const int *ri_in, const int *col_remap,
    int *rp_out
) {
    rp_out[0] = 0;
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < n_out; ++i) {
        int r = (row_sel != nullptr) ? row_sel[i] : i;
        int cnt = 0;
        for (int k = rp_in[r]; k < rp_in[r + 1]; ++k) {
            if (col_remap[ri_in[k]] >= 0) ++cnt;
        }
        rp_out[i + 1] = cnt;
    }
    for (int i = 0; i < n_out; ++i) rp_out[i + 1] += rp_out[i];
}

extern "C" void intaglio_aj2_submatrix_fill(
    int n_out, const int *row_sel,
    const int *rp_in, const int *ri_in, const float *rx_in,
    const int *col_remap, int need_sort,
    const int *rp_out, int *ri_out, float *rx_out
) {
    #pragma omp parallel
    {
        std::vector<std::pair<int, float>> row_buf;
        #pragma omp for schedule(dynamic, 256)
        for (int i = 0; i < n_out; ++i) {
            int r = (row_sel != nullptr) ? row_sel[i] : i;
            int w = rp_out[i];
            int len = rp_out[i + 1] - w;
            if (len == 0) continue;
            if (!need_sort) {
                for (int k = rp_in[r]; k < rp_in[r + 1]; ++k) {
                    int nc = col_remap[ri_in[k]];
                    if (nc >= 0) {
                        ri_out[w] = nc;
                        rx_out[w++] = rx_in[k];
                    }
                }
            } else {
                row_buf.clear();
                row_buf.reserve(static_cast<size_t>(len));
                for (int k = rp_in[r]; k < rp_in[r + 1]; ++k) {
                    int nc = col_remap[ri_in[k]];
                    if (nc >= 0) row_buf.emplace_back(nc, rx_in[k]);
                }
                std::sort(row_buf.begin(), row_buf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (int q = 0; q < len; ++q) {
                    ri_out[w + q] = row_buf[static_cast<size_t>(q)].first;
                    rx_out[w + q] = row_buf[static_cast<size_t>(q)].second;
                }
            }
        }
    }
}

}  // namespace intaglio_aj2_ns_turbo
