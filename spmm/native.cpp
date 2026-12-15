// CPU reference counterparts of the GPU layouts. Inputs: canonical, zero-based CSR.
// -ffp-contract=fast allows FMA but does not permit arbitrary reassociation.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cmath>
using i32 = int32_t;
using idx = int64_t;
using std::min;

extern "C" void csr(int m,int k,const i32 *p,const i32 *j,const float *a,
                    const float *__restrict b,float *__restrict c){
    for(int r=0;r<m;r++){
        float *y=c+idx(r)*k;
        std::fill_n(y,k,0.0f);
        for(int l=p[r];l<p[r+1];l++){
            const float *x=b+idx(j[l])*k;
            for(int h=0;h<k;h++) y[h]+=a[l]*x[h];
        }
    }
}

// Compile-time column tile keeps output accumulators in registers.
template<int W> static inline void dot_tile(int start,int end,int k,const i32 *j,
                      const float *a,const float *__restrict b,float *__restrict c){
    float y[W]={};
    for(int l=start;l<end;l++){
        const float *x=b+idx(j[l])*k;
        #pragma clang loop unroll(full)
        for(int h=0;h<W;h++) y[h]+=a[l]*x[h];
    }
    std::memcpy(c,y,sizeof(y));
}
template<int W> static void reg_rows(int m,int k,const i32 *p,const i32 *j,const float *a,
                      const float *b,float *c){
    for(int r=0;r<m;r++){
        int h=0;
        for(;h<=k-W;h+=W) dot_tile<W>(p[r],p[r+1],k,j,a,b+h,c+idx(r)*k+h);
        for(;h<k;h++) dot_tile<1>(p[r],p[r+1],k,j,a,b+h,c+idx(r)*k+h);
    }
}
extern "C" void reg(int m,int k,const i32 *p,const i32 *j,const float *a,const float *b,float *c){
    if(k>=64 && k%64==0) reg_rows<64>(m,k,p,j,a,b,c);
    else if(k>=32 && k%32==0) reg_rows<32>(m,k,p,j,a,b,c);
    else if(k>=16 && k%16==0) reg_rows<16>(m,k,p,j,a,b,c);
    else if(k>=8 && k%8==0) reg_rows<8>(m,k,p,j,a,b,c);
    else if(k%4==0) reg_rows<4>(m,k,p,j,a,b,c);
    else if(k<4) reg_rows<1>(m,k,p,j,a,b,c);
    else csr(m,k,p,j,a,b,c);
}

// A split row has several tasks. No atomics, one additional reduction per split row.
extern "C" void segment(int m,const i32 *p,i32 *seg,i32 *offset){
    int s=0;
    for(int r=0;r<m;r++){
        offset[r]=s;
        for(idx t=p[r];t<p[r+1];t+=128) seg[s++]=int(t);
    }
    offset[m]=s;seg[s]=p[m];
}
extern "C" void reduce_rows(int m,int k,const i32*offset,const float *tmp,float *c){
    for(int r=0;r<m;r++){
        float *y=c+idx(r)*k;
        int q=offset[r];
        if(q==offset[r+1]){std::fill_n(y,k,0.0f);continue;}
        std::memcpy(y,tmp+idx(q)*k,sizeof(float)*k);
        for(++q;q<offset[r+1];q++)
            for(int h=0;h<k;h++) y[h]+=tmp[idx(q)*k+h];
    }
}
// Row-sliced ELLPACK, interleaved storage, exact output order.
extern "C" void pack_sell(int m,const i32 *p,const i32 *j,const float *a,
                         const i32 *s,i32 *sj,float *sa){
    for(int r=0;r<m;r++) for(int l=p[r];l<p[r+1];l++){
        int t=s[r/32]+(l-p[r])*32+(r%32);sj[t]=j[l];sa[t]=a[l];
    }
}
extern "C" void sell(int m,int k,const i32 *s,const i32 *j,const float *a,
                     const float *__restrict b,float *__restrict c){
    std::fill_n(c,idx(m)*k,0.f);
    for(int r=0;r<m;r+=32){
        int n=min(m-r,32);
        for(int t=s[r/32];t<s[r/32+1];t+=32){
            if(k==1) {
                for(int w=0;w<n;w++) c[r+w]+=a[t+w]*b[j[t+w]];
            } else {
                for(int w=0;w<n;w++){
                    float *y=c+idx(r+w)*k;const float *x=b+idx(j[t+w])*k;
                    for(int h=0;h<k;h++) y[h]+=a[t+w]*x[h];
                }
            }
        }
    }
}
template<int W> static void block(int m,int n,int k,const i32 *p,const i32 *j,
                     const float *a,const float *__restrict b,float *__restrict c){
    for(int r=0;r<m;r+=4) for(int h=0;h<k;h+=W){
        float acc[4][W]={};
        for(int l=p[r/4];l<p[r/4+1];l++){
            const float *v=a+idx(l)*16;
            for(int q=0;q<4;q++){
                int col=4*j[l]+q;
                if(col>=n) break;
                const float *x=b+idx(col)*k+h;
                #pragma clang loop unroll(full)
                for(int i=0;i<4;i++){
                    #pragma clang loop unroll(full)
                    for(int z=0;z<W;z++) acc[i][z]+=v[4*i+q]*x[z];
                }
            }
        }
        for(int i=0;i<min(m-r,4);i++)
            std::memcpy(c+idx(r+i)*k+h,acc[i],W*sizeof(float));
    }
}
extern "C" void bsr(int m,int n,int k,const i32 *p,const i32 *j,const float *a,
                    const float *b,float *c){
    if(k%16==0) block<16>(m,n,k,p,j,a,b,c);
    else if(k%8==0) block<8>(m,n,k,p,j,a,b,c);
    else if(k%4==0) block<4>(m,n,k,p,j,a,b,c);
    else block<1>(m,n,k,p,j,a,b,c);
}

// Deterministic stratified estimate. Count the union of column blocks in 4 adjacent rows.
extern "C" void features(int m,const i32 *p,const i32 *j,double *v){
    double sum=0,sq=0,empty=0,bw=0,span=0;int mx=0;
    idx slots=0,block_nnz=0,blocks=0;
    for(int r=0;r<m;r+=32){
        int local=0;
        for(int h=r;h<min(m,r+32);h++){
            int len=p[h+1]-p[h];
            sum+=len;sq+=double(len)*len;empty+=(len==0);
            local=std::max(local,len);
            if(len) {
                bw=std::max(bw,double(std::max(std::abs(j[p[h]]-h),std::abs(j[p[h+1]-1]-h))));
                span+=j[p[h+1]-1]-j[p[h]];
            }
        }
        mx=std::max(mx,local);slots+=idx(local)*32;
    }
    int groups=(m+3)/4, count=min(48,groups);
    for(int t=0;t<count;t++){
        int r=4*int((idx(2*t+1)*groups)/(2*count)), rows=min(4,m-r);
        int pos[4]={};for(int i=0;i<rows;i++) pos[i]=p[r+i];
        block_nnz+=p[r+rows]-p[r];
        while(true){
            int col=INT32_MAX;
            for(int i=0;i<rows;i++) if(pos[i]<p[r+i+1]) col=min(col,j[pos[i]]/4);
            if(col==INT32_MAX)break;
            blocks++;
            for(int i=0;i<rows;i++) while(pos[i]<p[r+i+1] && j[pos[i]]/4==col) pos[i]++;
        }
    }
    double mu=sum/m;
    v[0]=mu;v[1]=mu?std::sqrt(std::max(0.,sq/m-mu*mu))/mu:0;
    v[2]=mx;v[3]=empty/m;v[4]=bw;v[5]=span/m;
    v[6]=blocks?double(block_nnz)/(16*blocks):0;v[7]=sum?slots/sum:1;
}

// V2 classifier uses only consecutive row offsets. No column gathers or BSR scan.
// The long-row criterion is identical to V1. A 64-bit accumulator is sufficient:
// sum(length^2) <= nnz^2 and canonical matrices have signed int32 nnz.
extern "C" int heavy_rows(int m, const i32* p) {
    int mx=0;
    idx squares=0;
    for (int i=0;i<m;++i) {
        const int len=p[i+1]-p[i];
        mx=std::max(mx,len);
        squares+=idx(len)*len;
    }
    // CV >= 1.5 <=> m * sum(length^2) >= (1 + 1.5^2) * nnz^2
    return mx>=256 && double(m)*squares>=3.25*double(p[m])*p[m];
}

// R4. One contiguous pass over row pointers. Probe <=128 stratified row
// pairs, at most eight positions per pair. No dense or per-row allocation.
// Return the integer class for the runtime hot path. Optional diagnostics
// are written only when the caller asks for a persisted feature record.
extern "C" int signature4(int m, const i32* p, const i32* j, double* out) {
    int longest=0;
    idx spill=0;
    for (int r=0;r<m;r++) {
        const int len=p[r+1]-p[r];
        longest=std::max(longest,len);
        spill+=std::max(0,len-128);
    }
    const idx nnz=p[m];
    const int pairs=m/2, count=min(pairs,128);
    int equal=0, samples=0, narrow=0, active=0;
    for(int s=0;s<count;s++){
        int r=2*int((idx(2*s+1)*pairs)/(2*count));
        int l=p[r], b=p[r+1], e=p[r+2];
        int n=min(8,std::max(b-l,e-b));
        for (int i=0;i<n;i++) {
            if (i<b-l && i<e-b && j[l+i]==j[b+i]) equal++;
        }
        samples+=n;
        if (b>l) { active++; narrow+=j[b-1]-j[l]<1024; }
        if (e>b) { active++; narrow+=j[e-1]-j[b]<1024; }
    }
    if (out) {
        out[0]=double(spill);
        out[1]=samples?double(equal)/samples:0.;
        out[2]=active?double(narrow)/active:0.;
    }
    if (nnz<65536) return 0;
    if (longest>=4096) return 1;
    if (longest>=256 && 100*spill>=nnz) return 2;
    if (samples && 2*equal>=samples) return 3;
    if (nnz<=8*idx(m)) return active && 2*narrow>=active?4:5;
    if (nnz>=28*idx(m)) return 6;
    return 7;
}
