// SPDX-License-Identifier: LGPL-3.0-only
// Resident LinearMtp training. Neither the MTP tables nor the optimizer's
// parameterization change. All indices into the cached dataset are frame IDs.
#include <ATen/ATen.h>
#include "../mtpr/gpu/include/mtp_utilities.cuh"
#include "../mtpr_rt/gpu/include/linearMtpRt_torch_launcher.cuh"
#include "../mtpr_tt/training.cuh"

namespace ai2pot::mtpr_evo::original {
using namespace mtpr_tt;
constexpr int Tile = 32, Stride = Tile + 1, Block = 256;
constexpr int Powers = 9;  // maximum Cartesian rank 8
struct Plan {
    const int2* edges;
    const int4* sites;
    int stop[7];  // Three forward layers, then three adjoint layers.
};

struct Data {
    Batch<float> batch;
    const int* frames;
    const int* atomic_numbers;
    const float *bias, *ck, *dk;
    float zmax, factor;
    int size;
};

struct Work {
    float *e, *f, *v, *saved, *grad, *loss, *stats;
};

// One warp handles several short contractions or one long contraction.
// A row belongs to one group of lanes only. In particular, a high fan-in
// adjoint no longer needs a shared FP32 atomic CAS loop for every edge.
template<bool Mixed, bool Reverse>
__device__ __forceinline__ void products(const Plan& plan, float* m, float* g, float* t, float* h) {
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    #pragma unroll
    for (int step=0; step<3; ++step) {
        const int level = Reverse ? 5-step : step;
        const int begin = plan.stop[level], end = plan.stop[level+1];
        if (end <= begin) continue;
        for (int group=begin+warp; group<end; group+=Block/32) {
            constexpr int Rows=3, TileSize=Rows*32;
            const int2* src=plan.edges+group*TileSize+lane;
            float acc=0;
            int width=1, dest=2047, extra=0, offset=0;
            // The first tile has a direct address. Only contractions of
            // more than 96 terms need a dependent load from another tile.
            auto accumulate = [&](const int2* base, bool first) {
                #pragma unroll
                for (int j=0; j<Rows; ++j) {
                    const int2 row=__ldg(base+j*32);
                    const int a=row.x&65535, b=row.x>>16;
                    const float c=__int_as_float(row.y&0xffff0000);
                    if (first && j==0) {
                        dest=row.y&2047;
                        width=1<<((row.y>>11)&7);
                        extra=(row.y>>14)&3;
                    }
                    if (first && j==1) offset=row.y&65535;
                    if constexpr (Reverse) {
                        if constexpr (Mixed) acc+=c*(h[a]*m[b]+g[a]*t[b]);
                        else acc+=g[a]*c*m[b];
                    } else {
                        if constexpr (Mixed) acc+=c*(t[a]*m[b]+m[a]*t[b]);
                        else acc+=m[a]*c*m[b];
                    }
                }
            };
            accumulate(src,true);
            for (int tile=0; tile<extra; ++tile)
                accumulate(plan.edges+(offset+tile)*TileSize+lane,false);
            for (int delta=width/2; delta; delta/=2)
                acc+=__shfl_down_sync(0xffffffff,acc,delta);
            if ((lane & (width-1))==0 && dest!=2047) {
                if constexpr (Reverse) {
                    if constexpr (Mixed) h[dest]+=acc;
                    else g[dest]+=acc;
                } else {
                    if constexpr (Mixed) t[dest]=acc;
                    else m[dest]=acc;
                }
            }
        }
        __syncthreads();
    }
}

// Compute a homogeneous angular polynomial, its three partial derivatives
// and (on the reverse pass) its second set of coefficients. A warp owns a
// degree; each lane evaluates one bond. This avoids atomics per monomial.
template<int Rank, int Max, bool Mixed>
__device__ __forceinline__ void project_rank(const float* g, const float* h,
        const float* s, const float* ds, float* scratch, float x, float y, float z,
        float dx, float dy, float dz, float inv, int l) {
    using namespace mtp_polynomial;
    constexpr int channels = 1 + (Max-Rank)/2 + (Rank==0 && Max%2);
    float fx=0, fy=0, fz=0, radial=0;
    #pragma unroll
    for (int mu=0; mu<channels; ++mu) {
        const int start = channel_start(Max,mu) + offset(Rank);
        float p=0, px=0, py=0, pz=0, r=0;
        #pragma unroll
        for (int i=0; i<=Rank; ++i) {
            float q=0, qy=0, qz=0, zp=1, dzp=0, rh=0;
            #pragma unroll
            for (int j=0; j<=i; ++j) {
                const int k = start+i*(i+1)/2+j;
                const float coeff = g[k];
                qy = qy*y+q;
                qz = qz*y+coeff*dzp;
                q = q*y+coeff*zp;
                if constexpr (Mixed) rh = rh*y+h[k]*zp;
                dzp = (j+1)*zp;
                zp *= z;
            }
            px = px*x+p;
            py = py*x+qy;
            pz = pz*x+qz;
            p = p*x+q;
            if constexpr (Mixed) r = r*x+rh;
        }
        const int k = mu*Stride + l;
        if constexpr (Mixed) {
            atomicAdd(scratch+k, r+px*dx+py*dy+pz*dz);
            atomicAdd(scratch+5*Stride+k, p);
        } else {
            const float w = s[k]*inv;
            fx += w*px;
            fy += w*py;
            fz += w*pz;
            radial += p*(ds[k] - Rank*w);
        }
    }
    if constexpr (!Mixed) {
        atomicAdd(scratch+l, fx+x*radial);
        atomicAdd(scratch+Stride+l, fy+y*radial);
        atomicAdd(scratch+2*Stride+l, fz+z*radial);
    }
}

// General projection also covers the small (including scalar-only) levels.
template<bool Mixed>
__device__ __forceinline__ void project_group(const Model<float>& model,
        const float* g, const float* h, const float* p, const float* s, const float* ds,
        float* out, float inv, int l, int warp) {
    constexpr int Y = Powers*Stride, Z = 2*Y;
    const float x=p[Stride], y=p[Y+Stride], z=p[Z+Stride];
    const int start = model.bases*warp/8, end = model.bases*(warp+1)/8;
    float fx=0, fy=0, fz=0, radial=0;
    #pragma unroll 4
    for (int i=start; i<end; ++i) {
        const auto* row=model.basic[i];
        const int mu=row[0]*Stride+l, a=row[1], b=row[2], c=row[3];
        const float* u=p+a*Stride;
        const float* v=p+Y+b*Stride;
        const float* w=p+Z+c*Stride;
        const float q=(*u)*(*v)*(*w);
        if constexpr (Mixed) {
            const float dq=(u[3*Y]*(*v)+(*u)*v[3*Y])*(*w)+(*u)*(*v)*w[3*Y];
            atomicAdd(out+mu, h[i]*q+g[i]*dq);
            atomicAdd(out+5*Stride+mu, g[i]*q);
        } else {
            const float r=s[mu]*inv;
            radial += g[i]*q*(ds[mu]-(a+b+c)*r);
            fx += g[i]*r*a*p[max(0,a-1)*Stride]*(*v)*(*w);
            fy += g[i]*r*b*(*u)*p[Y+max(0,b-1)*Stride]*(*w);
            fz += g[i]*r*c*(*u)*(*v)*p[Z+max(0,c-1)*Stride];
        }
    }
    if constexpr (!Mixed) {
        atomicAdd(out+l, fx+x*radial);
        atomicAdd(out+Stride+l, fy+y*radial);
        atomicAdd(out+2*Stride+l, fz+z*radial);
    }
}

__device__ __forceinline__ void zbl(const Data& data, int center, int pair, int outer,
                                     float dist, float inv, const float* v,
                                     float* energy, float* force, float* virial) {
    using namespace mtpr_rt;
    if (dist>data.zmax || data.zmax<=0) return;
    const int zi=data.atomic_numbers[center], zj=data.atomic_numbers[outer];
    float hi,lo,phi,dphi;
    rt_zbl_rmax_rmin(data.zmax,data.factor,zi,zj,hi,lo);
    if (dist>hi) return;
    rt_zbl_phi(phi,dphi,zi,zj,dist,data.ck+4*pair,data.dk+4*pair);
    const float sw=rt_zbl_switch(hi,lo,dist), dsw=rt_zbl_switch_der(hi,lo,dist);
    const float a=14.399645f*(zi*zj)/dist, da=-14.399645f*(zi*zj)/(dist*dist);
    const float f=da*phi*sw+a*dphi*sw+a*phi*dsw;
    atomicAdd(energy,.5f*a*phi*sw);
    #pragma unroll
    for (int j=0;j<3;++j) {
        atomicAdd(force+j,f*v[j]*inv);
        if (virial)
            for (int k=0;k<3;++k) atomicAdd(virial+3*j+k,-v[j]*(.5f*f*v[k]*inv));
    }
}

template<bool Mixed, int Max>
__global__ __launch_bounds__(Block, 3)
void sites(Model<float> model, Data data, Plan plan, Work w) {
    const auto& batch=data.batch;
    const int frame=blockIdx.y, src=data.frames[frame];
    if (unsigned(src)>=unsigned(data.size)) return;
    const int base=src*batch.atoms;
    const int4 meta=__ldg(plan.sites+base+blockIdx.x);
    const int center=meta.x;
    if (center<0) return;
    const int i=base+center, site=frame*batch.atoms+center;
    const int count=meta.y, species=meta.z;
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const int M=Max==7 ? 718 : Max==8 ? 1352 : model.moments;
    const int C=Max ? 5 : model.channels;
    const int bases=Max==7 ? 201 : Max==8 ? 295 : model.bases;
    const int nc=model.types*model.types*C*8, nw=model.descriptors;
    float* grad=w.grad+frame*(nc+nw+model.types);
    float* save=w.saved+size_t(site)*2*M;
    float* virial=w.v ? w.v+frame*9 : nullptr;
    const float de = Mixed ? w.e[frame] : 0;
    extern __shared__ float shared[];
    float *m=shared, *g=m+M, *t=g+M, *h=t+M;
    float *p=Mixed ? h+M : t;
    float *s=p+(Mixed ? 6:3)*Powers*Stride, *ds=s+5*Stride;
    float *basis=ds+5*Stride, *dbasis=basis+8*Stride;
    float *out=dbasis+8*Stride;
    __shared__ int pairs[Tile];
    __shared__ float inverse[Tile];
    __shared__ float sums[12];
    if (tid<12) sums[tid]=0;
    for (int k=tid; k<M; k+=Block) {
        if constexpr (Mixed) {
            m[k]=save[k];
            g[k]=save[M+k];
            t[k]=h[k]=0;
        } else {
            m[k]=g[k]=0;
        }
    }
    __syncthreads();
    auto fill = [&](int start, int n, bool assemble) {
        if (tid>=n && tid<Tile) {
            #pragma unroll
            for (int k=0; k<(Mixed ? 6 : 3)*Powers; ++k) p[k*Stride+tid]=0;
        }
        if (tid<n) {
            const int edge=i*batch.width+start+tid;
            const int j=batch.neighbors[edge], outer=batch.types[base+j];
            const float* v=batch.r[edge];
            const float dist=sqrtf(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
            const float inv=1.f/dist;
            inverse[tid]=inv;
            pairs[tid]=outer;
            if (!Mixed && assemble)
                zbl(data,species,species*model.types+outer,outer,dist,inv,v,
                    w.e+frame,sums,virial ? sums+3 : nullptr);
            float dr=0, u[3], du[3]={};
            #pragma unroll
            for (int a=0; a<3; ++a) {
                u[a]=v[a]*inv;
                if constexpr (Mixed) {
                    du[a]=w.f[3*site+a]-w.f[3*(frame*batch.atoms+j)+a];
                    if (virial)
                        for (int b=0; b<3; ++b) du[a]-=virial[3*a+b]*v[b];
                    dr+=u[a]*du[a];
                }
            }
            #pragma unroll
            for (int a=0; a<3; ++a) {
                const float delta=(du[a]-u[a]*dr)*inv;
                float r=1, d=0;
                #pragma unroll
                for (int k=0; k<Powers; ++k) {
                    p[(a*Powers+k)*Stride+tid]=r;
                    if constexpr (Mixed) p[((a+3)*Powers+k)*Stride+tid]=d;
                    d=d*u[a]+r*delta;
                    r*=u[a];
                }
            }
            float b[8], d[8];
            if (dist<=model.rmax)
                mtpr_rt::rt_find_rq_chebyshev(b,d,8,model.rmax,model.rmin,dist);
            #pragma unroll
            for (int k=0;k<8;++k) {
                basis[k*Stride+tid]=dist<=model.rmax ? model.scale*b[k] : 0.f;
                dbasis[k*Stride+tid]=dist<=model.rmax ? model.scale*d[k]*(Mixed?dr:1.f) : 0.f;
            }
        }
        __syncthreads();
        if (warp<C) {
            float value=0, deriv=0;
            if (lane<n) {
                const float* coeff=model.coeff+((species*model.types+pairs[lane])*C+warp)*8;
                #pragma unroll
                for (int k=0; k<8; ++k) {
                    value+=coeff[k]*basis[k*Stride+lane];
                    deriv+=coeff[k]*dbasis[k*Stride+lane];
                }
            }
            s[warp*Stride+lane]=value;
            ds[warp*Stride+lane]=deriv;
        }
        __syncthreads();
    };

    int start=0;
    while (start<count) {
        const int n=min(Tile,count-start);
        fill(start,n,true);
        for (int q=tid; q<bases; q+=Block) {
            const int* row=model.basic[q];
            const float* x=p+row[1]*Stride;
            const float* y=p+(Powers+row[2])*Stride;
            const float* z=p+(2*Powers+row[3])*Stride;
            const int off=row[0]*Stride;
            float acc=Mixed ? t[q] : m[q];
            constexpr int D=3*Powers*Stride;
            // The last tile is zero padded. Reduce fixed length strips without
            // a per-bond loop bound or a scalar remainder.
            #pragma unroll
            for (int l=0; l<Tile; ++l) {
                const float xy=x[l]*y[l], v=xy*z[l];
                if constexpr (Mixed) {
                    const float dv=(x[D+l]*y[l]+x[l]*y[D+l])*z[l]+xy*z[D+l];
                    acc+=v*ds[off+l]+dv*s[off+l];
                } else acc+=v*s[off+l];
            }
            if constexpr (Mixed) t[q]=acc;
            else m[q]=acc;
        }
        __syncthreads();
        if (start+n==count) break;
        start+=Tile;
    }
    products<Mixed,false>(plan,m,g,t,h);
    float total=0;
    for (int j=tid; j<nw; j+=Block) {
        const int q=model.mapping[j];
        const float lin=model.weights[j]/model.q[j];
        if constexpr (Mixed) {
            h[q]=de*lin;
            atomicAdd(grad+nc+j,(de*m[q]+t[q])/model.q[j]);
        } else {
            g[q]=lin;
            total+=lin*m[q];
        }
    }
    if constexpr (Mixed) {
        if (tid==0) atomicAdd(grad+nc+nw+species,de);
    } else {
        mtp_polynomial::add_warp_sum(w.e+frame,total+(tid==0 ? data.bias[species] : 0.f));
    }
    __syncthreads();
    products<Mixed,true>(plan,m,g,t,h);
    if constexpr (!Mixed)
        for (int k=tid; k<2*M; k+=Block) save[k]=m[k];

    for (; start>=0 && count; start-=Tile) {
        const int n=min(Tile,count-start);
        if (start+Tile<count) fill(start,n,false);
        for (int k=tid; k<(Mixed?10:3)*Stride; k+=Block) out[k]=0;
        __syncthreads();
        if (lane<n) {
            if constexpr (Max>0) {
                auto axis = [&](int a) {return p[(a*Powers+1)*Stride+lane];};
                auto project = [&](auto degree) {
                    constexpr int k=decltype(degree)::value;
                    if (warp==k%8)
                        project_rank<k,Max,Mixed>(g,h,s,ds,out,axis(0),axis(1),axis(2),
                            Mixed?axis(3):0, Mixed?axis(4):0, Mixed?axis(5):0, inverse[lane],lane);
                };
                mtp_polynomial::for_degrees(project,std::make_integer_sequence<int, Max+1>{});
            } else project_group<Mixed>(model,g,h,p+lane,s,ds,out,inverse[lane],lane,warp);
        }
        __syncthreads();
        if constexpr (Mixed) {
            // Assign a thread per coefficient within the central species.
            // Group all bonds to an element before writing a coefficient.
            for (int j=tid; j<model.types*C*8; j+=Block) {
                const int outer=j/(C*8), mu=(j/8)%C, k=j%8;
                float value=0;
                #pragma unroll 4
                for (int l=0; l<n; ++l)
                    if (pairs[l]==outer)
                        value+=out[mu*Stride+l]*basis[k*Stride+l]+out[(5+mu)*Stride+l]*dbasis[k*Stride+l];
                atomicAdd(grad+species*model.types*C*8+j,value);
            }
        } else {
            const int edge=i*batch.width+start+lane;
            if (warp<3) {
                const float f=lane<n ? out[warp*Stride+lane] : 0.f;
                if (lane<n)
                    atomicAdd(w.f+3*(frame*batch.atoms+batch.neighbors[edge])+warp,-f);
                mtp_polynomial::add_warp_sum(sums+warp,f);
                if (virial)
                    for (int a=0; a<3; ++a)
                        mtp_polynomial::add_warp_sum(sums+3+3*warp+a,lane<n ? -f*batch.r[edge][a] : 0.f);
            }
        }
        __syncthreads();
    }
    if constexpr (!Mixed) {
        if (tid<3) atomicAdd(w.f+3*site+tid,sums[tid]);
        if (virial && tid<9) atomicAdd(virial+tid,sums[3+tid]);
    }
}

__device__ __forceinline__ float block_sum(float x, float* scratch) {
    const int tid=threadIdx.x;
    #pragma unroll
    for (int k=16;k;k>>=1) x+=__shfl_down_sync(0xffffffff,x,k);
    if (tid%32==0) scratch[tid/32]=x;
    __syncthreads();
    float total=0;
    if (tid==0)
        for (int k=0;k<Block/32;++k) total+=scratch[k];
    __syncthreads();
    return total;
}

// Loss is a mean over frames. Logged force RMSE is over real components.
__global__ void residuals(Data data, Work w, const float* controls,
                          const float* et, const float* ft, const float* vt) {
    const int b=blockIdx.x, src=data.frames[b], tid=threadIdx.x;
    if (unsigned(src)>=unsigned(data.size)) {
        if (!tid) w.loss[b]=NAN;
        return;
    }
    const int n=data.batch.counts[src], atoms=data.batch.atoms;
    float fs=0;
    for (int i=tid;i<n;i+=Block) {
        const int k=data.batch.ilist[src*atoms+i];
        #pragma unroll
        for (int j=0;j<3;++j) {
            const int f=(b*atoms+k)*3+j;
            const float d=w.f[f]-ft[(src*atoms+k)*3+j];
            fs+=d*d;
            w.f[f]=(2*controls[1]/(3.f*n))*d;
        }
    }
    __shared__ float partial[Block/32];
    fs=block_sum(fs,partial);
    if (tid==0) {
        const float de=(w.e[b]-et[src])/n;
        w.e[b]=2*controls[0]*de/n;
        float vs=0;
        if (vt) {
            #pragma unroll
            for (int j=0;j<9;++j) {
                const float dv=(w.v[b*9+j]-vt[src*9+j])/n;
                vs+=dv*dv;
                w.v[b*9+j]=2*controls[2]*dv/(9.f*n);
            }
        }
        w.loss[b]=controls[0]*de*de+controls[1]*fs/(3.f*n)+controls[2]*vs/9.f;
        atomicAdd(w.stats,de*de);
        atomicAdd(w.stats+1,fs);
        atomicAdd(w.stats+2,vs);
        atomicAdd(w.stats+3,float(n));
    }
}

template<int Max>
void launch(Model<float> model, Data data, Plan plan, Work w, int count,
            const float* controls, TensorList targets, cudaStream_t stream) {
    const dim3 grid(data.batch.atoms,count);
    const size_t fw=sizeof(float)*(2*model.moments+Stride*(3*Powers+26+3));
    const size_t bw=sizeof(float)*(4*model.moments+Stride*(6*Powers+26+10));
    TORCH_CHECK(bw<=46*1024, "original TT: shared memory capacity exceeded");
    sites<false,Max><<<grid,Block,fw,stream>>>(model,data,plan,w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    residuals<<<count,Block,0,stream>>>(data,w,controls,targets[0].data_ptr<float>(),
        targets[1].data_ptr<float>(),w.v ? targets[2].data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    sites<true,Max><<<grid,Block,bw,stream>>>(model,data,plan,w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Private graph entry. The caller validates the canonical template and packs
// the exact product graph once, before capture. No host reads on replay.
Results original_loss(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
        double scale, double rmax, double rmin, double zmax, double factor,
        const Tensor& ck, const Tensor& dk, TensorList targets, const Tensor& edges,
        at::IntArrayRef stops, int64_t rank, const Tensor& meta,
        const Tensor& frames, const Tensor& controls) {
    Inputs in(x,moments,channels,cheb,scale,rmax,rmin,0);
    c10::cuda::CUDAGuard guard(x[R].device());
    const int64_t n=frames.numel(), width=x[Coeff].numel()+x[Weights].numel()+in.types;
    const bool virial=targets.size()==3;
    TORCH_CHECK(x[R].scalar_type()==at::kFloat && cheb==8 && channels<=5 &&
        moments<=1352 && (virial || targets.size()==2) && n>0 && n<=in.frames &&
        n*width<=INT_MAX && stops.size()==6 && edges.numel()%192==0 &&
        edges.numel()<=INT_MAX, "invalid original TT layout");
    for (int j=0;j<6;++j)
        TORCH_CHECK(stops[j]>=(j ? stops[j-1] : 0) && stops[j]<=edges.numel()/192,
                    "invalid original TT layer");
    in.check(ck,4*in.types*in.types);
    in.check(dk,4*in.types*in.types);
    in.check(edges,edges.numel(),true);
    in.check(meta,4*in.atoms*in.frames,true);
    in.check(frames,n,true);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(meta.data_ptr<int>())%alignof(int4)==0 &&
        reinterpret_cast<uintptr_t>(edges.data_ptr<int>())%alignof(int2)==0,
        "unaligned TT metadata");
    in.check(controls,4);
    in.check(targets[0],in.frames);
    in.check(targets[1],3*in.atoms*in.frames);
    if (virial) in.check(targets[2],9*in.frames);
    const auto opts=x[R].options();
    Tensor storage=at::zeros({n*(width+10+3*in.atoms)+4},opts);
    Tensor grad=storage.narrow(0,0,width*n).view({n,width});
    Tensor stats=storage.narrow(0,n*width,4);
    Tensor loss=at::empty({n},opts), saved=at::empty({n,in.atoms,2*moments},opts);
    float* e=stats.data_ptr<float>()+4;
    Work work{e,e+10*n,virial ? e+n : nullptr,saved.data_ptr<float>(),grad.data_ptr<float>(),
              loss.data_ptr<float>(),stats.data_ptr<float>()};
    Plan plan{reinterpret_cast<const int2*>(edges.data_ptr<int>()),
              reinterpret_cast<const int4*>(meta.data_ptr<int>()),
              {0,int(stops[0]),int(stops[1]),int(stops[2]),
               int(stops[3]),int(stops[4]),int(stops[5])}};
    Data data{in.batch<float>(),frames.data_ptr<int>(),x[TypeMap].data_ptr<int>(),
              x[Bias].data_ptr<float>(),ck.data_ptr<float>(),dk.data_ptr<float>(),
              float(zmax),float(factor),int(in.frames)};
    auto run=rank==7 && moments==718 && in.channels==5 && x[Basic].size(0)==201 ? launch<7> :
             rank==8 && moments==1352 && in.channels==5 && x[Basic].size(0)==295 ? launch<8> : launch<0>;
    run(in.model<float>(),data,plan,work,int(n),controls.data_ptr<float>(),targets,
        c10::cuda::getCurrentCUDAStream());
    return {loss,stats,grad};
}

struct Adam {
    float *p[3], *first[3], *second[3], *steps[3];
    int size[3];
    double beta1,beta2,eps,decay;
};

__global__ void update(Adam state, float *ema, float *bad, const float* control, float limit,
                       const float* grad, int n, const float* loss, const float* stats,
                       float* last, float* totals, int metrics) {
    const int i=threadIdx.x;
    const int width=state.size[0]+state.size[1]+state.size[2];
    __shared__ float partial[Block/32], scale, correct[2][3];
    __shared__ int skip;
    // Compute Adam's bias correction alongside the gradient reduction.
    // Once beta^step < 2^-26 the FP32 factors round to exactly one.
    if (i<3) {
        const float step=*state.steps[i]+1.f;
        correct[0][i]=(step>=256 && state.beta1<=.9) ? 1.f : float(1.-pow(state.beta1,double(step)));
        correct[1][i]=(step>=20000 && state.beta2<=.999) ? 1.f : float(sqrt(1.-pow(state.beta2,double(step))));
    }
    // Accumulate the three parameter tensors in their original coordinates.
    float sum=0;
    float local[4]={};
    #pragma unroll
    for (int k=0;k<4;++k) {
        const int j=i+Block*k;
        if (j<width) {
            float g=0;
            for (int b=0;b<n;++b) g+=grad[b*width+j];
            local[k]=g/n;
            sum+=local[k]*local[k];
        }
    }
    const float norm=sqrtf(block_sum(sum,partial));
    float l=0;
    for (int b=i;b<n;b+=Block) l+=loss[b];
    const float mean=n==1 ? l : block_sum(l,partial)/n;
    if (!i) {
        const float avg=isnan(*ema) ? norm : .9f*(*ema)+.1f*norm;
        *ema=avg;
        const float threshold=fminf(limit,avg);
        const float cap=fminf(1.f,1.e10f/(norm+1.e-6f));
        scale=cap*fminf(1.f,threshold/(norm*cap+1.e-6f));
        skip=(*bad!=0 || !isfinite(norm) || !isfinite(mean));
        if (skip) *bad=1;
        last[0]=mean;
        last[1]=sqrtf(stats[0]/n);
        last[2]=sqrtf(stats[1]/(3*stats[3]));
        if (metrics==7) last[3]=sqrtf(stats[2]/(9*n));
        last[metrics-3]=norm;
        last[metrics-2]=avg;
        last[metrics-1]=threshold;
    }
    __syncthreads();
    if (i<metrics) totals[i]+=n*last[i];
    if (skip) return;
    if (i<3) *state.steps[i]+=1.f;
    const double lr=control[3];
    #pragma unroll
    for (int k=0;k<4;++k) {
        int j=i+Block*k;
        if (j>=width) break;
        int a=0;
        if (j>=state.size[0]) {j-=state.size[0]; a=1;}
        if (a && j>=state.size[1]) {j-=state.size[1]; a=2;}
        const float g=local[k]*scale;
        float p=state.p[a][j];
        if (state.decay!=0.) p-=lr*state.decay*p;
        const float f=state.beta1*state.first[a][j]+(1.-state.beta1)*g;
        const float s=state.beta2*state.second[a][j]+(1.-state.beta2)*g*g;
        const float rate=lr/correct[0][a], denom=sqrtf(s)/correct[1][a]+state.eps;
        state.first[a][j]=f;
        state.second[a][j]=s;
        state.p[a][j]=p-rate*f/denom;
    }
}

void original_update(TensorList state, const Tensor& control, TensorList outputs,
        double limit, double b1, double b2, double eps, double decay) {
    TORCH_CHECK(state.size()==16 && outputs.size()==3 && control.is_cuda(),"bad TT state");
    c10::cuda::CUDAGuard guard(control.device());
    auto ptr=[&](const Tensor& t, int64_t size) {
        TORCH_CHECK(t.device()==control.device() && t.is_contiguous() && t.numel()==size,
                    "incompatible TT optimizer tensor");
        return t.data_ptr<float>();
    };
    Adam a{};
    int width=0;
    for (int j=0;j<3;++j) {
        const int size=state[j].numel();
        TORCH_CHECK(size>0 && size<=1024,"invalid TT parameter size");
        a.size[j]=size;
        width+=size;
        a.p[j]=ptr(state[j],size);
        a.first[j]=ptr(state[3+j],size);
        a.second[j]=ptr(state[6+j],size);
        a.steps[j]=ptr(state[9+j],1);
    }
    a.beta1=b1; a.beta2=b2; a.eps=eps; a.decay=decay;
    const int n=outputs[0].numel(), metrics=state[14].numel();
    TORCH_CHECK(n>0 && n<=65535 && (metrics==6 || metrics==7) && width<=4*Block,
                "unsupported TT update dimensions");
    update<<<1,Block,0,c10::cuda::getCurrentCUDAStream()>>>(a,ptr(state[12],1),ptr(state[13],1),
        ptr(control,4),float(limit),ptr(outputs[2],n*width),n,ptr(outputs[0],n),ptr(outputs[1],4),
        ptr(state[14],metrics),ptr(state[15],metrics),metrics);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(mtpr_evo,m) {
    m.def("original_packed_loss",&original_loss);
    m.def("original_update(Tensor(a!)[] state, Tensor control, Tensor[] outputs, float limit, "
          "float b1, float b2, float eps, float decay) -> ()", &original_update);
}
}  // namespace ai2pot::mtpr_evo::original
