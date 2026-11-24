//! Four-row expert reuse for the experimental Inkling verifier.

use std::sync::OnceLock;

use mlx_rs::{Array, Dtype, error::Exception};

use crate::metal_kernel::{FastKernel, TemplateArg};

pub(super) struct RoutePlan(Vec<Array>);

impl RoutePlan {
    pub(super) fn prepare(routes: &Array) -> Result<Self, Exception> {
        static PLANNER: OnceLock<FastKernel> = OnceLock::new();
        let kernel = PLANNER.get_or_init(|| {
            FastKernel::new(
                c"inkling2_verify_expert_plan",
                &[c"routes"],
                &[c"owners", c"slots", c"counts"],
                cr"
        const int row=thread_position_in_grid.x;
        const uint expert=routes[row];
        counts[row]=0;
        owners[row]=int(expert);
        for(int i=0;i<row;++i) {
            if(routes[i]==expert) return;
        }
        int count=0;
        for(int i=row;i<32;++i) {
            if(routes[i]==expert) slots[4*row+count++]=i;
        }
        counts[row]=count;
    ",
                c"",
            )
        });
        let arrays = kernel.apply(
            &[routes],
            &[],
            [32, 1, 1],
            [32, 1, 1],
            &[
                (&[32], Dtype::Int32),
                (&[32, 4], Dtype::Int32),
                (&[32], Dtype::Int32),
            ],
        )?;
        Ok(Self(arrays))
    }

    /// Returns the same BF16 raw output as the stock four-row packed gather.
    /// The caller handles expert scales, activation, and weighted reduction.
    pub(super) fn project(
        &self,
        x: &Array,
        weight: &Array,
        scales: &Array,
        down: bool,
    ) -> Result<Array, Exception> {
        static PROJECTION: OnceLock<FastKernel> = OnceLock::new();
        let kernel = PROJECTION.get_or_init(|| {
            FastKernel::new(
                c"inkling2_verify_expert_reuse",
                &[c"x", c"w", c"scales", c"owners", c"slots", c"counts"],
                &[c"out"],
                cr"
const uint group=threadgroup_position_in_grid.z;
const uint lane=thread_index_in_simdgroup;
const int row=(threadgroup_position_in_grid.y*2 + simdgroup_index_in_threadgroup)*R;
const int count=counts[group];
const int expert=owners[group];
const device int* targets=slots+group*4;
constexpr int VPT=32/BITS;
switch (count) {
case 4: route_gemv<K,N,BITS,GROUP,VPT,R,4,DOWN>(x,w,scales,targets,out,expert,row,lane); break;
case 3: route_gemv<K,N,BITS,GROUP,VPT,R,3,DOWN>(x,w,scales,targets,out,expert,row,lane); break;
case 2: route_gemv<K,N,BITS,GROUP,VPT,R,2,DOWN>(x,w,scales,targets,out,expert,row,lane); break;
case 1: route_gemv<K,N,BITS,GROUP,VPT,R,1,DOWN>(x,w,scales,targets,out,expert,row,lane); break;
}
",
                cr"
// FP4/FP8 decoding adapted from MLX fp_quantized.h and fp4.h/fp8.h (Apple, MIT).
inline float e2m1(uchar v) {
    half h = as_type<half>(ushort((v & 7) << 9)) * 16384.0h;
    return float(v & 8 ? -h : h);
}
inline float e4m3(uchar v) {
    ushort a = v & 127;
    ushort p = (a << 7) | (((a + 1) >> 7) << 14) | (ushort(v & 128) << 8);
    return float(as_type<half>(p) * 256.0h);
}
inline float e8m0(uchar v) {
    return as_type<float>(v == 0 ? 0x400000u : v == 0xff ? 0x7fc00000u : (uint(v) << 23));
}

template<int K, int N, int BITS, int GROUP, int VPT, int R, int M, bool DOWN>
inline void route_gemv(
    const device bfloat16_t* x, const device uint* weights, const device uchar* scales,
    const device int* targets, device bfloat16_t* out,
    const int expert, const int row, const uint lane) {
#pragma clang fp contract(off)
    constexpr int BLOCK=VPT*32, KW=K*BITS/8, KS=K/GROUP;
    int dst[M];
    #pragma unroll
    for (int m=0;m<M;++m) dst[m]=targets[m];
    const device uchar* wr = reinterpret_cast<const device uchar*>(weights)+(size_t(expert)*N+row)*KW;
    const device uchar* sr = scales+(size_t(expert)*N+row)*KS;
    float sum[M][R] = {};
    for (int col=0;col<K;col+=BLOCK) {
        const int c = col+lane*VPT;
        if (c>=K) break;
        float vx[M][VPT];
        #pragma unroll
        for (int m=0;m<M;++m) {
            const int xi=DOWN ? dst[m] : dst[m]/8;
            #pragma unroll
            for (int j=0;j<VPT;++j) vx[m][j]=float(x[xi*K+c+j]);
        }
        #pragma unroll
        for (int r=0;r<R;++r) {
            const uchar encoded=sr[r*KS+c/GROUP];
            const float scale=BITS==4 ? e4m3(encoded) : e8m0(encoded);
            const device uchar* bytes=wr+r*KW+c*BITS/8;
            float w[VPT];
            #pragma unroll
            for (int j=0;j<VPT;++j) {
                if constexpr (BITS==4) w[j]=e2m1(uchar(bytes[j/2]>>(4*(j%2))));
                else w[j]=e4m3(bytes[j]);
            }
            #pragma unroll
            for (int m=0;m<M;++m) {
                float dot=0.f;
                if constexpr (BITS==4) {
                    #pragma unroll
                    for (int j=0;j<VPT;j+=4) {
                        dot += vx[m][j]*w[j] + vx[m][j+1]*w[j+1]
                             + vx[m][j+2]*w[j+2] + vx[m][j+3]*w[j+3];
                    }
                } else {
                    #pragma unroll
                    for(int j=0;j<VPT;++j) dot += vx[m][j]*w[j];
                }
                sum[m][r] += scale * dot;
            }
        }
    }
    #pragma unroll
    for (int m=0;m<M;++m) {
        #pragma unroll
        for (int r=0;r<R;++r) {
            const float value=simd_sum(sum[m][r]);
            if (lane==0) out[dst[m]*N+row+r]=bfloat16_t(value);
        }
    }
}
",
            )
        });
        let [owners, slots, counts] = self.0.as_slice() else {
            return Err(Exception::custom(
                "Inkling expert reuse did not return a route plan",
            ));
        };
        let k = x.dim(-1);
        let n = weight.dim(1);
        kernel
            .apply(
                &[x, weight, scales, owners, slots, counts],
                &[
                    TemplateArg::Int(c"K", k),
                    TemplateArg::Int(c"N", n),
                    TemplateArg::Int(c"BITS", 4),
                    TemplateArg::Int(c"GROUP", 16),
                    TemplateArg::Int(c"R", 4),
                    TemplateArg::Bool(c"DOWN", down),
                ],
                [64, n / 8, 32],
                [64, 1, 1],
                &[(&[1, 4, 8, n], Dtype::Bfloat16)],
            )?
            .pop()
            .ok_or_else(|| Exception::custom("Inkling expert reuse returned no output"))
    }
}
