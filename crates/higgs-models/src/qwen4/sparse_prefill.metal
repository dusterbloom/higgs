// Copyright © 2026 Apple Inc.
// SPDX-License-Identifier: MIT
//
// Derived from MLX-LM `kernels/sparse_attention.py` at pinned revision
// 7b35ab57159442082a64f0a8282ea61b4940cd17. This is its `_SOURCE`, adapted
// only to read Qwen4's prefix and tail buffers without concatenating them.

using F = SmlaFrag;
using ScoreTile = SmlaTile<F, 32>;
using OutTile = SmlaTile<F, R / WN>;

constexpr int LATW = R / WN;
constexpr int BLK = 32 * WN;
constexpr short FE = F::kSize * F::kSize;
constexpr short FV = FE / 32;
constexpr short TM = ScoreTile::kM;

const ushort lane = thread_index_in_simdgroup;
const short g = simdgroup_index_in_threadgroup;
const int L = q_shape[1];
// Runtime scalars: cache appends must not make new Metal specializations.
const int prefix_n = prefix_rows[0];
const int tail_n = tail_rows[0];
const int N = prefix_n + tail_n;
const int nhg = q_shape[0] / G;
const int tgid = threadgroup_position_in_grid.y;
const int qi = tgid / nhg;
const int h0 = (tgid % nhg) * G;
const int kvh = (tgid % nhg) * KVH / nhg;
const short2 sc = smla_coord<F>(lane);
const short fn = sc.x;
const short fm = sc.y;

metal::array<const device T*, 2> qrow;
SMLA_UNROLL for (short i = 0; i < 2; i++) {
  const short hr = fm + 8 * i;
  const long row = (long)(h0 + (hr < G ? hr : 0)) * L + qi;
  qrow[i] = q + row * R + F::q_offset(fn);
}

OutTile o;
SMLA_UNROLL for (short i = 0; i < TM; i++) {
  SMLA_UNROLL for (short n = 0; n < OutTile::kN; n++) o.f[i][n] = 0;
}
float2 m = float2(-FLT_MAX);
float2 l = 0;
threadgroup float pbuf[BLK * 16];
threadgroup float2 mbuf[WN * 32];
threadgroup float2 lbuf[WN * 32];
const device int* ip = idx + (long)qi * TOPK;
const float sl2 = scale[0] * M_LOG2E_F;

for (int kb = 0; kb < TOPK; kb += BLK) {
  const int k0 = kb + 32 * g;
  metal::array<const device T*, F::kKeys> kr;
  SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
    const int r = ip[k0 + F::key(n, fn, fm)];
    kr[n] = q4_sparse_row<T, R>(key_prefix, key_tail, prefix_n, tail_n, kvh, r)
        + F::k_offset(fn, fm);
  }
  ScoreTile s;
  SMLA_UNROLL for (short i = 0; i < TM; i++) {
    SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[i][n] = 0;
  }
  QK_UNROLL for (int c = 0; c < R; c += F::kStep) {
    smla_score_step<F, T>(s, qrow, kr, c);
  }

  bool valid[ScoreTile::kCols];
  SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
    valid[c] = uint(ip[k0 + ScoreTile::col(c, fn)]) < uint(N);
  }
  float2 rmax = float2(-FLT_MAX);
  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
      s.at(r, c) = valid[c] ? s.at(r, c) * sl2 : -FLT_MAX;
      rmax[r] = max(rmax[r], s.at(r, c));
    }
    rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(1)));
    rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(8)));
  }
  mbuf[g * 32 + lane] = rmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 mn = m;
  SMLA_UNROLL for (short w = 0; w < WN; w++) mn = max(mn, mbuf[w * 32 + lane]);
  const float2 fac = float2(fast::exp2(m[0] - mn[0]), fast::exp2(m[1] - mn[1]));
  m = mn;
  float2 rs = 0;
  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
      const float p = valid[c] ? fast::exp2(s.at(r, c) - mn[r]) : 0.f;
      s.at(r, c) = p;
      rs[r] += p;
    }
    rs[r] += simd_shuffle_xor(rs[r], ushort(1));
    rs[r] += simd_shuffle_xor(rs[r], ushort(8));
  }
  SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) {
    SMLA_UNROLL for (short i = 0; i < TM; i++) {
      threadgroup float* pw = pbuf + ((g * ScoreTile::kN + n) * TM + i) * FE + lane * FV;
      SMLA_UNROLL for (short e = 0; e < FV; e++) pw[e] = s.f[i][n][e];
    }
  }
  lbuf[g * 32 + lane] = rs;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 rsum = 0;
  SMLA_UNROLL for (short w = 0; w < WN; w++) rsum += lbuf[w * 32 + lane];
  l = l * fac + rsum;
  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) o.at(r, c) *= fac[r];
  }

  PV_UNROLL for (short t = 0; t < BLK / F::kSize; t++) {
    typename F::template frag<float> p[TM];
    SMLA_UNROLL for (short i = 0; i < TM; i++) {
      const threadgroup float* pr = pbuf + (t * TM + i) * FE + lane * FV;
      SMLA_UNROLL for (short e = 0; e < FV; e++) p[i][e] = pr[e];
    }
    const device T* vr[F::kRows];
    SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
      const int r = ip[kb + t * F::kSize + fm + 8 * i];
      vr[i] = q4_sparse_row<T, R>(value_prefix, value_tail, prefix_n, tail_n, kvh, r)
          + g * LATW;
    }
    SMLA_UNROLL for (short c0 = 0; c0 < OutTile::kCols; c0 += 8) {
      typename F::template frag<T> v[8 / F::kCols];
      SMLA_UNROLL for (short c = 0; c < 8; c++) {
        SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
          v[c / F::kCols][i * F::kCols + c % F::kCols] = vr[i][F::out_col(c0 + c, fn)];
        }
      }
      F::accumulate(o.f, c0 / F::kCols, p, v);
    }
  }
}

SMLA_UNROLL for (short r = 0; r < 2; r++) {
  if (fm + 8 * r >= G) continue;
  const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
  device T* orow = out + ((long)(h0 + fm + 8 * r) * L + qi) * R + g * LATW;
  SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
    orow[F::out_col(c, fn)] = static_cast<T>(o.at(r, c) * inv);
  }
}
