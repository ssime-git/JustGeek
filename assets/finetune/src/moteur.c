/* Moteur minimal d'un encodeur BERT (384 dimensions, 12 têtes), avec apprentissage d'une
 * petite correction (LoRA, rang 8) sur les projections requête et valeur.
 * Compilation : voir README.md. Toutes les matrices sont rangées [entrée][sortie] : y = x · W. */
#include <wasm_simd128.h>
#define D 384
#define F 1536
#define T 12
#define DT 32
#define R 8
#define ECHELLE 2.0f
#define NMAX 64
typedef __SIZE_TYPE__ size_t;
extern unsigned char __heap_base;
static size_t tas;
__attribute__((export_name("reserver"))) void *reserver(size_t octets) {
  if (!tas) tas = ((size_t)&__heap_base + 15) & ~(size_t)15;
  size_t p = tas; tas += (octets + 15) & ~(size_t)15;
  size_t pages = (tas + 65535) >> 16, la = __builtin_wasm_memory_size(0);
  if (pages > la && __builtin_wasm_memory_grow(0, pages - la) == (size_t)-1) return 0;
  return (void *)p;
}
void *memset(void *p, int v, size_t n) { __builtin_memset(p, v, n); return p; }
void *memcpy(void *d, const void *s, size_t n) { __builtin_memcpy(d, s, n); return d; }

static float expo(float x) {
  if (x < -87.f) return 0.f;
  if (x > 88.f) x = 88.f;
  float k = __builtin_floorf(x * 1.44269504f + .5f);
  x -= k * .693359375f; x -= k * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * x + 1.3981999507e-3f; p = p * x + 8.3334519073e-3f; p = p * x + 4.1665795894e-2f;
  p = p * x + 1.6666665459e-1f; p = p * x + 5.0000001201e-1f; p = p * x * x + x + 1.f;
  union { int i; float f; } u = { ((int)k + 127) << 23 };
  return p * u.f;
}
/* c[n][p] += a[n][m] · b[m][p] */
static void produit(float *c, const float *a, const float *b, int n, int m, int p) {
  for (int i = 0; i < n; i++, a += m, c += p) for (int k = 0; k < m; k += 8) {
    v128_t x0 = wasm_f32x4_splat(a[k]), x1 = wasm_f32x4_splat(a[k+1]), x2 = wasm_f32x4_splat(a[k+2]), x3 = wasm_f32x4_splat(a[k+3]);
    v128_t x4 = wasm_f32x4_splat(a[k+4]), x5 = wasm_f32x4_splat(a[k+5]), x6 = wasm_f32x4_splat(a[k+6]), x7 = wasm_f32x4_splat(a[k+7]);
    const float *w = b + (size_t)k * p;
#define M(x, r) wasm_f32x4_mul(x, wasm_v128_load(w + (r) * p + j))
    for (int j = 0; j < p; j += 4) {
      v128_t s = wasm_f32x4_add(wasm_f32x4_add(M(x0,0), M(x1,1)), wasm_f32x4_add(M(x2,2), M(x3,3)));
      v128_t t = wasm_f32x4_add(wasm_f32x4_add(M(x4,4), M(x5,5)), wasm_f32x4_add(M(x6,6), M(x7,7)));
      wasm_v128_store(c + j, wasm_f32x4_add(wasm_v128_load(c + j), wasm_f32x4_add(s, t)));
    }
  }
}
static float somme(v128_t v) {
  return wasm_f32x4_extract_lane(v,0) + wasm_f32x4_extract_lane(v,1) + wasm_f32x4_extract_lane(v,2) + wasm_f32x4_extract_lane(v,3);
}
/* c[n][m] += a[n][p] · transposée(b[m][p]) */
static void produit_t(float *c, const float *a, const float *b, int n, int m, int p) {
  for (int i = 0; i < n; i++, a += p, c += m) for (int k = 0; k < m; k += 4) {
    const float *w = b + (size_t)k * p;
    v128_t s0 = wasm_f32x4_splat(0), s1 = s0, s2 = s0, s3 = s0;
    for (int j = 0; j < p; j += 4) {
      v128_t x = wasm_v128_load(a + j);
      s0 = wasm_f32x4_add(s0, M(x,0)); s1 = wasm_f32x4_add(s1, M(x,1));
      s2 = wasm_f32x4_add(s2, M(x,2)); s3 = wasm_f32x4_add(s3, M(x,3));
    }
    c[k] += somme(s0); c[k+1] += somme(s1); c[k+2] += somme(s2); c[k+3] += somme(s3);
  }
}
/* c[m][p] += transposée(a[n][m]) · b[n][p] */
static void produit_g(float *c, const float *a, const float *b, int n, int m, int p) {
  for (int i = 0; i < n; i++) for (int k = 0; k < m; k++) {
    float x = a[i*m+k]; float *l = c + k*p; const float *w = b + i*p;
    for (int j = 0; j < p; j++) l[j] += x * w[j];
  }
}
static void biais(float *y, const float *b, int n, int p) { for (int i = 0; i < n; i++, y += p) for (int j = 0; j < p; j++) y[j] = b[j]; }

/* Normalisation ligne par ligne ; garde z et l'inverse de l'écart type pour le retour. */
__attribute__((export_name("normaliser"))) void normaliser(float *y, const float *x, const float *g, const float *b, int n, float *z, float *inv) {
  for (int i = 0; i < n; i++, x += D, y += D, z += D) {
    float m = 0, v = 0;
    for (int j = 0; j < D; j++) m += x[j];
    m /= D;
    for (int j = 0; j < D; j++) { z[j] = x[j] - m; v += z[j] * z[j]; }
    inv[i] = 1.f / __builtin_sqrtf(v / D + 1e-12f);
    for (int j = 0; j < D; j++) { z[j] *= inv[i]; y[j] = z[j] * g[j] + b[j]; }
  }
}
static void normaliser_r(float *gx, const float *gy, const float *g, int n, const float *z, const float *inv) {
  for (int i = 0; i < n; i++, gx += D, gy += D, z += D) {
    float m = 0, c = 0;
    for (int j = 0; j < D; j++) { gx[j] = gy[j] * g[j]; m += gx[j]; c += gx[j] * z[j]; }
    m /= D; c /= D;
    for (int j = 0; j < D; j++) gx[j] = (gx[j] - m - c * z[j]) * inv[i];
  }
}
static float erreur(float x) { /* erf, Abramowitz et Stegun 7.1.26 : écart max 1,5e-7 */
  float s = x < 0 ? -1.f : 1.f; x *= s;
  float t = 1.f / (1.f + .3275911f * x);
  return s * (1.f - ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t - .284496736f)*t + .254829592f) * t * expo(-x*x));
}

typedef struct { float q[D*D], qb[D], k[D*D], kb[D], v[D*D], vb[D], o[D*D], ob[D], g1[D], b1[D], i[D*F], ib[F], s[F*D], sb[D], g2[D], b2[D]; } Couche;
typedef struct { float qa[D*R], qb[R*D], va[D*R], vb[R*D]; } Correction;
typedef struct { float x[NMAX*D], q[NMAX*D], k[NMAX*D], v[NMAX*D], qa[NMAX*R], va[NMAX*R], p[T*NMAX*NMAX], z1[NMAX*D], i1[NMAX], a[NMAX*F], z2[NMAX*D], i2[NMAX]; } Trace;
static float t1[NMAX*D], t2[NMAX*D], t3[NMAX*F], t4[NMAX*D], t5[NMAX*R], gq[NMAX*D], gk[NMAX*D], gv[NMAX*D];
__attribute__((export_name("taille"))) int taille(int q) { return q == 0 ? sizeof(Couche) : q == 1 ? sizeof(Correction) : sizeof(Trace); }

__attribute__((export_name("avant"))) void avant(const Couche *w, const Correction *l, const float *x, float *y, int n, Trace *c) {
  __builtin_memcpy(c->x, x, sizeof(float) * n * D);
  biais(c->q, w->qb, n, D); produit(c->q, x, w->q, n, D, D);
  biais(c->k, w->kb, n, D); produit(c->k, x, w->k, n, D, D);
  biais(c->v, w->vb, n, D); produit(c->v, x, w->v, n, D, D);
  if (l) {
    __builtin_memset(c->qa, 0, sizeof(float) * n * R); __builtin_memset(c->va, 0, sizeof(float) * n * R);
    produit(c->qa, x, l->qa, n, D, R); produit(c->va, x, l->va, n, D, R);
    for (int i = 0; i < n * R; i++) { c->qa[i] *= ECHELLE; c->va[i] *= ECHELLE; }
    produit(c->q, c->qa, l->qb, n, R, D); produit(c->v, c->va, l->vb, n, R, D);
  }
  __builtin_memset(t1, 0, sizeof(float) * n * D);
  for (int t = 0; t < T; t++) for (int i = 0; i < n; i++) {
    float *p = c->p + (t * NMAX + i) * NMAX, m = -1e30f, s = 0; const float *q = c->q + i*D + t*DT;
    for (int j = 0; j < n; j++) {
      float a = 0; const float *k = c->k + j*D + t*DT;
      for (int d = 0; d < DT; d++) a += q[d] * k[d];
      p[j] = a * .17677669529f; if (p[j] > m) m = p[j];
    }
    for (int j = 0; j < n; j++) s += p[j] = expo(p[j] - m);
    for (int j = 0; j < n; j++) {
      p[j] /= s; const float *v = c->v + j*D + t*DT; float *o = t1 + i*D + t*DT;
      for (int d = 0; d < DT; d++) o[d] += p[j] * v[d];
    }
  }
  biais(t2, w->ob, n, D); produit(t2, t1, w->o, n, D, D);
  for (int i = 0; i < n * D; i++) t2[i] += x[i];
  normaliser(t4, t2, w->g1, w->b1, n, c->z1, c->i1);
  biais(c->a, w->ib, n, F); produit(c->a, t4, w->i, n, D, F);
  for (int i = 0; i < n * F; i++) t3[i] = c->a[i] * .5f * (1.f + erreur(c->a[i] * .70710678f));
  biais(t2, w->sb, n, D); produit(t2, t3, w->s, n, F, D);
  for (int i = 0; i < n * D; i++) t2[i] += t4[i];
  normaliser(y, t2, w->g2, w->b2, n, c->z2, c->i2);
}

/* Remonte l'erreur gy à travers la couche : ajoute à gl la pente de la correction, écrit gx. */
__attribute__((export_name("retour"))) void retour(const Couche *w, const Correction *l, Correction *gl, const Trace *c, const float *gy, float *gx, int n) {
  normaliser_r(t1, gy, w->g2, n, c->z2, c->i2);
  __builtin_memset(t3, 0, sizeof(float) * n * F); produit_t(t3, t1, w->s, n, F, D);
  for (int i = 0; i < n * F; i++) { float a = c->a[i]; t3[i] *= .5f * (1.f + erreur(a * .70710678f)) + a * .39894228f * expo(-.5f * a * a); }
  produit_t(t1, t3, w->i, n, D, F);
  normaliser_r(gx, t1, w->g1, n, c->z1, c->i1);
  __builtin_memset(t2, 0, sizeof(float) * n * D); produit_t(t2, gx, w->o, n, D, D);
  __builtin_memset(gq, 0, sizeof(float) * n * D); __builtin_memset(gk, 0, sizeof(float) * n * D); __builtin_memset(gv, 0, sizeof(float) * n * D);
  for (int t = 0; t < T; t++) for (int i = 0; i < n; i++) {
    const float *p = c->p + (t * NMAX + i) * NMAX, *g = t2 + i*D + t*DT, *q = c->q + i*D + t*DT;
    float h[NMAX], m = 0;
    for (int j = 0; j < n; j++) {
      const float *v = c->v + j*D + t*DT; float *o = gv + j*D + t*DT, a = 0;
      for (int d = 0; d < DT; d++) { a += g[d] * v[d]; o[d] += p[j] * g[d]; }
      h[j] = a; m += p[j] * a;
    }
    for (int j = 0; j < n; j++) {
      float a = p[j] * (h[j] - m) * .17677669529f; const float *k = c->k + j*D + t*DT; float *gqi = gq + i*D + t*DT, *gkj = gk + j*D + t*DT;
      for (int d = 0; d < DT; d++) { gqi[d] += a * k[d]; gkj[d] += a * q[d]; }
    }
  }
  produit_t(gx, gq, w->q, n, D, D); produit_t(gx, gk, w->k, n, D, D); produit_t(gx, gv, w->v, n, D, D);
  produit_g(gl->qb, c->qa, gq, n, R, D); produit_g(gl->vb, c->va, gv, n, R, D);
  for (int z = 0; z < 2; z++) {
    __builtin_memset(t5, 0, sizeof(float) * n * R); produit_t(t5, z ? gv : gq, z ? l->vb : l->qb, n, R, D);
    for (int i = 0; i < n * R; i++) t5[i] *= ECHELLE;
    produit_g(z ? gl->va : gl->qa, c->x, t5, n, D, R); produit_t(gx, t5, z ? l->va : l->qa, n, D, R);
  }
}
