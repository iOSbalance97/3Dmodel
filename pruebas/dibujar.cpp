// Dibujante ortográfico mínimo, solo para las pruebas.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void dibujar(const float *p, const float *uv, const float *nor, const uint32_t *idx, int32_t nv, int32_t ni, const uint8_t *tex, int32_t tw, int32_t th,
                        float giro, float incl, float esc, float cx, float cy, int32_t W, int32_t H, int32_t luz, uint8_t *sal, float *zs) {
    // giro: grados que rodea la cámara hacia +X (90 = se ve el costado izquierdo del personaje).
    float a = giro * 3.14159265f / 180, c = std::cos(a), s = std::sin(a), e = incl * 3.14159265f / 180, ce = std::cos(e), se = std::sin(e);
    std::vector<float> q(nv * 3);
    for (int i = 0; i < nv; i++) { float x = p[i*3], y = p[i*3+1] - cy, z = p[i*3+2]; float u = x*c - z*s, d = x*s + z*c, v = y*ce - d*se, w = y*se + d*ce; q[i*3] = W*0.5f + (u - cx)*esc; q[i*3+1] = H*0.5f - v*esc; q[i*3+2] = w; }
    std::vector<float> zb((size_t)W*H*4, -1e9f); std::vector<uint8_t> col((size_t)W*H*4*4, 0);
    const float off[2] = {0.25f, 0.75f};
    for (int t = 0; t < ni; t += 3) {
        const uint32_t *k = idx + t; const float *A = &q[k[0]*3], *B = &q[k[1]*3], *C = &q[k[2]*3];
        float ar = (B[0]-A[0])*(C[1]-A[1]) - (C[0]-A[0])*(B[1]-A[1]); if (std::abs(ar) < 1e-9f) continue;
        int x0 = std::max(0, (int)std::floor(std::min({A[0],B[0],C[0]}))), x1 = std::min(W-1, (int)std::ceil(std::max({A[0],B[0],C[0]}))), y0 = std::max(0, (int)std::floor(std::min({A[1],B[1],C[1]}))), y1 = std::min(H-1, (int)std::ceil(std::max({A[1],B[1],C[1]})));
        for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) for (int m = 0; m < 4; m++) {
            float px = x + off[m&1], py = y + off[m>>1];
            float w0 = ((B[0]-px)*(C[1]-py) - (C[0]-px)*(B[1]-py))/ar, w1 = ((C[0]-px)*(A[1]-py) - (A[0]-px)*(C[1]-py))/ar, w2 = 1-w0-w1;
            if (w0 < 0 || w1 < 0 || w2 < 0) continue;
            float z = w0*A[2] + w1*B[2] + w2*C[2]; size_t i = ((size_t)y*W + x)*4 + m; if (z <= zb[i]) continue; zb[i] = z;
            float u = w0*uv[k[0]*2] + w1*uv[k[1]*2] + w2*uv[k[2]*2], v = w0*uv[k[0]*2+1] + w1*uv[k[1]*2+1] + w2*uv[k[2]*2+1];
            int tx = std::min(tw-1, std::max(0, (int)(u*tw))), ty = std::min(th-1, std::max(0, (int)(v*th))); const uint8_t *T = tex + ((size_t)ty*tw + tx)*4;
            float l = 1;
            if (luz && nor) { float n[3] = {0,0,0}; for (int j = 0; j < 3; j++) n[j] = w0*nor[k[0]*3+j] + w1*nor[k[1]*3+j] + w2*nor[k[2]*3+j]; float nx = n[0]*c - n[2]*s, nz = n[0]*s + n[2]*c, ny = n[1]; float L = std::sqrt(nx*nx+ny*ny+nz*nz)+1e-6f; l = 0.45f + 0.6f*std::max(0.f, (0.45f*nx + 0.5f*ny + 0.74f*nz)/L); }
            for (int j = 0; j < 3; j++) col[i*4+j] = (uint8_t)std::min(255.f, (luz == 2 ? 200.f : T[j])*l); col[i*4+3] = 255;
        }
    }
    for (size_t i = 0; i < (size_t)W*H; i++) { int r[4] = {0,0,0,0}, n = 0; float z = -1e9f; for (int m = 0; m < 4; m++) { if (col[(i*4+m)*4+3]) { n++; for (int j = 0; j < 3; j++) r[j] += col[(i*4+m)*4+j]; } z = std::max(z, zb[i*4+m]); } for (int j = 0; j < 3; j++) sal[i*4+j] = n ? r[j]/n : 0; sal[i*4+3] = n*255/4; zs[i] = z; }
}
