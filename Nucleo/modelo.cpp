// Reconstrucción: siluetas + relieve -> volumen -> malla -> textura -> esqueleto -> GLB.
#include "interno.hpp"
#include "meshoptimizer.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"
#include "xatlas.h"
#include <atomic>
#include <cstdio>
#include <thread>
#include <memory>
#include <queue>
#include <unordered_map>

namespace molde {

// ---------------------------------------------------------------- utilidades 2D

static void edt1(const float *f, int n, float *d, int *arg, std::vector<int> &v, std::vector<float> &z) {
    int k = 0; v[0] = 0; z[0] = -1e20f; z[1] = 1e20f;
    for (int q = 1; q < n; q++) {
        float s;
        for (;;) {
            s = ((f[q] + (float)q * q) - (f[v[k]] + (float)v[k] * v[k])) / (2.f * q - 2.f * v[k]);
            if (s <= z[k] && k > 0) k--; else break;
        }
        if (s <= z[k]) { v[k] = q; z[k] = -1e20f; z[k + 1] = 1e20f; }
        else { k++; v[k] = q; z[k] = s; z[k + 1] = 1e20f; }
    }
    k = 0;
    for (int q = 0; q < n; q++) { while (z[k + 1] < q) k++; d[q] = (float)(q - v[k]) * (q - v[k]) + f[v[k]]; arg[q] = v[k]; }
}

std::vector<float> edt2(const std::vector<uint8_t> &g, int W, int H, bool dentro, std::vector<int32_t> *cerca) {
    const float INF = 1e9f;
    int M = std::max(W, H) + 2;
    std::vector<float> r((size_t)W * H), f(M), d(M), z(M + 1);
    std::vector<int> v(M), arg(M);
    std::vector<int32_t> fila((size_t)W * H);
    for (int x = 0; x < W; x++) {
        for (int y = 0; y < H; y++) f[y] = (g[(size_t)y * W + x] != 0) == dentro ? INF : 0;
        edt1(f.data(), H, d.data(), arg.data(), v, z);
        for (int y = 0; y < H; y++) { r[(size_t)y * W + x] = std::min(d[y], INF); fila[(size_t)y * W + x] = arg[y]; }
    }
    if (cerca) cerca->assign((size_t)W * H, 0);
    std::vector<int32_t> ff(W);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) { f[x] = r[(size_t)y * W + x]; ff[x] = fila[(size_t)y * W + x]; }
        edt1(f.data(), W, d.data(), arg.data(), v, z);
        for (int x = 0; x < W; x++) {
            r[(size_t)y * W + x] = std::sqrt(std::max(0.f, d[x]));
            if (cerca) (*cerca)[(size_t)y * W + x] = ff[arg[x]] * W + arg[x];
        }
    }
    return r;
}

static std::vector<float> nucleo(float s) {
    int r = std::max(1, (int)std::ceil(s * 2.5f));
    std::vector<float> k(2 * r + 1); float t = 0;
    for (int i = -r; i <= r; i++) t += k[i + r] = std::exp(-0.5f * i * i / (s * s));
    for (auto &q : k) q /= t;
    return k;
}

struct Mapa {
    int W = 0, H = 0; std::vector<float> d;
    Mapa() {}
    Mapa(int w, int h, float v = 0) : W(w), H(h), d((size_t)w * h, v) {}
    float &operator()(int x, int y) { return d[(size_t)y * W + x]; }
    float operator()(int x, int y) const { return d[(size_t)y * W + x]; }
    float bil(float x, float y) const {
        x = acota(x, 0, W - 1.001f); y = acota(y, 0, H - 1.001f);
        int i = (int)x, j = (int)y; float a = x - i, b = y - j;
        return ((*this)(i, j) * (1 - a) + (*this)(i + 1, j) * a) * (1 - b) + ((*this)(i, j + 1) * (1 - a) + (*this)(i + 1, j + 1) * a) * b;
    }
};

// Desenfoque normalizado por un peso (no mezcla con lo que queda fuera de la silueta).
static void difumina(Mapa &m, const Mapa &peso, float sx, float sy) {
    int W = m.W, H = m.H;
    Mapa a(W, H), b(W, H), w1(W, H), w2(W, H);
    auto kx = nucleo(sx), ky = nucleo(sy); int rx = (int)kx.size() / 2, ry = (int)ky.size() / 2;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float s = 0, p = 0;
        for (int i = -rx; i <= rx; i++) { int u = x + i; if (u < 0 || u >= W) continue; float q = kx[i + rx] * peso(u, y); s += q * m(u, y); p += q; }
        a(x, y) = s; w1(x, y) = p;
    }
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float s = 0, p = 0;
        for (int i = -ry; i <= ry; i++) { int u = y + i; if (u < 0 || u >= H) continue; s += ky[i + ry] * a(x, u); p += ky[i + ry] * w1(x, u); }
        b(x, y) = s; w2(x, y) = p;
    }
    for (size_t i = 0; i < m.d.size(); i++) if (w2.d[i] > 1e-6f) m.d[i] = b.d[i] / w2.d[i];
}

static void difumina1(std::vector<float> &v, float s) {
    auto k = nucleo(s); int r = (int)k.size() / 2, n = (int)v.size();
    std::vector<float> o(n);
    for (int i = 0; i < n; i++) { float t = 0; for (int j = -r; j <= r; j++) t += k[j + r] * v[std::min(n - 1, std::max(0, i + j))]; o[i] = t; }
    v.swap(o);
}

// ---------------------------------------------------------------- vista normalizada

struct Vista {
    std::vector<uint8_t> px; int W = 0, H = 0, papel = 0;
    float x0, x1, y0, y1, h, xc;
    bool hay = false;
    MoldeVista ref() const { return {px.data(), W, H, papel}; }
    void medir() { Mascara m(ref()); hay = m.valida(); x0 = (float)m.x0; x1 = (float)m.x1; y0 = (float)m.y0; y1 = (float)m.y1; h = y1 - y0; xc = 0.5f * (x0 + x1); }
    float alfa(float x, float y) const {
        x -= 0.5f; y -= 0.5f; int i = (int)std::floor(x), j = (int)std::floor(y); float a = x - i, b = y - j;
        auto A = [&](int u, int v) { return u < 0 || v < 0 || u >= W || v >= H ? 0.f : px[((size_t)v * W + u) * 4 + 3] / 255.f; };
        return (A(i, j) * (1 - a) + A(i + 1, j) * a) * (1 - b) + (A(i, j + 1) * (1 - a) + A(i + 1, j + 1) * a) * b;
    }
    Vista espejo(int nuevo) const {
        Vista v = *this; v.papel = nuevo;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) memcpy(&v.px[((size_t)y * W + x) * 4], &px[((size_t)y * W + (W - 1 - x)) * 4], 4);
        v.medir(); return v;
    }
};

// Distancia con signo a la silueta en vóxeles; signo = +1 o -1 según hacia dónde crece la coordenada.
static Mapa siluetaSDF(const Vista &v, float signo, int NU, int NY, float cu, int pad, float N) {
    int W2 = NU * 2, H2 = NY * 2;
    std::vector<uint8_t> g((size_t)W2 * H2);
    for (int y = 0; y < H2; y++) for (int x = 0; x < W2; x++) {
        float u = ((x + 0.5f) * 0.5f - 0.5f - cu) / N, t = ((y + 0.5f) * 0.5f - 0.5f - pad) / N;
        g[(size_t)y * W2 + x] = v.alfa(v.xc + signo * u * v.h, v.y1 - t * v.h) > 0.5f;
    }
    auto a = edt2(g, W2, H2, true), b = edt2(g, W2, H2, false);
    Mapa m(NU, NY);
    for (int y = 0; y < NY; y++) for (int x = 0; x < NU; x++) {
        float s = 0;
        for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
            size_t k = (size_t)(y * 2 + j) * W2 + x * 2 + i;
            float d = g[k] ? a[k] - 0.5f : -(b[k] - 0.5f);
            s += acota(d, -1e3f, 1e3f);
        }
        m(x, y) = s * 0.125f;
    }
    return m;
}

static float distSeg(float px, float py, const float *a, const float *b) {
    float dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy;
    float t = l > 1e-9f ? acota(((px - a[0]) * dx + (py - a[1]) * dy) / l, 0, 1) : 0;
    float x = a[0] + t * dx - px, y = a[1] + t * dy - py;
    return std::sqrt(x * x + y * y);
}

} // namespace molde

using namespace molde;

static const char *NOMBRES[] = {"Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand", "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes", "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes"};
static const int32_t PADRES[] = {-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20};
static const int NH = 22;

struct MoldeModelo {
    std::vector<V3> pos, nor; std::vector<float> uv; std::vector<uint32_t> idx;
    int A = 0; std::vector<uint8_t> atlas;
    std::vector<V3> hueso; std::vector<int32_t> padre;
    std::vector<uint16_t> jv; std::vector<float> pv;
    float altura = 1;
};

namespace {

struct Constructor {
    MoldeOpciones op;
    Vista V[4];
    int N, pad = 4, NX, NY, NZ;
    float cx, cz;
    float J[MOLDE_NUM_PUNTOS][2];          // en vóxeles
    Mapa sF, sL, zf, zb, half;             // siluetas y relieve en rejilla
    bool hayLado = false, espaldaReal = false;
    std::vector<float> zF, zB;             // por fila
    std::vector<float> campo;
    std::vector<V3> pos, nor; std::vector<uint32_t> idx;

    float &F(int x, int y, int z) { return campo[((size_t)z * NY + y) * NX + x]; }

    bool preparar(const MoldeVista *vs, int n, const float *puntos) {
        for (int i = 0; i < n; i++) {
            int p = vs[i].papel;
            if (p < 0 || p > 3 || !vs[i].rgba || V[p].hay) continue;
            Vista &v = V[p]; v.W = vs[i].ancho; v.H = vs[i].alto; v.papel = p;
            v.px.assign(vs[i].rgba, vs[i].rgba + (size_t)v.W * v.H * 4);
            v.medir();
        }
        if (!V[0].hay) return false;
        espaldaReal = V[1].hay;
        hayLado = V[2].hay || V[3].hay;
        N = std::min(512, std::max(96, op.resolucion));
        float wx = (V[0].x1 - V[0].x0) / V[0].h, wz = 0.30f;
        if (hayLado) { wz = 0; for (int k = 2; k < 4; k++) if (V[k].hay) wz = std::max(wz, (V[k].x1 - V[k].x0) / V[k].h); }
        wx = std::min(wx, 2.0f); wz = std::min(wz, 1.6f);
        NX = (int)std::ceil(wx * N) + 2 * pad + 1; NZ = (int)std::ceil(wz * N) + 2 * pad + 1; NY = N + 2 * pad;
        cx = 0.5f * (NX - 1); cz = 0.5f * (NZ - 1);
        float xy[MOLDE_NUM_PUNTOS * 2];
        if (puntos) memcpy(xy, puntos, sizeof xy); else if (!molde_proponer_puntos(V[0].ref(), xy)) return false;
        for (int j = 0; j < MOLDE_NUM_PUNTOS; j++) {
            J[j][0] = cx + (xy[j * 2] * V[0].W - V[0].xc) / V[0].h * N;
            J[j][1] = pad + (V[0].y1 - xy[j * 2 + 1] * V[0].H) / V[0].h * N;
        }
        return true;
    }

    void siluetas() {
        sF = siluetaSDF(V[0], 1, NX, NY, cx, pad, (float)N);
        separarPiernas();
        if (!hayLado) return;
        Mapa a, b;
        if (V[2].hay) a = siluetaSDF(V[2], -1, NZ, NY, cz, pad, (float)N);
        if (V[3].hay) b = siluetaSDF(V[3], 1, NZ, NY, cz, pad, (float)N);
        if (a.W && b.W) { sL = a; for (size_t i = 0; i < a.d.size(); i++) sL.d[i] = 0.5f * (a.d[i] + b.d[i]); }
        else sL = a.W ? a : b;
    }

    // Si en la imagen se ven dos piernas, se separan también donde casi se tocan: así no
    // queda una membrana al andar. Con falda, túnica o abrigo largo no hay hueco y no se toca.
    std::vector<float> lineaPiernas;   // NAN donde no hay separación
    void separarPiernas() {
        lineaPiernas.assign(NY, NAN);
        float eje = 0.5f * (J[MOLDE_CADERA_I][0] + J[MOLDE_CADERA_D][0]), an = 0.06f * N;
        int yb = pad + (int)(0.03f * N), ya = pad + (int)(0.52f * N), con = 0, arriba = -1;
        std::vector<float> medio(NY, NAN);
        for (int y = yb; y < ya; y++) {
            int m = -1; float mn = -0.15f;
            for (int x = std::max(1, (int)(eje - an)); x <= std::min(NX - 2, (int)(eje + an)); x++) if (sF(x, y) < mn) { mn = sF(x, y); m = x; }
            if (m < 0) continue;
            bool izq = false, der = false;
            for (int x = 0; x < m; x++) izq |= sF(x, y) > 1; for (int x = m + 1; x < NX; x++) der |= sF(x, y) > 1;
            if (!izq || !der) continue;
            int a = m, b = m; while (a > 0 && sF(a, y) <= 0) a--; while (b < NX - 1 && sF(b, y) <= 0) b++;
            medio[y] = 0.5f * (a + b); con++; arriba = y;
        }
        if (arriba < pad + (int)(0.25f * N) || con < (arriba - yb) * 35 / 100) return;
        int prev = -1;
        for (int y = 0; y <= arriba; y++) if (!std::isnan(medio[y])) { for (int k = prev + 1; k < y; k++) medio[k] = prev < 0 ? medio[y] : medio[prev] + (medio[y] - medio[prev]) * (k - prev) / (y - prev); prev = y; }
        for (int y = 0; y <= arriba; y++) for (int x = 0; x < NX; x++) sF(x, y) = std::min(sF(x, y), std::abs(x - medio[y]) - 1.3f);
        for (int y = 0; y <= arriba; y++) lineaPiernas[y] = medio[y];
    }

    void perfilLateral() {
        zF.assign(NY, NAN); zB.assign(NY, NAN);
        float yCue = J[MOLDE_CUELLO][1], yCad = 0.5f * (J[MOLDE_CADERA_I][1] + J[MOLDE_CADERA_D][1]);
        for (int y = 0; y < NY; y++) {
            if (hayLado) {
                int a = -1, b = -1;
                for (int z = 0; z < NZ; z++) if (sL(z, y) > 0) { if (a < 0) a = z; b = z; }
                if (a >= 0) {
                    zB[y] = a - acota(sL(a, y), 0, 1); zF[y] = b + acota(sL(b, y), 0, 1);
                }
            } else {   // sin vista lateral: proporciones humanas a partir del ancho frontal
                int c = (int)std::lround(J[MOLDE_CUELLO][0]), w = 0;
                float t = (y - pad) / (float)N;
                if (y > yCad) { for (int x = c; x < NX && sF(x, y) > 0; x++) w++; for (int x = c - 1; x >= 0 && sF(x, y) > 0; x--) w++; w = std::min(w, (int)(2.2f * std::abs(J[MOLDE_HOMBRO_I][0] - J[MOLDE_HOMBRO_D][0]) * 0.5f)); }
                else { int best = 0, r = 0; for (int x = 0; x < NX; x++) { if (sF(x, y) > 0) best = std::max(best, ++r); else r = 0; } w = std::min(best, (int)(N * 0.13f)); }
                if (w < 2) continue;
                float D = w * (y >= yCue ? 1.08f : y > yCad ? 0.70f : 1.05f);
                D = std::min(D, NZ - 2.f * pad);
                zB[y] = cz - D / 2; zF[y] = cz + D / 2;
                if (t < 0.045f) zF[y] += 0.075f * N * suave(0.05f, 0.02f, t) ;
            }
        }
        // Rellenar filas sin dato y suavizar un poco si son estimadas.
        int prev = -1;
        for (int y = 0; y < NY; y++) if (!std::isnan(zF[y])) {
            if (prev < 0) for (int k = 0; k < y; k++) { zF[k] = zF[y]; zB[k] = zB[y]; }
            else for (int k = prev + 1; k < y; k++) { float t = (float)(k - prev) / (y - prev); zF[k] = zF[prev] * (1 - t) + zF[y] * t; zB[k] = zB[prev] * (1 - t) + zB[y] * t; }
            prev = y;
        }
        if (prev < 0) { zF.assign(NY, cz + N * 0.07f); zB.assign(NY, cz - N * 0.07f); }
        else for (int k = prev + 1; k < NY; k++) { zF[k] = zF[prev]; zB[k] = zB[prev]; }
        if (!hayLado) { difumina1(zF, N * 0.012f); difumina1(zB, N * 0.012f); }
    }

    Mapa brazo;   // 0 = cuerpo, 1 = brazo

    void zonaBrazos() {
        brazo = Mapa(NX, NY);
        float cad[2] = {0.5f * (J[MOLDE_CADERA_I][0] + J[MOLDE_CADERA_D][0]), 0.5f * (J[MOLDE_CADERA_I][1] + J[MOLDE_CADERA_D][1])};
        float medio = 0.5f * std::abs(J[MOLDE_HOMBRO_I][0] - J[MOLDE_HOMBRO_D][0]);
        for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
            if (sF(x, y) <= -2) continue;
            float da = 1e9f;
            for (int l = 0; l < 2; l++) {
                int h = l ? MOLDE_HOMBRO_D : MOLDE_HOMBRO_I;
                float ini[2] = {J[h][0] * 0.75f + J[h + 1][0] * 0.25f, J[h][1] * 0.75f + J[h + 1][1] * 0.25f};
                float m[2] = {J[h + 2][0] + (J[h + 2][0] - J[h + 1][0]) * 0.7f, J[h + 2][1] + (J[h + 2][1] - J[h + 1][1]) * 0.7f};
                da = std::min({da, distSeg((float)x, (float)y, ini, J[h + 1]), distSeg((float)x, (float)y, J[h + 1], J[h + 2]), distSeg((float)x, (float)y, J[h + 2], m)});
            }
            float ct = std::max(0.f, distSeg((float)x, (float)y, J[MOLDE_CUELLO], cad) - medio);
            // La cabeza nunca es brazo.
            ct = std::min(ct, std::max(0.f, distSeg((float)x, (float)y, J[MOLDE_CUELLO], J[MOLDE_CABEZA]) - 0.06f * N));
            for (int c : {MOLDE_CADERA_I, MOLDE_CADERA_D})
                ct = std::min({ct, std::max(0.f, distSeg((float)x, (float)y, J[c], J[c + 1]) - 0.045f * N), std::max(0.f, distSeg((float)x, (float)y, J[c + 1], J[c + 2]) - 0.035f * N)});
            brazo(x, y) = suave(0, 0.035f * N, ct - 0.35f * da);
        }
        // Donde el brazo ya está separado del cuerpo, manda la silueta.
        float yMano = std::min(J[MOLDE_MUNECA_I][1], J[MOLDE_MUNECA_D][1]) - 0.1f * N, yHom = std::max(J[MOLDE_HOMBRO_I][1], J[MOLDE_HOMBRO_D][1]);
        for (int y = std::max(0, (int)yMano); y < std::min(NY, (int)yHom); y++) {
            struct S { int a, b; float m; }; std::vector<S> s;
            for (int x = 0; x < NX; x++) if (sF(x, y) > 0 && (x == 0 || sF(x - 1, y) <= 0)) {
                int e = x; float m = 0; while (e < NX && sF(e, y) > 0) m += brazo(e++, y);
                s.push_back({x, e, m / (e - x)}); x = e;
            }
            if (s.size() < 2) continue;
            for (auto &q : s) {
                bool contieneEje = q.a <= cad[0] && q.b >= cad[0];
                if (contieneEje) { if (s.size() >= 3) for (int x = q.a; x < q.b; x++) brazo(x, y) = 0; }
                else if (q.m > 0.5f) for (int x = q.a; x < q.b; x++) brazo(x, y) = 1;
                else if (q.m < 0.2f) for (int x = q.a; x < q.b; x++) brazo(x, y) = 0;
            }
        }
        Mapa uno(NX, NY); for (size_t i = 0; i < uno.d.size(); i++) uno.d[i] = sF.d[i] > 0 ? 1.f : 0.f;
        difumina(brazo, uno, 1.2f, 1.2f);
    }

    void relieveBase() {
        Mapa dentro(NX, NY);
        for (size_t i = 0; i < dentro.d.size(); i++) dentro.d[i] = sF.d[i] > 0 ? 1.f : 0.f;
        half = Mapa(NX, NY); Mapa zc(NX, NY), nariz(NX, NY);

        // Cabeza: lo que sobresale poco en altura (nariz, visera) solo se aplica cerca del eje.
        std::vector<float> base = zF;
        int yCue = (int)J[MOLDE_CUELLO][1], r = std::max(2, (int)(N * 0.022f));
        if (hayLado) {
            std::vector<float> er = zF;
            for (int y = 0; y < NY; y++) for (int k = -r; k <= r; k++) er[y] = std::min(er[y], zF[std::min(NY - 1, std::max(0, y + k))]);
            for (int y = yCue; y < NY - pad; y++) {
                float m = -1e9f; for (int k = -r; k <= r; k++) m = std::max(m, er[std::min(NY - 1, std::max(0, y + k))]);
                base[y] = std::min(zF[y], m);
            }
        }
        // Radio local de los brazos.
        Mapa R(NX, NY);
        for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
            float d = sF(x, y);
            if (d <= 0 || brazo(x, y) < 0.6f) continue;
            d = std::min(d, 0.07f * N);
            int q = (int)d + 1;
            for (int j = -q; j <= q; j++) for (int i = -q; i <= q; i++) if (i * i + j * j <= (d + 0.5f) * (d + 0.5f)) {
                int u = x + i, v = y + j; if (u >= 0 && v >= 0 && u < NX && v < NY) R(u, v) = std::max(R(u, v), d);
            }
        }
        difumina(R, dentro, 1.5f, 1.5f);
        Mapa Rc(NX, NY);   // lo mismo para la cabeza
        for (int y = std::max(0, yCue); y < NY; y++) for (int x = 0; x < NX; x++) {
            float d = std::min(sF(x, y), 0.08f * N); if (d <= 0) continue; int q = (int)d + 1;
            // En el centro el radio del cráneo no debe contagiar a los moños.
            for (int j = -q; j <= q; j++) for (int i = -q; i <= q; i++) if (i * i + j * j <= (d + 0.5f) * (d + 0.5f)) {
                int u = x + i, v = y + j; if (u >= 0 && v >= 0 && u < NX && v < NY) Rc(u, v) = std::max(Rc(u, v), d);
            }
        }
        difumina(Rc, dentro, 2.f, 2.f);

        float zHom[2];
        for (int l = 0; l < 2; l++) {
            int y0 = (int)J[l ? MOLDE_HOMBRO_D : MOLDE_HOMBRO_I][1]; float s = 0, k = 0;
            for (int y = y0 - N / 40; y <= y0 + N / 60; y++) if (y >= 0 && y < NY) { s += 0.5f * (zF[y] + zB[y]); k++; }
            zHom[l] = k ? s / k : cz;
        }
        for (int y = 0; y < NY; y++) {
            float D = base[y] - zB[y], c = 0.5f * (base[y] + zB[y]), extra = zF[y] - base[y];
            auto dentroCuerpo = [&](int x) { return x >= 0 && x < NX && sF(x, y) > 0 && brazo(x, y) < 0.9f; };
            for (int x = 0; x < NX; x++) {
                if (!dentroCuerpo(x)) continue;
                int e = x; while (dentroCuerpo(e)) e++;
                float a = x - 0.5f, b = e - 0.5f;
                if (e - x >= 2) for (int k = x; k < e; k++) {
                    float u = (2 * k - a - b) / (b - a), n = 2.3f;
                    float hh = 0.5f * D * std::pow(std::max(0.f, 1 - std::pow(std::abs(u), n)), 1 / n);
                    if (y > yCue && b - a > D * 1.25f) {   // más ancho que hondo: moños, sombreros, orejas
                        float v = (k - J[MOLDE_CUELLO][0]) / (0.60f * D), rr = std::max(Rc(k, y), 0.5f), s = std::min(sF(k, y), rr);
                        float craneo = 0.5f * D * std::pow(std::max(0.f, 1 - std::pow(std::abs(v), n)), 1 / n);
                        float suelto = 1.15f * std::sqrt(std::max(0.f, rr * rr - (rr - s) * (rr - s)));
                        hh = std::min(hh, std::max(craneo, suelto)); u = v;
                    }
                    half(k, y) = hh;
                    if (extra > 0) nariz(k, y) = extra * std::exp(-(u * u) / (0.24f * 0.24f));
                }
                x = e;
            }
            for (int x = 0; x < NX; x++) {
                zc(x, y) = c;
                if (sF(x, y) <= 0 || brazo(x, y) <= 0) continue;
                int l = x > J[MOLDE_CUELLO][0] ? 0 : 1, h = l ? MOLDE_HOMBRO_D : MOLDE_HOMBRO_I;
                float w = brazo(x, y), rr = std::max(R(x, y), 0.5f), s = std::min(sF(x, y), rr);
                float hb = std::sqrt(std::max(0.f, rr * rr - (rr - s) * (rr - s)));
                // La mano es más plana que el antebrazo.
                float lx = J[h + 2][0] - J[h + 1][0], ly = J[h + 2][1] - J[h + 1][1], ll = std::sqrt(lx * lx + ly * ly) + 1e-3f;
                float t = ((x - J[h + 2][0]) * lx + (y - J[h + 2][1]) * ly) / ll;
                hb *= 1 - 0.35f * suave(0, 0.05f * N, t);
                if (w > 0.5f && half(x, y) > 0) half(x, y) = std::max(half(x, y) * (1 - w), hb * w); else half(x, y) = std::max(half(x, y), hb * w);
                float zcb = zHom[l];
                if (hayLado) { float lo = zB[y] + hb, hi = zF[y] - hb; if (lo < hi) zcb = acota(zcb, lo, hi); }
                zc(x, y) = c * (1 - w) + zcb * w;
            }
        }
        difumina(half, dentro, 1.0f, N * 0.008f);
        difumina(zc, dentro, 1.5f, N * 0.008f);
        difumina(nariz, dentro, 0.8f, 0.8f);
        zf = Mapa(NX, NY); zb = Mapa(NX, NY);
        for (size_t i = 0; i < zf.d.size(); i++) { zf.d[i] = zc.d[i] + half.d[i] + nariz.d[i]; zb.d[i] = zc.d[i] - half.d[i]; }
    }

    // Combina el relieve de la IA con las proporciones exactas de las siluetas.
    void aplicarRelieve(const MoldeRelieve &r) {
        int n = r.n; if (n < 16 || !r.densidad) return;
        bool espalda = r.papel == MOLDE_ESPALDA;
        // Superficie visible (primer cruce desde la cámara) y la opuesta.
        Mapa dl(n, n, NAN), dt(n, n, NAN);
        int a0 = n, a1 = -1, b0 = n, b1 = -1;
        for (int k = 0; k < n; k++) for (int j = 0; j < n; j++) {
            const float *base = r.densidad; auto at = [&](int i) { return base[((size_t)i * n + j) * n + k]; };
            int hi = -1, lo = -1;
            for (int i = n - 1; i >= 0; i--) if (at(i) > r.umbral) { hi = i; break; }
            if (hi < 0) continue;
            for (int i = 0; i < n; i++) if (at(i) > r.umbral) { lo = i; break; }
            auto cruce = [&](int i, int o) { if (o < 0 || o >= n) return (float)i; float p = std::log(std::max(at(i), 1e-6f)), q = std::log(std::max(at(o), 1e-6f)), u = std::log(r.umbral); return i + (o - i) * acota((p - u) / std::max(p - q, 1e-6f), 0, 1); };
            dl(j, k) = cruce(hi, hi + 1); dt(j, k) = cruce(lo, lo - 1);
            a0 = std::min(a0, j); a1 = std::max(a1, j); b0 = std::min(b0, k); b1 = std::max(b1, k);
        }
        if (a1 - a0 < 4 || b1 - b0 < 8) return;
        float hP = (float)(b1 - b0 + 1), xcP = 0.5f * (a0 + a1), esc = N / hP;
        Mapa rf(NX, NY, NAN), rb(NX, NY, NAN);
        for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
            if (sF(x, y) <= 0) continue;
            float X = (x - cx) / N * (espalda ? -1.f : 1.f), j = xcP + X * hP, k = b0 - 0.5f + (y - pad + 0.5f) / N * hP;
            int ji = (int)std::lround(j), ki = (int)std::lround(k);
            if (ji < 0 || ki < 0 || ji >= n || ki >= n || std::isnan(dl(ji, ki))) continue;
            auto bil = [&](const Mapa &m) {
                float s = 0, w = 0; int i0 = (int)std::floor(j), k0 = (int)std::floor(k);
                for (int v = 0; v < 2; v++) for (int u = 0; u < 2; u++) { int p = i0 + u, q = k0 + v; if (p < 0 || q < 0 || p >= n || q >= n || std::isnan(m(p, q))) continue; float ww = (u ? j - i0 : 1 - (j - i0)) * (v ? k - k0 : 1 - (k - k0)) + 1e-5f; s += ww * m(p, q); w += ww; }
                return s / w; };
            float f = bil(dl) * esc, t = bil(dt) * esc;
            if (espalda) { rf(x, y) = -t; rb(x, y) = -f; } else { rf(x, y) = f; rb(x, y) = t; }
        }
        // Ajuste por filas: que el relieve ocupe la profundidad que marca la vista lateral.
        std::vector<float> A(NY, NAN), B(NY, NAN);
        float mf = -1e9f, mb = 1e9f;
        for (int y = 0; y < NY; y++) {
            float f = -1e9f, b = 1e9f;
            for (int x = 0; x < NX; x++) if (!std::isnan(rf(x, y)) && (hayLado || brazo(x, y) < 0.5f)) { f = std::max(f, rf(x, y)); b = std::min(b, rb(x, y)); }
            if (f < -1e8f || f - b < 1.5f) continue;
            mf = std::max(mf, f); mb = std::min(mb, b);
            float s = hayLado ? acota((zF[y] - zB[y]) / (f - b), 0.4f, 2.5f) : 1.f;
            A[y] = s; B[y] = 0.5f * (zF[y] + zB[y]) - s * 0.5f * (f + b);
        }
        if (mf < -1e8f) return;
        if (!hayLado) { float o = cz - 0.5f * (mf + mb); for (auto &q : B) if (!std::isnan(q)) q = o; }
        int prev = -1;
        for (int y = 0; y < NY; y++) if (!std::isnan(A[y])) { if (prev < 0) for (int k = 0; k < y; k++) { A[k] = A[y]; B[k] = B[y]; } else for (int k = prev + 1; k < y; k++) { A[k] = A[prev]; B[k] = B[prev]; } prev = y; }
        for (int k = prev + 1; k < NY; k++) { A[k] = A[prev]; B[k] = B[prev]; }
        difumina1(A, N * 0.02f); difumina1(B, N * 0.02f);
        // Diferencia respecto al relieve base, extendida a donde la IA no tiene dato.
        Mapa ef(NX, NY), eb(NX, NY), w(NX, NY), dentro(NX, NY);
        for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
            if (sF(x, y) > 0) dentro(x, y) = 1;
            if (std::isnan(rf(x, y))) continue;
            float lim = 0.09f * N;
            ef(x, y) = acota(rf(x, y) * A[y] + B[y] - zf(x, y), -lim, lim);
            eb(x, y) = acota(rb(x, y) * A[y] + B[y] - zb(x, y), -lim, lim);
            w(x, y) = suave(0.3f, 3.0f, sF(x, y));
        }
        Mapa gf = ef, gb = eb; Mapa wp = w; for (auto &q : wp.d) q += 1e-5f;
        difumina(gf, wp, 5, 5); difumina(gb, wp, 5, 5);
        for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) if (sF(x, y) > 0) {
            float q = w(x, y), borde = suave(0, 2.0f, sF(x, y));
            float df = ef(x, y) * q + gf(x, y) * (1 - q), db = eb(x, y) * q + gb(x, y) * (1 - q);
            // La cara que la IA ha visto cuenta entera; la que se inventa, a medias si hay otra fuente.
            float kf = espalda ? 0.0f : 1.0f, kb = espalda ? 1.0f : espaldaReal ? 0.6f : 1.0f;
            zf(x, y) += df * borde * kf; zb(x, y) += db * borde * kb;
            if (zf(x, y) - zb(x, y) < 1.2f) { float c = 0.5f * (zf(x, y) + zb(x, y)); zf(x, y) = c + 0.6f; zb(x, y) = c - 0.6f; }
        }
    }

    void volumen() {
        campo.assign((size_t)NX * NY * NZ, -2.5f);
        for (int z = 0; z < NZ; z++) for (int y = 0; y < NY; y++) {
            float l = hayLado ? sL(z, y) + 0.35f : 9.f;
            if (l < -2.5f) continue;
            for (int x = 0; x < NX; x++) {
                float f = std::min({sF(x, y), l, zf(x, y) - z, z - zb(x, y)});
                F(x, y, z) = acota(f, -2.5f, 2.5f);
            }
        }
        // Desenfoque corto para quitar el escalonado.
        const float k0 = 0.5f, k1 = 0.25f;
        std::vector<float> t(campo.size());
        size_t paso[3] = {1, (size_t)NX, (size_t)NX * NY}; int D[3] = {NX, NY, NZ};
        for (int e = 0; e < 3; e++) {
            for (int z = 0; z < NZ; z++) for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
                size_t i = ((size_t)z * NY + y) * NX + x; int c[3] = {x, y, z};
                t[i] = c[e] == 0 || c[e] == D[e] - 1 ? campo[i] : k0 * campo[i] + k1 * (campo[i - paso[e]] + campo[i + paso[e]]);
            }
            campo.swap(t);
        }
    }

    // ------------------------------------------------------------ forma de la IA
    bool conCampo = false;
    std::vector<std::vector<std::pair<float, float>>> tF, tL;   // tramos de la forma por fila: frontal y lateral

    bool usarCampo(const MoldeCampo &c) {
        int n = c.n; if (n < 32 || !c.valores) return false;
        // El borde del volumen siempre es exterior: si sale positivo, el signo viene al revés.
        size_t mas = 0, tot = 0;
        for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) for (size_t i : {((size_t)0 * n + a) * n + b, ((size_t)(n - 1) * n + a) * n + b, ((size_t)a * n + 0) * n + b, ((size_t)a * n + n - 1) * n + b}) { mas += c.valores[i] > 0; tot++; }
        const float signo = mas * 2 > tot ? -1.f : 1.f;
        auto C = [&](int x, int y, int z) { return signo * c.valores[((size_t)x * n + y) * n + z]; };
        std::vector<int> cx_(n, 0), cy_(n, 0), cz_(n, 0);
        for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) for (int z = 0; z < n; z++) if (C(x, y, z) > 0) { cx_[x]++; cy_[y]++; cz_[z]++; }
        auto lim = [&](const std::vector<int> &h, int &a, int &b) { a = n; b = -1; for (int i = 0; i < n; i++) if (h[i] >= 3) { a = std::min(a, i); b = i; } };
        int x0, x1, y0, y1, z0, z1; lim(cx_, x0, x1); lim(cy_, y0, y1); lim(cz_, z0, z1);
        if (y1 - y0 < n / 8 || x1 - x0 < 4 || z1 - z0 < 3) return false;
        float hP = y1 - y0 + 1.f, wI = (V[0].x1 - V[0].x0) / V[0].h, wP = (x1 - x0 + 1) / hP, dP = (z1 - z0 + 1) / hP, dI = dP;
        if (hayLado) { dI = 0; int k = 0; for (int i = 2; i < 4; i++) if (V[i].hay) { dI += (V[i].x1 - V[i].x0) / V[i].h; k++; } dI /= k; }
        // Escalas propias por eje, sin permitir deformaciones grandes.
        float ex = hP * wP / acota(wI, wP * 0.8f, wP * 1.25f), ez = hP * dP / acota(dI, dP * 0.75f, dP * 1.35f);
        NZ = std::max(NZ, (int)std::ceil(N * hP / ez * dP) + 2 * pad + 1); cz = 0.5f * (NZ - 1);
        float mx = 0.5f * (x0 + x1), mz = 0.5f * (z0 + z1);
        campo.assign((size_t)NX * NY * NZ, -2.5f);
        for (int z = 0; z < NZ; z++) for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
            float u = mx + (x - cx) / N * ex, v = y0 - 0.5f + (y - pad + 0.5f) / N * hP, w = mz + (z - cz) / N * ez;
            if (u < 0 || v < 0 || w < 0 || u > n - 1.001f || v > n - 1.001f || w > n - 1.001f) continue;
            int a = (int)u, b = (int)v, d = (int)w; float s = u - a, t = v - b, q = w - d;
            auto L = [&](int i, int j) { return C(a + i, b + j, d) * (1 - q) + C(a + i, b + j, d + 1) * q; };
            F(x, y, z) = acota((L(0, 0) * (1 - s) + L(1, 0) * s) * (1 - t) + (L(0, 1) * (1 - s) + L(1, 1) * s) * t, -4, 4);
        }
        for (int z = 0; z < NZ; z++) for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) if (!x || !y || !z || x == NX - 1 || y == NY - 1 || z == NZ - 1) F(x, y, z) = std::min(F(x, y, z), -0.5f);
        // Perfil de la forma: sirve para colocar los huesos y para encajar los dibujos.
        tF.assign(NY, {}); tL.assign(NY, {});
        for (int y = 0; y < NY; y++) {
            std::vector<char> lx(NX + 1, 0), lz(NZ + 1, 0);
            for (int x = 0; x < NX; x++) { int a = -1, b = -1; for (int z = 0; z < NZ; z++) if (F(x, y, z) > 0) { if (a < 0) a = z; b = z; lz[z] = 1; } if (a >= 0) { lx[x] = 1; zb(x, y) = (float)a; zf(x, y) = (float)b; sF(x, y) = std::max(sF(x, y), 0.5f); } }
            auto tr = [&](std::vector<char> &l, float c, std::vector<std::pair<float, float>> &o) { for (int i = 0; i < (int)l.size() - 1; i++) if (l[i]) { int e = i; while (l[e]) e++; if (e - i >= 2) o.push_back({(i - 0.5f - c) / N, (e - 0.5f - c) / N}); i = e; } };
            tr(lx, cx, tF[y]); tr(lz, cz, tL[y]);
        }
        conCampo = true; return true;
    }

    // Lleva una coordenada de la forma al dibujo, tramo a tramo y sin saltos grandes.
    static float encaja(float X, const std::vector<std::pair<float, float>> &a, const std::vector<std::pair<float, float>> &b) {
        if (a.empty() || b.empty()) return X;
        size_t q = 0; float md = 1e9f;
        std::pair<float, float> A{a.front().first, a.back().second}, B{b.front().first, b.back().second};
        if (a.size() == b.size()) { for (size_t i = 0; i < a.size(); i++) { float d = X < a[i].first ? a[i].first - X : X > a[i].second ? X - a[i].second : 0; if (d < md) { md = d; q = i; } } A = a[q]; B = b[q]; }
        float t = (X - A.first) / std::max(1e-5f, A.second - A.first);
        return X + acota(B.first + t * (B.second - B.first) - X, -0.06f, 0.06f);
    }

    // Mueve la forma de la IA hasta que sus contornos coincidan con los dibujos, sin perder el
    // relieve: el desplazamiento es suave a lo largo del cuerpo.
    Mapa mapaTramos(int W, float c, const std::vector<std::vector<std::pair<float, float>>> &de, const std::function<std::vector<std::pair<float, float>>(float)> &a) {
            Mapa d(W, NY), w(W, NY);
            for (int y = 0; y < NY; y++) {
                auto b = a((y - pad + 0.5f) / N); if (de[y].empty() || b.empty()) continue;
                for (auto &t : de[y]) {
                    // Su pareja es el tramo del dibujo con el que más se solapa, y solo si se parecen.
                    float mejor = 0; std::pair<float, float> q{0, 0};
                    for (auto &u : b) { float o = std::min(t.second, u.second) - std::max(t.first, u.first); if (o > mejor) { mejor = o; q = u; } }
                    float at = t.second - t.first, aq = q.second - q.first;
                    if (mejor <= 0 || aq < at * 0.6f || aq > at * 1.6f || std::max(std::abs(q.first - t.first), std::abs(q.second - t.second)) > 0.05f) continue;
                    float peso = de[y].size() == b.size() ? 1.f : 0.3f;
                    for (int x = std::max(0, (int)(t.first * N + c) - 3); x <= std::min(W - 1, (int)(t.second * N + c) + 3); x++) {
                        float k = acota(((x - c) / N - t.first) / std::max(1e-5f, at), 0, 1);
                        d(x, y) = ((q.first - t.first) * (1 - k) + (q.second - t.second) * k) * N; w(x, y) = peso;
                    }
                }
            }
            for (auto &q : w.d) q += 1e-6f;
            difumina(d, w, 2.5f, N * 0.022f); return d;
        }

    void ajustarAContornos() {
        Mapa dx = mapaTramos(NX, cx, tF, [&](float t) { return tramos(V[0], t, false); }), dz;
        if (hayLado) {   // de perfil solo cuentan los extremos
            std::vector<std::vector<std::pair<float, float>>> e(NY); for (int y = 0; y < NY; y++) if (!tL[y].empty()) e[y] = {{tL[y].front().first, tL[y].back().second}};
            dz = mapaTramos(NZ, cz, e, [&](float t) { std::vector<std::pair<float, float>> r; float a = 0, b = 0; int k = 0;
                for (int i = 2; i < 4; i++) if (V[i].hay) { auto q = tramos(V[i], t, i == 2); if (!q.empty()) { a += q.front().first; b += q.back().second; k++; } }
                if (k) r.push_back({a / k, b / k}); return r; });
        }
        for (auto &p : pos) { float x = p.x, z = p.z; p.x += dx.bil(x, p.y); if (hayLado) p.z += dz.bil(z, p.y); }
        // Los perfiles pasan a ser los del dibujo.
        for (int y = 0; y < NY; y++) { float t = (y - pad + 0.5f) / N; auto a = tramos(V[0], t, false); if (!a.empty() && a.size() == tF[y].size()) tF[y] = a; if (hayLado) for (int i = 2; i < 4; i++) if (V[i].hay) { auto q = tramos(V[i], t, i == 2); if (!q.empty()) tL[y] = q; } }
    }

    void mallar() {   // redes de superficie
        std::vector<int32_t> id(campo.size(), -1);
        auto I = [&](int x, int y, int z) { return ((size_t)z * NY + y) * NX + x; };
        for (int z = 0; z < NZ - 1; z++) for (int y = 0; y < NY - 1; y++) for (int x = 0; x < NX - 1; x++) {
            float v[8]; int m = 0;
            for (int k = 0; k < 8; k++) { v[k] = campo[I(x + (k & 1), y + (k >> 1 & 1), z + (k >> 2 & 1))]; m |= (v[k] > 0) << k; }
            if (m == 0 || m == 255) continue;
            V3 s; int n = 0;
            for (int a = 0; a < 8; a++) for (int e = 0; e < 3; e++) {
                int b = a | (1 << e); if (b == a || ((m >> a) & 1) == ((m >> b) & 1)) continue;
                float t = v[a] / (v[a] - v[b]);
                V3 p{(float)(a & 1), (float)(a >> 1 & 1), (float)(a >> 2 & 1)};
                (e == 0 ? p.x : e == 1 ? p.y : p.z) = t;
                s = s + p; n++;
            }
            id[I(x, y, z)] = (int32_t)pos.size();
            pos.push_back(V3{(float)x, (float)y, (float)z} + s * (1.f / n));
        }
        size_t d[3] = {1, (size_t)NX, (size_t)NX * NY};
        for (int z = 1; z < NZ - 1; z++) for (int y = 1; y < NY - 1; y++) for (int x = 1; x < NX - 1; x++) for (int e = 0; e < 3; e++) {
            size_t i = I(x, y, z); bool a = campo[i] > 0, b = campo[i + d[e]] > 0;
            if (a == b) continue;
            size_t u = d[(e + 1) % 3], v = d[(e + 2) % 3];
            int32_t q[4] = {id[i - u - v], id[i - v], id[i], id[i - u]};
            if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[3] < 0) continue;
            if (!a) std::swap(q[1], q[3]);
            for (int k : {0, 1, 2, 0, 2, 3}) idx.push_back((uint32_t)q[k]);
        }
        quitarMotas(); taubin(conCampo ? 2 : 8);
    }

    void quitarMotas() {
        std::vector<uint32_t> p(pos.size()); for (size_t i = 0; i < p.size(); i++) p[i] = (uint32_t)i;
        std::function<uint32_t(uint32_t)> r = [&](uint32_t a) { while (p[a] != a) { p[a] = p[p[a]]; a = p[a]; } return a; };
        for (size_t i = 0; i < idx.size(); i += 3) { p[r(idx[i])] = r(idx[i + 1]); p[r(idx[i])] = r(idx[i + 2]); }
        std::vector<int> c(pos.size(), 0); int mx = 0;
        for (size_t i = 0; i < pos.size(); i++) mx = std::max(mx, ++c[r((uint32_t)i)]);
        std::vector<uint32_t> o;
        for (size_t i = 0; i < idx.size(); i += 3) if (c[r(idx[i])] > mx / 200) for (int k = 0; k < 3; k++) o.push_back(idx[i + k]);
        idx.swap(o); compactar();
    }

    void compactar() {
        std::vector<int32_t> m(pos.size(), -1); std::vector<V3> o;
        for (auto &i : idx) { if (m[i] < 0) { m[i] = (int32_t)o.size(); o.push_back(pos[i]); } i = (uint32_t)m[i]; }
        pos.swap(o);
    }

    void taubin(int it) {
        std::vector<V3> s(pos.size()); std::vector<float> n(pos.size());
        for (int k = 0; k < it * 2; k++) {
            std::fill(s.begin(), s.end(), V3{}); std::fill(n.begin(), n.end(), 0.f);
            for (size_t i = 0; i < idx.size(); i += 3) for (int e = 0; e < 3; e++) {
                uint32_t a = idx[i + e], b = idx[i + (e + 1) % 3];
                s[a] = s[a] + pos[b]; n[a]++; s[b] = s[b] + pos[a]; n[b]++;
            }
            float l = k % 2 ? -0.53f : 0.5f;
            for (size_t i = 0; i < pos.size(); i++) if (n[i] > 0) pos[i] = pos[i] + (s[i] * (1 / n[i]) - pos[i]) * l;
        }
    }

    void simplificar() {
        size_t obj = (size_t)std::max(1000, op.triangulos) * 3;
        if (idx.size() > obj) {
            std::vector<uint32_t> o(idx.size()); float err = 0;
            size_t n = meshopt_simplify(o.data(), idx.data(), idx.size(), &pos[0].x, pos.size(), sizeof(V3), obj, 0.02f, 0, &err);
            o.resize(n); idx.swap(o); compactar();
        }
        nor.assign(pos.size(), V3{});
        for (size_t i = 0; i < idx.size(); i += 3) {
            V3 c = cruz(pos[idx[i + 1]] - pos[idx[i]], pos[idx[i + 2]] - pos[idx[i]]);
            for (int k = 0; k < 3; k++) nor[idx[i + k]] = nor[idx[i + k]] + c;
        }
        for (auto &n : nor) n = unidad(n);
    }

    // ------------------------------------------------------------ textura

    void vistasQueFaltan() {
        if (!V[1].hay) {   // espalda inventada: frente en espejo, con la cabeza del color del pelo
            V[1] = V[0].espejo(MOLDE_ESPALDA);
            Vista &v = V[1];
            float yCue = V[0].y1 - (J[MOLDE_CUELLO][1] - pad) / N * V[0].h;
            std::vector<uint8_t> c[3];
            for (int y = (int)v.y0; y < (int)(v.y0 + 0.022f * v.h) + 1; y++) for (int x = 0; x < v.W; x++) { const uint8_t *q = &v.px[((size_t)y * v.W + x) * 4]; if (q[3] > 200) for (int k = 0; k < 3; k++) c[k].push_back(q[k]); }
            if (!c[0].empty()) {
                uint8_t m[3]; for (int k = 0; k < 3; k++) { std::nth_element(c[k].begin(), c[k].begin() + c[k].size() / 2, c[k].end()); m[k] = c[k][c[k].size() / 2]; }
                for (int y = 0; y < (int)yCue && y < v.H; y++) for (int x = 0; x < v.W; x++) { uint8_t *q = &v.px[((size_t)y * v.W + x) * 4]; if (q[3]) for (int k = 0; k < 3; k++) q[k] = m[k]; }
            }
        }
        if (V[2].hay && !V[3].hay) V[3] = V[2].espejo(MOLDE_LADO_DER);
        else if (V[3].hay && !V[2].hay) V[2] = V[3].espejo(MOLDE_LADO_IZQ);
    }

    // Marca los píxeles de color fiable: dentro de la silueta y sin tinte del fondo.
    static void sinTinte(const Vista &v, const std::vector<uint8_t> &g, const std::vector<float> &d, std::vector<uint8_t> &bueno) {
            float e = std::min(2.5f, 1.01f + v.h / 900.f);
            for (size_t i = 0; i < g.size(); i++) bueno[i] = d[i] > e;
            {   // Fondo de croma: fuera los píxeles del contorno que aún llevan su tinte.
                std::vector<uint8_t> c[3]; size_t salto = std::max<size_t>(1, g.size() / 40000);
                for (size_t i = 0; i < g.size(); i += salto) if (!g[i]) for (int j = 0; j < 3; j++) c[j].push_back(v.px[i * 4 + j]);
                if (c[0].size() > 200) {
                    float m[3], u[3], n = 0; for (int j = 0; j < 3; j++) { std::nth_element(c[j].begin(), c[j].begin() + c[j].size() / 2, c[j].end()); m[j] = c[j][c[j].size() / 2]; }
                    float gm = (m[0] + m[1] + m[2]) / 3; for (int j = 0; j < 3; j++) { u[j] = m[j] - gm; n += u[j] * u[j]; }
                    float banda = std::max(4.f, v.h / 110.f);
                    if (n > 2500) for (size_t i = 0; i < g.size(); i++) if (bueno[i] && d[i] < banda) {
                        const uint8_t *q = &v.px[i * 4]; float a = (q[0] + q[1] + q[2]) / 3.f;
                        if (((q[0] - a) * u[0] + (q[1] - a) * u[1] + (q[2] - a) * u[2]) / n > 0.10f) bueno[i] = 0;
                    }
                }
            }
    }

    struct Celda { float ox, oy, s; };
    Celda celda[4];

    void hacerAtlas(MoldeModelo &m) {
        int A = std::min(8192, std::max(512, op.atlas)), C = A / 2, mg = 8;
        m.A = A; m.atlas.assign((size_t)A * A * 4, 128);
        for (size_t i = 3; i < m.atlas.size(); i += 4) m.atlas[i] = 255;
        for (int k = 0; k < 4; k++) {
            const Vista &v = V[k]; if (!v.hay) continue;
            float s = std::min((C - 2.f * mg) / v.h, (C - 2.f * mg) / (v.x1 - v.x0));
            int bx = (k & 1) * C, by = (k >> 1) * C;
            celda[k] = {bx + mg - v.x0 * s, by + mg - v.y0 * s, s};
            // Color válido: interior de la silueta sin el borde, que suele traer halo del fondo.
            std::vector<uint8_t> g((size_t)v.W * v.H), bueno((size_t)v.W * v.H);
            for (size_t i = 0; i < g.size(); i++) g[i] = v.px[i * 4 + 3] >= 128;
            auto d = edt2(g, v.W, v.H, true);
            sinTinte(v, g, d, bueno);
            std::vector<int32_t> cerca; edt2(bueno, v.W, v.H, false, &cerca);
            // edt2(dentro=false) da, para cada píxel no válido, el válido más próximo.
            std::vector<uint8_t> lim(v.px.size());
            for (size_t i = 0; i < g.size(); i++) memcpy(&lim[i * 4], &v.px[(size_t)(bueno[i] ? (int32_t)i : cerca[i]) * 4], 4);
            int sub = s < 0.6f ? 3 : 1;   // si se reduce, promedia para no crear ruido
            for (int y = 0; y < C; y++) for (int x = 0; x < C; x++) {
                float acc[3] = {0, 0, 0};
                for (int j = 0; j < sub; j++) for (int i = 0; i < sub; i++) {
                    float u = (bx + x + (i + 0.5f) / sub - celda[k].ox) / s - 0.5f, w = (by + y + (j + 0.5f) / sub - celda[k].oy) / s - 0.5f;
                    u = acota(u, 0, v.W - 1.001f); w = acota(w, 0, v.H - 1.001f);
                    int iu = (int)u, iw = (int)w; float a = u - iu, b = w - iw;
                    int u1 = std::min(iu + 1, v.W - 1), w1 = std::min(iw + 1, v.H - 1);
                    for (int c = 0; c < 3; c++) {
                        auto P = [&](int X, int Y) { return (float)lim[((size_t)Y * v.W + X) * 4 + c]; };
                        acc[c] += (P(iu, iw) * (1 - a) + P(u1, iw) * a) * (1 - b) + (P(iu, w1) * (1 - a) + P(u1, w1) * a) * b;
                    }
                }
                uint8_t *o = &m.atlas[((size_t)(by + y) * A + bx + x) * 4];
                for (int c = 0; c < 3; c++) o[c] = (uint8_t)acota(acc[c] / (sub * sub) + 0.5f, 0, 255);
            }
        }
    }

    // Tramos de una fila de la silueta, en unidades de altura respecto al centro.
    static std::vector<std::pair<float, float>> tramos(const Vista &v, float t, bool espejo) {
        std::vector<std::pair<float, float>> r;
        int y = (int)(v.y1 - t * v.h); y = std::min((int)v.y1 - 1, std::max((int)v.y0, y));
        for (int x = (int)v.x0; x < (int)v.x1; x++) if (v.px[((size_t)y * v.W + x) * 4 + 3] >= 128) {
            int e = x; while (e < (int)v.x1 && v.px[((size_t)y * v.W + e) * 4 + 3] >= 128) e++;
            if (e - x >= 2) r.push_back({(x - v.xc) / v.h, (e - v.xc) / v.h}); x = e;
        }
        if (espejo) { for (auto &q : r) q = {-q.second, -q.first}; std::reverse(r.begin(), r.end()); }
        return r;
    }

    void uvDe(int k, V3 p, float &u, float &v) {
        const Vista &w = V[k];
        float X = (p.x - cx) / N, Y = (p.y - pad) / N, Z = (p.z - cz) / N, ix;
        if (conCampo) {
            int y = (int)acota(std::round(p.y), 0, NY - 1.f);
            if (k == 0) X = encaja(X, tF[y], tramos(w, Y, false));
            else if (k == 1 && espaldaReal) X = encaja(X, tF[y], tramos(w, Y, true));
            else if (k >= 2) { auto t = tramos(w, Y, k == 2); if (!t.empty()) Z = encaja(Z, {{tL[y].empty() ? Z : tL[y].front().first, tL[y].empty() ? Z : tL[y].back().second}}, {{t.front().first, t.back().second}}); }
        }
        if (k == 0) ix = w.xc + X * w.h;
        else if (k == 2) ix = w.xc - Z * w.h;
        else if (k == 3) ix = w.xc + Z * w.h;
        else {
            // La espalda dibujada nunca coincide al píxel con el frente: se ajusta tramo a tramo.
            float xx = X;
            if (espaldaReal && !conCampo) {
                auto a = tramos(V[0], Y, false), b = tramos(w, Y, true);
                if (!a.empty() && a.size() == b.size()) {
                    size_t q = 0; float md = 1e9f;
                    for (size_t i = 0; i < a.size(); i++) { float d = X < a[i].first ? a[i].first - X : X > a[i].second ? X - a[i].second : 0; if (d < md) { md = d; q = i; } }
                    float t = (X - a[q].first) / std::max(1e-5f, a[q].second - a[q].first);
                    float nx = b[q].first + t * (b[q].second - b[q].first);
                    xx = X + acota(nx - X, -0.05f, 0.05f);
                }
            }
            ix = w.xc - xx * w.h;
        }
        float iy = w.y1 - Y * w.h;
        float C = (float)(std::min(8192, std::max(512, op.atlas)) / 2);
        float ax = celda[k].ox + ix * celda[k].s, ay = celda[k].oy + iy * celda[k].s;
        ax = acota(ax, (k & 1) * C + 1.5f, (k & 1) * C + C - 1.5f); ay = acota(ay, (k >> 1) * C + 1.5f, (k >> 1) * C + C - 1.5f);
        u = ax / (2 * C); v = ay / (2 * C);
    }


    // ------------------------------------------------------------ textura horneada

    struct Foto { std::vector<uint8_t> px; std::vector<float> fiar; int W = 0, H = 0; Mapa du; };
    Foto foto[4];

    // Foto sin fondo ni contorno: los píxeles malos toman el color bueno más próximo.
    void prepararFotos() {
        for (int k = 0; k < 4; k++) {
            const Vista &v = V[k]; if (!v.hay) continue;
            Foto &f = foto[k]; f.W = v.W; f.H = v.H;
            size_t n = (size_t)v.W * v.H; std::vector<uint8_t> g(n), bueno(n);
            for (size_t i = 0; i < n; i++) g[i] = v.px[i * 4 + 3] >= 128;
            auto d = edt2(g, v.W, v.H, true); sinTinte(v, g, d, bueno);
            std::vector<int32_t> cerca; edt2(bueno, v.W, v.H, false, &cerca);
            f.px.resize(n * 4); f.fiar.resize(n);
            // Cerca del borde de la silueta suele haber línea negra: se le da poco peso.
            float b0 = v.h * 0.003f, b1 = v.h * 0.012f;
            for (size_t i = 0; i < n; i++) { memcpy(&f.px[i * 4], &v.px[(size_t)(bueno[i] ? (int32_t)i : cerca[i]) * 4], 4); f.fiar[i] = suave(b0, b1, d[i]); }
            // Ajuste fino horizontal entre la forma y el dibujo.
            bool lado = k >= 2; std::vector<std::vector<std::pair<float, float>>> de(NY);
            if (lado || conCampo || k == 1) {
                int W = lado ? NZ : NX; float c = lado ? cz : cx;
                for (int y = 0; y < NY; y++) de[y] = perfilMalla(k, y);
                bool esp = k == 1 || k == 2;
                f.du = mapaTramos(W, c, de, [&](float t) { auto q = tramos(v, t, esp); if (lado && !q.empty()) q = {{q.front().first, q.back().second}}; return q; });
            }
        }
    }

    // Tramos ocupados por la malla ya terminada, vistos de frente o de lado.
    std::vector<std::pair<float, float>> perfilMalla(int k, int y) {
        const Mapa &m = prof[k < 2 ? 0 : 2]; std::vector<std::pair<float, float>> r; float c = k < 2 ? cx : cz;
        if (!m.W) return r;
        for (int x = 0; x < m.W; x++) if (m(x, y) > -1e8f) { int e = x; while (e < m.W && m(e, y) > -1e8f) e++; if (e - x >= 2) r.push_back({(x - 0.5f - c) / N, (e - 0.5f - c) / N}); x = e; }
        if (k >= 2 && !r.empty()) r = {{r.front().first, r.back().second}};
        return r;
    }

    Mapa prof[4], tapa[4];
    static void proyecta(int k, V3 p, float &u, float &v, float &d) { v = p.y; if (k < 2) { u = p.x; d = k ? -p.z : p.z; } else { u = p.z; d = k == 2 ? p.x : -p.x; } }

    void profundidades() {
        size_t T = idx.size() / 3; int rt = std::max(1, (int)(0.009f * N));
        for (int k = 0; k < 4; k++) {
            Mapa &q = prof[k]; q = Mapa(k < 2 ? NX : NZ, NY, -1e9f);
            for (size_t t = 0; t < T; t++) {
                float u[3], v[3], d[3]; for (int i = 0; i < 3; i++) proyecta(k, pos[idx[t * 3 + i]], u[i], v[i], d[i]);
                float A = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]); if (std::abs(A) < 1e-6f) continue;
                int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]}))), x1 = std::min(q.W - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
                int y0 = std::max(0, (int)std::floor(std::min({v[0], v[1], v[2]}))), y1 = std::min(q.H - 1, (int)std::ceil(std::max({v[0], v[1], v[2]})));
                for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
                    float a = ((u[1] - x) * (v[2] - y) - (u[2] - x) * (v[1] - y)) / A, b = ((u[2] - x) * (v[0] - y) - (u[0] - x) * (v[2] - y)) / A, c = 1 - a - b;
                    if (a < -1e-3f || b < -1e-3f || c < -1e-3f) continue;
                    q(x, y) = std::max(q(x, y), a * d[0] + b * d[1] + c * d[2]);
                }
            }
            Mapa t = q; tapa[k] = q;
            for (int y = 0; y < q.H; y++) for (int x = 0; x < q.W; x++) { float m = -1e9f; for (int i = -rt; i <= rt; i++) if (x + i >= 0 && x + i < q.W) m = std::max(m, q(x + i, y)); t(x, y) = m; }
            for (int y = 0; y < q.H; y++) for (int x = 0; x < q.W; x++) { float m = -1e9f; for (int i = -rt; i <= rt; i++) if (y + i >= 0 && y + i < q.H) m = std::max(m, t(x, y + i)); tapa[k](x, y) = m; }
        }
    }

    // Color de un punto mezclando las fotos que lo ven bien. Devuelve la confianza.
    std::vector<V3> suaves;
    // Normales de la forma general, sin las arrugas: evitan que la mejor foto cambie en cada escalón.
    void normalesSuaves() {
        size_t nv = pos.size(); double L = 0; size_t E = 0;
        for (size_t i = 0; i < idx.size(); i += 3) { V3 d = pos[idx[i]] - pos[idx[i + 1]]; L += std::sqrt(dot(d, d)); E++; }
        float arista = (float)(L / std::max<size_t>(1, E)), radio = 0.02f * N;
        int veces = std::min(80, (int)std::ceil(radio * radio / std::max(1e-6f, arista * arista)));
        const float mez = 0.7f;
        suaves = nor; std::vector<V3> s(nv);
        for (int v = 0; v < veces; v++) {
            s = suaves;
            for (size_t i = 0; i < idx.size(); i += 3) for (int e = 0; e < 3; e++) { uint32_t a = idx[i + e], b = idx[i + (e + 1) % 3]; s[b] = s[b] + suaves[a]; s[a] = s[a] + suaves[b]; }
            for (size_t i = 0; i < nv; i++) suaves[i] = unidad(s[i]);
        }
        for (size_t i = 0; i < nv; i++) suaves[i] = unidad(nor[i] * (1 - mez) + suaves[i] * mez);
    }

    float colorEn(V3 p, V3 n, float *rgb) const {
        static const V3 dir[4] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}};
        float suma = 0, mejor = 0; rgb[0] = rgb[1] = rgb[2] = 0;
        // En la cara manda el frente: un perfil dibujado nunca cuadra ojo con ojo.
        float cara = suave(J[MOLDE_CUELLO][1] - 0.01f * N, J[MOLDE_CUELLO][1] + 0.02f * N, p.y);
        for (int k = 0; k < 4; k++) {
            const Foto &f = foto[k]; if (!f.W) continue;
            float c = dot(n, dir[k]); if (c <= 0.05f) continue;
            float u, v, d; proyecta(k, p, u, v, d);
            float z = prof[k].bil(u, v), mz = tapa[k].bil(u, v);
            if (z > -1e8f && d < z - 0.008f * N) continue;                 // tapado
            float libre = mz > -1e8f ? 1 - suave(0.030f * N, 0.055f * N, mz - d) : 1;   // pegado a algo que tapa
            float X = (k < 2 ? (p.x - cx) : (p.z - cz)) / N, Y = (p.y - pad) / N;
            if (f.du.W) X += f.du.bil(u, v) / N;
            const Vista &w = V[k]; float ix = w.xc + (k == 0 || k == 3 ? X : -X) * w.h - 0.5f, iy = w.y1 - Y * w.h - 0.5f;
            if (ix < 0 || iy < 0 || ix > f.W - 1.001f || iy > f.H - 1.001f) continue;
            int i = (int)ix, j = (int)iy; float a = ix - i, b = iy - j; size_t o = (size_t)j * f.W + i;
            float wq[4] = {(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b}; size_t oq[4] = {o, o + 1, o + f.W, o + f.W + 1};
            float col[3] = {0, 0, 0}, fi = 0; for (int q = 0; q < 4; q++) { for (int h = 0; h < 3; h++) col[h] += wq[q] * f.px[oq[q] * 4 + h]; fi += wq[q] * f.fiar[oq[q]]; }
            float peso = c;
            if (k >= 2) { peso *= 0.85f; peso *= 1 - cara * suave(0.18f, 0.42f, n.z); }
            if (k == 1 && !espaldaReal) peso *= 0.8f;
            peso *= libre * (0.3f + 0.7f * fi);
            mejor = std::max(mejor, peso);
            peso = peso * peso; peso = peso * peso * peso;           // gana claramente quien mejor lo ve
            for (int h = 0; h < 3; h++) rgb[h] += peso * col[h]; suma += peso;
        }
        if (suma > 1e-12f) for (int h = 0; h < 3; h++) rgb[h] /= suma;
        return suma > 1e-12f ? mejor : 0;
    }

    void hornear(MoldeModelo &m) {
        profundidades(); prepararFotos(); normalesSuaves();
        size_t nv = pos.size();
        // Color por vértice; lo que nadie ve toma el de alrededor siguiendo la superficie.
        std::vector<V3> cv(nv); std::vector<float> fv(nv);
        for (size_t i = 0; i < nv; i++) { float c[3]; fv[i] = colorEn(pos[i], suaves[i], c); cv[i] = {c[0], c[1], c[2]}; }
        std::vector<uint8_t> ok(nv); std::vector<uint32_t> ola; const float bien = 0.04f;
        for (size_t i = 0; i < nv; i++) ok[i] = fv[i] >= bien;
        std::vector<V3> s(nv); std::vector<float> w(nv);
        std::vector<uint8_t> lleno = ok;
        auto pasada = [&](bool soloNuevos) {
            std::fill(s.begin(), s.end(), V3{}); std::fill(w.begin(), w.end(), 0.f);
            for (size_t i = 0; i < idx.size(); i += 3) for (int e = 0; e < 3; e++) { uint32_t a = idx[i + e], b = idx[i + (e + 1) % 3]; if (lleno[a]) { s[b] = s[b] + cv[a]; w[b]++; } if (lleno[b]) { s[a] = s[a] + cv[b]; w[a]++; } }
            size_t cambios = 0;
            for (size_t i = 0; i < nv; i++) if (!ok[i] && w[i] > 0 && (!soloNuevos || !lleno[i])) { cv[i] = s[i] * (1 / w[i]); if (!lleno[i]) cambios++; lleno[i] = 1; }
            return cambios;
        };
        while (pasada(true)) {}
        for (int i = 0; i < 60; i++) pasada(false);

        xatlas::Atlas *at = xatlas::Create(); xatlas::MeshDecl md;
        md.vertexCount = (uint32_t)nv; md.vertexPositionData = pos.data(); md.vertexPositionStride = sizeof(V3); md.vertexNormalData = nor.data(); md.vertexNormalStride = sizeof(V3);
        md.indexCount = (uint32_t)idx.size(); md.indexData = idx.data(); md.indexFormat = xatlas::IndexFormat::UInt32;
        int A = std::min(8192, std::max(512, op.atlas));
        xatlas::ChartOptions co; co.maxIterations = 1; co.maxCost = 3.0f; co.normalDeviationWeight = 1.5f;
        xatlas::PackOptions po; po.resolution = (uint32_t)A; po.padding = 4; po.bilinear = true;
        bool bien2 = xatlas::AddMesh(at, md) == xatlas::AddMeshError::Success;
        if (bien2) xatlas::Generate(at, co, po);
        if (!bien2 || !at->meshCount || !at->width || !at->height) { xatlas::Destroy(at); return; }
        const xatlas::Mesh &x = at->meshes[0]; origen.clear();
        for (uint32_t i = 0; i < x.vertexCount; i++) {
            const xatlas::Vertex &v = x.vertexArray[i]; origen.push_back(v.xref); m.pos.push_back(pos[v.xref]); m.nor.push_back(nor[v.xref]);
            m.uv.push_back(v.uv[0] / at->width); m.uv.push_back(v.uv[1] / at->height);
        }
        m.idx.assign(x.indexArray, x.indexArray + x.indexCount); xatlas::Destroy(at);

        m.A = A; m.atlas.assign((size_t)A * A * 4, 0); size_t T = m.idx.size() / 3;
        std::atomic<size_t> sig{0}; std::vector<std::thread> hilos; int nh = std::max(1, std::min(6, (int)std::thread::hardware_concurrency()));
        auto tarea = [&] {
            for (size_t t0; (t0 = sig.fetch_add(512)) < T;) for (size_t t = t0; t < std::min(T, t0 + 512); t++) {
                float u[3], v[3]; uint32_t q[3]; for (int i = 0; i < 3; i++) { q[i] = m.idx[t * 3 + i]; u[i] = m.uv[q[i] * 2] * A - 0.5f; v[i] = m.uv[q[i] * 2 + 1] * A - 0.5f; }
                float ar = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]); if (std::abs(ar) < 1e-9f) continue;
                int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]}))), x1 = std::min(A - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
                int y0 = std::max(0, (int)std::floor(std::min({v[0], v[1], v[2]}))), y1 = std::min(A - 1, (int)std::ceil(std::max({v[0], v[1], v[2]})));
                for (int yy = y0; yy <= y1; yy++) for (int xx = x0; xx <= x1; xx++) {
                    float a = ((u[1] - xx) * (v[2] - yy) - (u[2] - xx) * (v[1] - yy)) / ar, b = ((u[2] - xx) * (v[0] - yy) - (u[0] - xx) * (v[2] - yy)) / ar, c = 1 - a - b;
                    if (a < -0.02f || b < -0.02f || c < -0.02f) continue;
                    V3 p = m.pos[q[0]] * a + m.pos[q[1]] * b + m.pos[q[2]] * c, n = unidad(suaves[origen[q[0]]] * a + suaves[origen[q[1]]] * b + suaves[origen[q[2]]] * c);
                    float col[3], f = colorEn(p, n, col), k = suave(bien * 0.5f, bien, f);
                    V3 r = cv[origen[q[0]]] * a + cv[origen[q[1]]] * b + cv[origen[q[2]]] * c;
                    uint8_t *o = &m.atlas[((size_t)yy * A + xx) * 4]; float rr[3] = {r.x, r.y, r.z};
                    for (int h = 0; h < 3; h++) o[h] = (uint8_t)acota(col[h] * k + rr[h] * (1 - k) + 0.5f, 0, 255);
                    o[3] = 255;
                }
            }
        };
        for (int i = 0; i < nh; i++) hilos.emplace_back(tarea); for (auto &h : hilos) h.join();
        // Margen alrededor de cada pieza, para que no asomen costuras al alejarse.
        for (int it = 0; it < 6; it++) {
            std::vector<std::pair<size_t, std::array<uint8_t, 3>>> nuevos;
            for (int y = 0; y < A; y++) for (int xx = 0; xx < A; xx++) { size_t i = ((size_t)y * A + xx) * 4; if (m.atlas[i + 3]) continue; int c = 0, z[3] = {0, 0, 0};
                for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { int X = xx + dx, Y = y + dy; if (X < 0 || Y < 0 || X >= A || Y >= A) continue; const uint8_t *o = &m.atlas[((size_t)Y * A + X) * 4]; if (o[3]) { c++; for (int h = 0; h < 3; h++) z[h] += o[h]; } }
                if (c) nuevos.push_back({i, {(uint8_t)(z[0] / c), (uint8_t)(z[1] / c), (uint8_t)(z[2] / c)}}); }
            for (auto &q : nuevos) { memcpy(&m.atlas[q.first], q.second.data(), 3); m.atlas[q.first + 3] = 255; }
        }
        for (size_t i = 3; i < m.atlas.size(); i += 4) m.atlas[i] = 255;
    }

    void texturizar(MoldeModelo &m) {
        size_t T = idx.size() / 3;
        V3 dir[4] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0}};
        // Mapa de profundidad por vista para saber qué se ve de verdad.
        Mapa prof[4];
        auto proy = [&](int k, V3 p, float &u, float &v, float &d) { v = p.y; if (k < 2) { u = p.x; d = k ? -p.z : p.z; } else { u = p.z; d = k == 2 ? p.x : -p.x; } };
        for (int k = 0; k < 4; k++) {
            if (!V[k].hay) continue;
            Mapa &q = prof[k]; q = Mapa(k < 2 ? NX : NZ, NY, -1e9f);
            for (size_t t = 0; t < T; t++) {
                float u[3], v[3], d[3]; for (int i = 0; i < 3; i++) proy(k, pos[idx[t * 3 + i]], u[i], v[i], d[i]);
                float A = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]); if (std::abs(A) < 1e-6f) continue;
                int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]}))), x1 = std::min(q.W - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
                int y0 = std::max(0, (int)std::floor(std::min({v[0], v[1], v[2]}))), y1 = std::min(q.H - 1, (int)std::ceil(std::max({v[0], v[1], v[2]})));
                for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
                    float a = ((u[1] - x) * (v[2] - y) - (u[2] - x) * (v[1] - y)) / A, b = ((u[2] - x) * (v[0] - y) - (u[0] - x) * (v[2] - y)) / A, c = 1 - a - b;
                    if (a < -1e-3f || b < -1e-3f || c < -1e-3f) continue;
                    q(x, y) = std::max(q(x, y), a * d[0] + b * d[1] + c * d[2]);
                }
            }
        }
        // Tapador con margen: el brazo dibujado no cae justo donde el reconstruido.
        Mapa tapa[4]; int rt = std::max(2, (int)(0.022f * N));
        for (int k = 0; k < 4; k++) if (V[k].hay) {
            Mapa t = prof[k]; tapa[k] = t;
            for (int y = 0; y < t.H; y++) for (int x = 0; x < t.W; x++) { float m = -1e9f; for (int i = -rt; i <= rt; i++) if (x + i >= 0 && x + i < t.W) m = std::max(m, prof[k](x + i, y)); t(x, y) = m; }
            for (int y = 0; y < t.H; y++) for (int x = 0; x < t.W; x++) { float m = -1e9f; for (int i = -rt; i <= rt; i++) if (y + i >= 0 && y + i < t.H) m = std::max(m, t(x, y + i)); tapa[k](x, y) = m; }
        }
        std::vector<std::array<float, 4>> nota(T); std::vector<int8_t> et(T);
        for (size_t t = 0; t < T; t++) {
            V3 n = unidad(nor[idx[t * 3]] + nor[idx[t * 3 + 1]] + nor[idx[t * 3 + 2]]);
            V3 c = (pos[idx[t * 3]] + pos[idx[t * 3 + 1]] + pos[idx[t * 3 + 2]]) * (1 / 3.f);
            int b = n.z >= 0 ? 0 : 1;
            for (int k = 0; k < 4; k++) {
                nota[t][k] = -9; if (!V[k].hay) continue;
                float u, v, d; proy(k, c, u, v, d);
                float s = dot(n, dir[k]) * (k < 2 ? 1.f : 0.66f);
                if (s <= 0) continue;
                float p = prof[k].bil(u, v);
                if ((p > -1e8f && d < p - 2.5f) || d < tapa[k].bil(u, v) - 0.055f * N) s -= 1.2f;   // tapado por otra parte del cuerpo
                nota[t][k] = s;
            }
            nota[t][b] = std::max(nota[t][b], 0.02f);
            // La cara siempre sale de la vista frontal en lo que mira hacia delante.
            if (c.y > J[MOLDE_CUELLO][1] && n.z > 0.35f) nota[t][0] += 0.3f;
            et[t] = (int8_t)(std::max_element(nota[t].begin(), nota[t].end()) - nota[t].begin());
        }
        // Vecinos: etiquetas continuas para que haya pocas costuras.
        std::vector<std::array<int32_t, 3>> vec(T, {-1, -1, -1}); std::unordered_map<uint64_t, int64_t> ar; ar.reserve(T * 2);
        for (size_t t = 0; t < T; t++) for (int e = 0; e < 3; e++) {
            uint32_t a = idx[t * 3 + e], b = idx[t * 3 + (e + 1) % 3]; if (a > b) std::swap(a, b);
            uint64_t c = (uint64_t)a << 32 | b; auto it = ar.find(c);
            if (it == ar.end()) ar[c] = (int64_t)(t * 3 + e);
            else { size_t o = (size_t)it->second; vec[t][e] = (int32_t)(o / 3); vec[o / 3][o % 3] = (int32_t)t; }
        }
        for (int it = 0; it < 12; it++) for (size_t t = 0; t < T; t++) {
            float mx = -99; int b = et[t];
            for (int k = 0; k < 4; k++) if (nota[t][k] > -8) { float s = nota[t][k]; for (int o : vec[t]) if (o >= 0 && et[o] == k) s += 0.13f; if (s > mx) { mx = s; b = k; } }
            et[t] = (int8_t)b;
        }
        hacerAtlas(m);
        std::unordered_map<uint64_t, uint32_t> nv; nv.reserve(pos.size() * 2);
        origen.clear();
        for (size_t t = 0; t < T; t++) for (int i = 0; i < 3; i++) {
            uint32_t a = idx[t * 3 + i]; uint64_t c = (uint64_t)a * 4 + et[t]; auto it = nv.find(c);
            if (it == nv.end()) {
                uint32_t id = (uint32_t)m.pos.size(); nv[c] = id;
                float u, v; uvDe(et[t], pos[a], u, v);
                m.pos.push_back(pos[a]); m.nor.push_back(nor[a]); m.uv.push_back(u); m.uv.push_back(v); origen.push_back(a);
                m.idx.push_back(id);
            } else m.idx.push_back(it->second);
        }
    }
    std::vector<uint32_t> origen;

    // ------------------------------------------------------------ esqueleto

    void esqueleto(MoldeModelo &m) {
        auto P = [&](float x, float y) {
            int xi = (int)acota(std::round(x), 0, NX - 1.f), yi = (int)acota(std::round(y), 0, NY - 1.f);
            if (sF(xi, yi) <= 0) { float md = 1e9f; int bx = xi, by = yi, r = N / 12; for (int j = -r; j <= r; j++) for (int i = -r; i <= r; i++) { int u = xi + i, v = yi + j; if (u < 0 || v < 0 || u >= NX || v >= NY || sF(u, v) <= 0) continue; float d = (float)(i * i + j * j); if (d < md) { md = d; bx = u; by = v; } } xi = bx; yi = by; }
            return V3{x, y, 0.5f * (zf(xi, yi) + zb(xi, yi))}; };
        auto Q = [&](int j) { return P(J[j][0], J[j][1]); };
        V3 cu = Q(MOLDE_CUELLO), hI = Q(MOLDE_HOMBRO_I), hD = Q(MOLDE_HOMBRO_D), cI = Q(MOLDE_CADERA_I), cD = Q(MOLDE_CADERA_D);
        V3 cad = (cI + cD) * 0.5f; cad.y += 0.02f * N; { V3 q = P(cad.x, cad.y); cad.z = q.z; }
        auto esp = [&](float t) { V3 q = cad * (1 - t) + cu * t; q.z = 0.7f * P(q.x, q.y).z + 0.3f * q.z; return q; };
        std::vector<V3> h(NH), f(NH);
        h[0] = cad; h[1] = esp(0.2f); h[2] = esp(0.42f); h[3] = esp(0.66f); h[4] = cu; h[5] = P(cu.x, cu.y + 0.035f * N);
        for (int l = 0; l < 2; l++) {
            int b = l ? 10 : 6, p = l ? 18 : 14, s = l ? MOLDE_HOMBRO_D : MOLDE_HOMBRO_I, c = l ? MOLDE_CADERA_D : MOLDE_CADERA_I;
            V3 ho = l ? hD : hI;
            h[b] = cu * 0.75f + ho * 0.25f; h[b].y = ho.y + 0.3f * (h[b].y - ho.y); h[b + 1] = ho; h[b + 2] = Q(s + 1); h[b + 3] = Q(s + 2);
            h[p] = l ? cD : cI; h[p + 1] = Q(c + 1); h[p + 2] = Q(c + 2);
            // Tobillo hacia el talón; puntera en la parte delantera del pie.
            int yp = pad + (int)(0.015f * N); V3 t = P(h[p + 2].x, (float)yp);
            int xi = (int)acota(std::round(t.x), 0, NX - 1.f); float za = zb(xi, yp), zd = zf(xi, yp);
            h[p + 2].z = za + 0.28f * (zd - za); h[p + 3] = V3{t.x, (float)yp, za + 0.72f * (zd - za)};
            f[b + 3] = h[b + 3] + (h[b + 3] - h[b + 2]) * 0.55f; f[p + 3] = V3{t.x, (float)yp, zd - 1.f};
            f[b] = h[b + 1]; f[b + 1] = h[b + 2]; f[b + 2] = h[b + 3]; f[p] = h[p + 1]; f[p + 1] = h[p + 2]; f[p + 2] = h[p + 3];
        }
        for (int i = 0; i < 5; i++) f[i] = h[i + 1]; f[5] = V3{h[5].x, (float)(pad + N) - 0.02f * N, h[5].z};

        // Pesos por distancia a cada hueso recorriendo el interior: la mano no arrastra la cadera.
        const int S = 2; int gx = NX / S + 1, gy = NY / S + 1, gz = NZ / S + 1;
        std::vector<int32_t> cel((size_t)gx * gy * gz, -1); std::vector<int32_t> lista;
        auto G = [&](int x, int y, int z) { return ((size_t)z * gy + y) * gx + x; };
        for (int z = 0; z < gz; z++) for (int y = 0; y < gy; y++) for (int x = 0; x < gx; x++) {
            float mx = -9; for (int k = 0; k < 8; k++) { int u = x * S + (k & 1), v = y * S + (k >> 1 & 1), w = z * S + (k >> 2 & 1); if (u < NX && v < NY && w < NZ) mx = std::max(mx, F(u, v, w)); }
            if (mx > -0.2f) { cel[G(x, y, z)] = (int32_t)lista.size(); lista.push_back((int32_t)G(x, y, z)); }
        }
        auto cercana = [&](V3 p) -> int32_t {
            int x = (int)(p.x / S), y = (int)(p.y / S), z = (int)(p.z / S); float md = 1e9f; int32_t b = -1;
            for (int r = 0; r <= 6 && b < 0; r++) for (int k = -r; k <= r; k++) for (int j = -r; j <= r; j++) for (int i = -r; i <= r; i++) {
                int u = x + i, v = y + j, w = z + k; if (u < 0 || v < 0 || w < 0 || u >= gx || v >= gy || w >= gz) continue;
                int32_t c = cel[G(u, v, w)]; if (c < 0) continue; float d = (float)(i * i + j * j + k * k); if (d < md) { md = d; b = c; } }
            return b; };
        std::vector<int32_t> cv(m.pos.size()); for (size_t i = 0; i < cv.size(); i++) cv[i] = cercana(m.pos[i]);
        std::vector<std::vector<float>> D(NH, std::vector<float>(m.pos.size(), 1e6f));
        std::vector<float> d(lista.size()); using E = std::pair<float, int32_t>;
        for (int b = 0; b < NH; b++) {
            std::fill(d.begin(), d.end(), 1e6f); std::priority_queue<E, std::vector<E>, std::greater<E>> q;
            int n = std::max(1, (int)(largo(f[b] - h[b]) / 1.5f));
            for (int i = 0; i <= n; i++) { int32_t c = cercana(h[b] + (f[b] - h[b]) * ((float)i / n)); if (c >= 0 && d[c] > 0) { d[c] = 0; q.push({0, c}); } }
            while (!q.empty()) {
                auto [k, c] = q.top(); q.pop(); if (k > d[c]) continue;
                int32_t g = lista[c]; int x = g % gx, y = g / gx % gy, z = g / gx / gy;
                for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                    int u = x + dx, v = y + dy, w = z + dz; if (u < 0 || v < 0 || w < 0 || u >= gx || v >= gy || w >= gz) continue;
                    int32_t o = cel[G(u, v, w)]; if (o < 0) continue; float nd = k + std::sqrt((float)(dx * dx + dy * dy + dz * dz)); if (nd < d[o]) { d[o] = nd; q.push({nd, o}); } }
            }
            for (size_t i = 0; i < cv.size(); i++) if (cv[i] >= 0) D[b][i] = d[cv[i]];
            // Una pierna nunca mueve la otra, aunque casi se toquen.
            if (b >= 14) for (size_t i = 0; i < cv.size(); i++) {
                float l = lineaPiernas[(int)acota(m.pos[i].y, 0, NY - 1.f)];
                if (std::isnan(l)) continue;
                if ((b < 18) == (m.pos[i].x < l)) { D[b][i] = 1e6f; continue; }
                V3 q = f[b] - h[b], r = m.pos[i] - h[b]; float t = acota(dot(r, q) / std::max(1e-6f, dot(q, q)), 0, 1);
                D[b][i] = std::min(D[b][i], 1.25f * largo(r - q * t) / S);
            }
        }
        m.jv.assign(m.pos.size() * 4, 0); m.pv.assign(m.pos.size() * 4, 0);
        for (size_t i = 0; i < m.pos.size(); i++) {
            std::pair<float, int> w[NH];
            for (int b = 0; b < NH; b++) { float x = D[b][i] + 0.7f; w[b] = {1 / (x * x * x * x), b}; }
            std::partial_sort(w, w + 4, w + NH, [](auto &a, auto &b) { return a.first > b.first; });
            float t = 0; for (int k = 0; k < 4; k++) { if (w[k].first < w[0].first * 0.02f) w[k].first = 0; t += w[k].first; }
            for (int k = 0; k < 4; k++) { m.jv[i * 4 + k] = w[k].first > 0 ? (uint16_t)w[k].second : 0; m.pv[i * 4 + k] = w[k].first / t; }
        }
        m.hueso = h; m.padre.assign(PADRES, PADRES + NH);
    }

    void aMetros(MoldeModelo &m) {
        float s = op.altura / N;
        auto c = [&](V3 p) { return V3{(p.x - cx) * s, (p.y - pad) * s, (p.z - cz) * s}; };
        for (auto &p : m.pos) p = c(p);
        for (auto &p : m.hueso) p = c(p);
        m.altura = op.altura;
    }
};
} // namespace

static MoldeModelo *construye(const MoldeVista *vs, int32_t n, const float *puntos, const MoldeRelieve *rel, int32_t nr, const MoldeCampo *campo, MoldeOpciones op) {
    if (op.altura <= 0) op.altura = 1.75f;
    auto c = std::make_unique<Constructor>(); c->op = op;
    if (!c->preparar(vs, n, puntos)) return nullptr;
    c->siluetas(); c->perfilLateral(); c->zonaBrazos(); c->relieveBase();
    for (int i = 0; i < nr; i++) c->aplicarRelieve(rel[i]);
    if (!campo || !c->usarCampo(*campo)) { if (campo) return nullptr; c->volumen(); }
    c->mallar(); if (c->conCampo) c->ajustarAContornos();
    c->simplificar();
    if (c->idx.empty()) return nullptr;
    c->vistasQueFaltan();
    auto m = std::make_unique<MoldeModelo>();
    c->hornear(*m);
    if (m->idx.empty()) c->texturizar(*m);
    if (op.esqueleto) c->esqueleto(*m);
    c->aMetros(*m);
    return m.release();
}

MoldeModelo *molde_crear(const MoldeVista *vs, int32_t n, const float *puntos, const MoldeRelieve *rel, int32_t nr, MoldeOpciones op) { return construye(vs, n, puntos, rel, nr, nullptr, op); }
MoldeModelo *molde_crear_con_campo(const MoldeVista *vs, int32_t n, const float *puntos, MoldeCampo campo, MoldeOpciones op) { return construye(vs, n, puntos, nullptr, 0, &campo, op); }
MoldeMalla molde_malla(const MoldeModelo *m) {
    return {(int32_t)m->pos.size(), (int32_t)m->idx.size(), &m->pos[0].x, &m->nor[0].x, m->uv.data(), m->idx.data(), m->A, m->atlas.data(),
            (int32_t)m->hueso.size(), m->hueso.empty() ? nullptr : &m->hueso[0].x, m->padre.data(), m->jv.data(), m->pv.data()};
}
void molde_liberar(MoldeModelo *m) { delete m; }

int32_t molde_guardar_glb(const MoldeModelo *m, const char *ruta) {
    std::string bin, vistas, acc; int nv = 0, na = 0; char b[512];
    auto vista = [&](const void *p, size_t n, int destino) { while (bin.size() % 4) bin.push_back(0); size_t o = bin.size(); bin.append((const char *)p, n);
        snprintf(b, sizeof b, "%s{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu", nv ? "," : "", o, n); vistas += b; if (destino) { snprintf(b, sizeof b, ",\"target\":%d", destino); vistas += b; } vistas += "}"; return nv++; };
    auto acceso = [&](int v, int tipo, size_t n, const char *forma, const std::string &extra = "") { snprintf(b, sizeof b, "%s{\"bufferView\":%d,\"componentType\":%d,\"count\":%zu,\"type\":\"%s\"", na ? "," : "", v, tipo, n, forma); acc += b; acc += extra + "}"; return na++; };
    size_t V = m->pos.size(); V3 lo = m->pos[0], hi = lo;
    for (auto &p : m->pos) { lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)}; hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)}; }
    snprintf(b, sizeof b, ",\"min\":[%.9g,%.9g,%.9g],\"max\":[%.9g,%.9g,%.9g]", lo.x, lo.y, lo.z, hi.x, hi.y, hi.z); std::string mm = b;
    int aP = acceso(vista(m->pos.data(), V * 12, 34962), 5126, V, "VEC3", mm), aN = acceso(vista(m->nor.data(), V * 12, 34962), 5126, V, "VEC3"), aU = acceso(vista(m->uv.data(), V * 8, 34962), 5126, V, "VEC2");
    int aI = acceso(vista(m->idx.data(), m->idx.size() * 4, 34963), 5125, m->idx.size(), "SCALAR");
    std::string jpg; std::vector<uint8_t> rgb((size_t)m->A * m->A * 3); for (size_t i = 0; i < (size_t)m->A * m->A; i++) memcpy(&rgb[i * 3], &m->atlas[i * 4], 3);
    stbi_write_jpg_to_func([](void *c, void *d, int n) { ((std::string *)c)->append((const char *)d, (size_t)n); }, &jpg, m->A, m->A, 3, rgb.data(), 93);
    int vI = vista(jpg.data(), jpg.size(), 0);
    std::string nodos, piel, atr; size_t K = m->hueso.size();
    snprintf(b, sizeof b, "\"POSITION\":%d,\"NORMAL\":%d,\"TEXCOORD_0\":%d", aP, aN, aU); atr = b;
    if (K) {
        int aJ = acceso(vista(m->jv.data(), V * 8, 34962), 5123, V, "VEC4"), aW = acceso(vista(m->pv.data(), V * 16, 34962), 5126, V, "VEC4");
        std::vector<float> ib(K * 16, 0.f); for (size_t i = 0; i < K; i++) { float *q = &ib[i * 16]; q[0] = q[5] = q[10] = q[15] = 1; q[12] = -m->hueso[i].x; q[13] = -m->hueso[i].y; q[14] = -m->hueso[i].z; }
        int aB = acceso(vista(ib.data(), K * 64, 0), 5126, K, "MAT4");
        snprintf(b, sizeof b, ",\"JOINTS_0\":%d,\"WEIGHTS_0\":%d", aJ, aW); atr += b;
        snprintf(b, sizeof b, ",\"skins\":[{\"inverseBindMatrices\":%d,\"skeleton\":1,\"joints\":[", aB); piel = b;
        nodos = "{\"name\":\"Personaje\",\"mesh\":0,\"skin\":0}";
        for (size_t i = 0; i < K; i++) {
            V3 t = m->hueso[i]; if (m->padre[i] >= 0) t = t - m->hueso[m->padre[i]];
            snprintf(b, sizeof b, ",{\"name\":\"%s\",\"translation\":[%.7g,%.7g,%.7g]", NOMBRES[i], t.x, t.y, t.z); nodos += b;
            std::string h; for (size_t j = 0; j < K; j++) if (m->padre[j] == (int)i) { h += (h.empty() ? "" : ",") + std::to_string(j + 1); }
            if (!h.empty()) nodos += ",\"children\":[" + h + "]"; nodos += "}"; piel += (i ? "," : "") + std::to_string(i + 1);
        }
        piel += "]}]";
    } else nodos = "{\"name\":\"Personaje\",\"mesh\":0}";
    while (bin.size() % 4) bin.push_back(0);
    std::string j = "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Molde3D\"},\"scene\":0,\"scenes\":[{\"nodes\":[0" + std::string(K ? ",1" : "") + "]}],\"nodes\":[" + nodos + "],\"meshes\":[{\"name\":\"Personaje\",\"primitives\":[{\"attributes\":{" + atr + "},\"indices\":" + std::to_string(aI) + ",\"material\":0}]}]" + piel
        + ",\"materials\":[{\"name\":\"Piel\",\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0,\"roughnessFactor\":0.85}}],\"textures\":[{\"source\":0,\"sampler\":0}],\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":33071,\"wrapT\":33071}],\"images\":[{\"bufferView\":" + std::to_string(vI) + ",\"mimeType\":\"image/jpeg\"}],\"accessors\":[" + acc + "],\"bufferViews\":[" + vistas + "],\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}]}";
    while (j.size() % 4) j += ' ';
    FILE *fp = fopen(ruta, "wb"); if (!fp) return 0;
    uint32_t cab[5] = {0x46546C67, 2, (uint32_t)(28 + j.size() + bin.size()), (uint32_t)j.size(), 0x4E4F534A}, c2[2] = {(uint32_t)bin.size(), 0x004E4942};
    size_t ok = fwrite(cab, 4, 5, fp); ok += fwrite(j.data(), 1, j.size(), fp); ok += fwrite(c2, 4, 2, fp); ok += fwrite(bin.data(), 1, bin.size(), fp);
    return fclose(fp) == 0 && ok == 7 + j.size() + bin.size();
}
