// Preparación de la imagen: fondo, separación de la hoja en vistas, papeles y articulaciones.
#include "interno.hpp"
#include <queue>

using namespace molde;

// ---------------------------------------------------------------- fondo liso

int32_t molde_quitar_fondo(uint8_t *p, int32_t W, int32_t H) {
    if (W < 8 || H < 8) return 0;
    // ¿Ya trae transparencia?
    size_t transp = 0;
    for (int64_t i = 0; i < (int64_t)W * H; i++) transp += p[i * 4 + 3] < 32;
    if (transp > (size_t)W * H / 20) return 1;

    // Color del borde: mediana por canal, y comprobar que el borde es uniforme.
    std::vector<uint8_t> c[3];
    auto borde = [&](int x, int y) { for (int k = 0; k < 3; k++) c[k].push_back(p[(y * (int64_t)W + x) * 4 + k]); };
    for (int x = 0; x < W; x++) { borde(x, 0); borde(x, H - 1); }
    for (int y = 0; y < H; y++) { borde(0, y); borde(W - 1, y); }
    int med[3];
    for (int k = 0; k < 3; k++) {
        auto v = c[k];
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        med[k] = v[v.size() / 2];
    }
    size_t raros = 0;
    for (size_t i = 0; i < c[0].size(); i++) {
        int d = std::max({std::abs(c[0][i] - med[0]), std::abs(c[1][i] - med[1]), std::abs(c[2][i] - med[2])});
        raros += d > 40;
    }
    if (raros > c[0].size() * 12 / 100) return 0;

    // Relleno desde el borde. Admite degradados suaves: compara con el vecino y con el borde.
    std::vector<uint8_t> fondo((size_t)W * H, 0);
    std::vector<int32_t> pila;
    auto dif = [&](int32_t a, const int *q) {
        const uint8_t *s = p + (size_t)a * 4;
        return std::max({std::abs(s[0] - q[0]), std::abs(s[1] - q[1]), std::abs(s[2] - q[2])});
    };
    auto prueba = [&](int32_t i, const int *vecino) {
        if (fondo[i]) return;
        int dm = dif(i, med);
        if (dm <= 16 || (dm <= 48 && dif(i, vecino) <= 4)) { fondo[i] = 1; pila.push_back(i); }
    };
    for (int x = 0; x < W; x++) { prueba(x, med); prueba((H - 1) * W + x, med); }
    for (int y = 0; y < H; y++) { prueba(y * W, med); prueba(y * W + W - 1, med); }
    while (!pila.empty()) {
        int32_t i = pila.back(); pila.pop_back();
        int q[3] = {p[(size_t)i * 4], p[(size_t)i * 4 + 1], p[(size_t)i * 4 + 2]};
        int x = i % W, y = i / W;
        if (x > 0) prueba(i - 1, q);
        if (x < W - 1) prueba(i + 1, q);
        if (y > 0) prueba(i - W, q);
        if (y < H - 1) prueba(i + W, q);
    }
    // Con un fondo de color vivo (croma) se puede ser más tolerante sin comerse la ropa.
    const bool croma = std::max({med[0], med[1], med[2]}) - std::min({med[0], med[1], med[2]}) > 90;
    const int tolHueco = croma ? 45 : 8;
    // Huecos cerrados del color exacto del fondo (entre brazo y cuerpo, entre piernas),
    // solo si son grandes, para no agujerear ojos o ropa del mismo color.
    std::vector<uint8_t> visto(fondo);
    size_t minimo = std::max<size_t>(60, (size_t)W * H / 6000);
    for (int32_t s = 0; s < W * H; s++) {
        if (visto[s] || dif(s, med) > tolHueco) continue;
        std::vector<int32_t> reg{s};
        visto[s] = 1;
        for (size_t k = 0; k < reg.size(); k++) {
            int32_t i = reg[k]; int x = i % W, y = i / W;
            int32_t v[4] = {x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y > 0 ? i - W : -1, y < H - 1 ? i + W : -1};
            for (int32_t j : v) if (j >= 0 && !visto[j] && dif(j, med) <= tolHueco) { visto[j] = 1; reg.push_back(j); }
        }
        if (reg.size() >= minimo) for (int32_t i : reg) fondo[i] = 1;
    }
    if (croma) {   // pelar el borde teñido: píxeles que son mezcla de figura y fondo
        float g = (med[0] + med[1] + med[2]) / 3.f, u[3], n = 0;
        for (int k = 0; k < 3; k++) { u[k] = med[k] - g; n += u[k] * u[k]; }
        auto tinte = [&](int32_t i) { const uint8_t *q = p + (size_t)i * 4; float m = (q[0] + q[1] + q[2]) / 3.f; return ((q[0] - m) * u[0] + (q[1] - m) * u[1] + (q[2] - m) * u[2]) / n; };
        int pasos = std::max(2, std::min(W, H) / 400);
        for (int t = 0; t < pasos; t++) {
            std::vector<int32_t> fuera;
            for (int y = 1; y < H - 1; y++) for (int x = 1; x < W - 1; x++) { int32_t i = y * W + x; if (!fondo[i] && (fondo[i - 1] || fondo[i + 1] || fondo[i - W] || fondo[i + W]) && tinte(i) > 0.3f) fuera.push_back(i); }
            for (int32_t i : fuera) fondo[i] = 1;
        }
    }
    size_t dentro = 0;
    for (int64_t i = 0; i < (int64_t)W * H; i++) dentro += !fondo[i];
    if (dentro < (size_t)W * H / 200) return 0;
    for (int64_t i = 0; i < (int64_t)W * H; i++) p[i * 4 + 3] = fondo[i] ? 0 : 255;
    return 1;
}

// ---------------------------------------------------------------- separar la hoja

namespace {
struct Comp { int x0, y0, x1, y1; int64_t area; };

std::vector<int32_t> componentes(const uint8_t *p, int W, int H, std::vector<Comp> &cs) {
    std::vector<int32_t> et((size_t)W * H, -1);
    std::vector<int32_t> pila;
    for (int32_t s = 0; s < W * H; s++) {
        if (et[s] >= 0 || p[(size_t)s * 4 + 3] < 128) continue;
        int id = (int)cs.size();
        Comp c{W, H, 0, 0, 0};
        et[s] = id; pila.push_back(s);
        while (!pila.empty()) {
            int32_t i = pila.back(); pila.pop_back();
            int x = i % W, y = i / W;
            c.x0 = std::min(c.x0, x); c.x1 = std::max(c.x1, x + 1);
            c.y0 = std::min(c.y0, y); c.y1 = std::max(c.y1, y + 1);
            c.area++;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                int u = x + dx, v = y + dy;
                if (u < 0 || v < 0 || u >= W || v >= H) continue;
                int32_t j = v * W + u;
                if (et[j] < 0 && p[(size_t)j * 4 + 3] >= 128) { et[j] = id; pila.push_back(j); }
            }
        }
        cs.push_back(c);
    }
    return et;
}
}

int32_t molde_separar_hoja(const uint8_t *p, int32_t W, int32_t H, MoldeCaja *out, int32_t max) {
    std::vector<Comp> cs;
    componentes(p, W, H, cs);
    int altoMax = 0;
    for (auto &c : cs) if (c.area > (int64_t)(c.y1 - c.y0) * (c.y1 - c.y0) / 40) altoMax = std::max(altoMax, c.y1 - c.y0);
    if (!altoMax) return 0;
    std::vector<Comp> fig;
    for (auto &c : cs) {
        int h = c.y1 - c.y0;
        // Cuerpo entero: alto parecido al de la figura mayor. Deja fuera caras sueltas, textos y paletas.
        if (h >= altoMax * 0.72 && c.area > (int64_t)h * h / 40) fig.push_back(c);
    }
    // Trozos sueltos (pelo, accesorios) que caen dentro de la caja de una figura.
    for (auto &c : cs) {
        if (c.area < 30) continue;
        for (auto &f : fig) {
            if (c.x0 == f.x0 && c.y0 == f.y0 && c.x1 == f.x1 && c.y1 == f.y1) break;
            int cx = (c.x0 + c.x1) / 2, cy = (c.y0 + c.y1) / 2, m = altoMax / 40;
            if (cx >= f.x0 && cx < f.x1 && cy >= f.y0 - m && cy < f.y1 + m && c.y1 - c.y0 < altoMax / 2) {
                f.y0 = std::min(f.y0, std::max(c.y0, f.y0 - m)); f.y1 = std::max(f.y1, std::min(c.y1, f.y1 + m));
                break;
            }
        }
    }
    std::sort(fig.begin(), fig.end(), [](const Comp &a, const Comp &b) { return a.x0 + a.x1 < b.x0 + b.x1; });
    int n = 0;
    for (auto &f : fig) {
        if (n >= max) break;
        out[n++] = {f.x0, f.y0, f.x1 - f.x0, f.y1 - f.y0};
    }
    return n;
}

void molde_extraer(const uint8_t *p, int32_t W, int32_t H, MoldeCaja c, uint8_t *o) {
    std::vector<Comp> cs;
    auto et = componentes(p, W, H, cs);
    // La figura es el componente con más píxeles dentro de la caja.
    std::vector<int64_t> cuenta(cs.size(), 0);
    auto dentro = [&](int x, int y) { return x >= 0 && y >= 0 && x < W && y < H; };
    for (int y = c.y; y < c.y + c.h; y++) for (int x = c.x; x < c.x + c.w; x++)
        if (dentro(x, y) && et[(size_t)y * W + x] >= 0) cuenta[et[(size_t)y * W + x]]++;
    int mejor = -1;
    for (size_t i = 0; i < cs.size(); i++) if (cuenta[i] && (mejor < 0 || cuenta[i] > cuenta[mejor])) mejor = (int)i;
    for (int y = 0; y < c.h; y++) for (int x = 0; x < c.w; x++) {
        uint8_t *d = o + ((size_t)y * c.w + x) * 4;
        int u = x + c.x, v = y + c.y;
        if (!dentro(u, v)) { d[0] = d[1] = d[2] = d[3] = 0; continue; }
        size_t i = (size_t)v * W + u;
        memcpy(d, p + i * 4, 4);
        int e = et[i];
        // De otro componente solo se queda si está casi entero dentro de la caja.
        if (e >= 0 && e != mejor && cuenta[e] < cs[e].area * 9 / 10) d[3] = 0;
    }
}

// ---------------------------------------------------------------- papeles

namespace {
struct Silueta {
    int W = 0, H = 0, N = 200;       // N filas normalizadas en altura
    std::vector<float> a, b;         // extremos por fila, en unidades de altura, centrados en la caja
    float ancho = 0;                 // ancho / alto
    float simetria = 0;              // 1 = simétrica
    float mira = 0;                  // >0 mira a la derecha de la imagen, <0 a la izquierda
};

Silueta medir(const MoldeVista &v) {
    Silueta s;
    Mascara m(v);
    if (!m.valida()) return s;
    float h = (float)(m.y1 - m.y0), cx = 0.5f * (m.x0 + m.x1);
    s.ancho = (m.x1 - m.x0) / h;
    double inter = 0, uni = 0;
    for (int y = m.y0; y < m.y1; y++) for (int x = m.x0; x < m.x1; x++) {
        bool p = m.en(x, y), q = m.en(m.x0 + m.x1 - 1 - x, y);
        inter += p && q; uni += p || q;
    }
    s.simetria = (float)(inter / std::max(1.0, uni));
    auto centro = [&](float f0, float f1) {
        double sx = 0, n = 0;
        for (int y = m.y0 + (int)(f0 * h); y < m.y0 + (int)(f1 * h) && y < m.y1; y++)
            for (int x = m.x0; x < m.x1; x++) if (m.en(x, y)) { sx += x; n++; }
        return n > 0 ? (float)(sx / n) : cx;
    };
    // La punta del pie sobresale hacia donde mira.
    s.mira = (centro(0.965f, 1.0f) - centro(0.80f, 0.90f)) / h;
    s.H = m.y1 - m.y0;
    return s;
}

// Contraste interior de la zona de la cara: la frontal tiene ojos y boca; la nuca, no.
float detalleCara(const MoldeVista &v) {
    Mascara m(v);
    if (!m.valida()) return 0;
    int h = m.y1 - m.y0;
    int y0 = m.y0 + h * 3 / 100, y1 = m.y0 + h * 13 / 100;
    double sx = 0, n = 0;
    for (int y = y0; y < y1; y++) for (int x = m.x0; x < m.x1; x++) if (m.en(x, y)) { sx += x; n++; }
    if (n < 10) return 0;
    int cx = (int)(sx / n), r = std::max(2, h * 3 / 100);
    int paso = std::max(1, h / 250);
    double g = 0, k = 0;
    auto lum = [&](int x, int y) { const uint8_t *q = v.rgba + ((size_t)y * v.ancho + x) * 4; return 0.3 * q[0] + 0.59 * q[1] + 0.11 * q[2]; };
    for (int y = y0; y < y1 - paso; y++) for (int x = cx - r; x < cx + r; x++)
        if (x > 0 && x + paso < v.ancho && m.en(x, y) && m.en(x + paso, y) && m.en(x, y + paso)) {
            g += std::abs(lum(x + paso, y) - lum(x, y)) + std::abs(lum(x, y + paso) - lum(x, y)); k++;
        }
    return k > 0 ? (float)(g / k) : 0;
}
}

void molde_proponer_papeles(const MoldeVista *v, int32_t n, int32_t *papel) {
    std::vector<Silueta> s;
    for (int i = 0; i < n; i++) { s.push_back(medir(v[i])); papel[i] = -1; }
    if (n == 1) { papel[0] = MOLDE_FRENTE; return; }
    // Frente y espalda: las dos siluetas anchas y simétricas.
    std::vector<int> ord(n);
    for (int i = 0; i < n; i++) ord[i] = i;
    auto nota = [&](int i) { return s[i].ancho * (0.4f + s[i].simetria); };
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return nota(a) > nota(b); });
    int a = ord[0], b = -1;
    if (nota(ord[1]) > nota(a) * 0.72f) b = ord[1];
    if (b >= 0) {
        float da = detalleCara(v[a]), db = detalleCara(v[b]);
        // Si la cara no lo deja claro, lo habitual en una hoja es que el frente vaya antes.
        bool aEsFrente = da > db * 1.4f + 1 ? true : db > da * 1.4f + 1 ? false : a < b;
        papel[aEsFrente ? a : b] = MOLDE_FRENTE;
        papel[aEsFrente ? b : a] = MOLDE_ESPALDA;
    } else papel[a] = MOLDE_FRENTE;
    bool hayI = false, hayD = false;
    for (int i = 0; i < n; i++) if (papel[i] < 0) {
        int q = s[i].mira < 0 ? MOLDE_LADO_IZQ : MOLDE_LADO_DER;
        if (q == MOLDE_LADO_IZQ ? hayI : hayD) { if (hayI && hayD) continue; q = q == MOLDE_LADO_IZQ ? MOLDE_LADO_DER : MOLDE_LADO_IZQ; }
        (q == MOLDE_LADO_IZQ ? hayI : hayD) = true;
        papel[i] = q;   // las que sobran se quedan en -1 y se ignoran
    }
}

// ---------------------------------------------------------------- articulaciones

int32_t molde_proponer_puntos(MoldeVista v, float *xy) {
    Mascara m(v);
    if (!m.valida()) return 0;
    // Trabajo en una rejilla pequeña de 200 filas.
    const int H = 200;
    float esc = (float)(m.y1 - m.y0) / H;
    int W = std::max(8, (int)std::ceil((m.x1 - m.x0) / esc)) + 2;
    std::vector<uint8_t> g((size_t)W * H, 0);
    auto G = [&](int x, int y) -> bool { return x >= 0 && y >= 0 && x < W && y < H && g[(size_t)y * W + x]; };
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++)
        g[(size_t)y * W + x] = m.en((int)(m.x0 + (x - 1 + 0.5f) * esc), (int)(m.y0 + (y + 0.5f) * esc));
    auto dist = edt2(g, W, H, true);

    struct Seg { int a, b; };
    auto segs = [&](int y) {
        std::vector<Seg> r;
        for (int x = 0; x < W; x++) if (G(x, y) && !G(x - 1, y)) { int e = x; while (G(e, y)) e++; if (e - x >= 2) r.push_back({x, e}); x = e; }
        return r;
    };
    auto central = [&](int y, float cx) {
        auto r = segs(y); Seg z{-1, -1}; float md = 1e9;
        for (auto &q : r) { float d = cx < q.a ? q.a - cx : cx > q.b ? cx - q.b : 0; if (d < md) { md = d; z = q; } }
        return z;
    };
    // Eje: centro de la cabeza.
    double sx = 0, sn = 0;
    for (int y = 2; y < H / 10; y++) for (int x = 0; x < W; x++) if (G(x, y)) { sx += x; sn++; }
    float cx = sn > 0 ? (float)(sx / sn) : W * 0.5f;
    // Cuello: fila más estrecha entre el 9 % y el 24 % de la altura.
    int yc = H * 15 / 100; float mw = 1e9;
    for (int y = H * 9 / 100; y < H * 24 / 100; y++) {
        Seg q = central(y, cx);
        if (q.a >= 0 && q.b - q.a < mw - 0.5f) { mw = (float)(q.b - q.a); yc = y; }
    }
    Seg qc = central(yc, cx); if (qc.a >= 0) cx = 0.5f * (qc.a + qc.b);
    // Entrepierna: subiendo desde los pies, primera fila en la que el centro vuelve a estar lleno de forma estable.
    int ye = H * 53 / 100;
    for (int y = H * 92 / 100; y > H * 35 / 100; y--) {
        if (G((int)cx, y) && G((int)cx, y - 3) && G((int)cx, y - 6)) {
            bool abajo = false; for (int k = y + 1; k < std::min(H, y + 12); k++) abajo |= !G((int)cx, k);
            if (abajo) { ye = y; break; }
        }
    }
    if (ye > H * 60 / 100) ye = H * 53 / 100;   // falda larga, abrigo o piernas juntas
    int yh = std::min(H - 1, yc + H * 4 / 100);

    auto pon = [&](int j, float x, float y) {
        xy[j * 2] = (m.x0 + (x - 1 + 0.5f) * esc) / v.ancho;
        xy[j * 2 + 1] = (m.y0 + (y + 0.5f) * esc) / v.alto;
    };
    auto centrar = [&](float &x, float &y, int r) {   // al centro del miembro
        float md = -1; int bx = (int)x, by = (int)y;
        for (int j = -r; j <= r; j++) for (int i = -r; i <= r; i++) {
            int u = (int)x + i, w = (int)y + j;
            if (!G(u, w)) continue;
            float d = dist[(size_t)w * W + u] - 0.12f * std::sqrt((float)(i * i + j * j));
            if (d > md) { md = d; bx = u; by = w; }
        }
        x = (float)bx; y = (float)by;
    };
    pon(MOLDE_CABEZA, cx, yc * 0.45f);
    pon(MOLDE_CUELLO, cx, (float)yc);

    // Medio ancho del tronco: a media altura entre hombros y entrepierna.
    float medio = H * 0.09f;
    { std::vector<float> ws; for (int y = yh + (ye - yh) / 3; y < ye - 4; y++) { auto r = segs(y); if (r.size() >= 3) { Seg q = central(y, cx); ws.push_back((q.b - q.a) * 0.5f); } }
      if (!ws.empty()) { std::nth_element(ws.begin(), ws.begin() + ws.size() / 2, ws.end()); medio = std::min(ws[ws.size() / 2], H * 0.13f); } }

    // Distancia geodésica desde el cuello: la mano es el punto lateral más lejano por encima de las rodillas.
    std::vector<float> geo((size_t)W * H, 1e9f);
    std::vector<int32_t> ant((size_t)W * H, -1);
    using P = std::pair<float, int32_t>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> cola;
    int32_t s0 = yh * W + (int)cx;
    if (!g[s0]) s0 = yc * W + (int)cx;
    geo[s0] = 0; cola.push({0, s0});
    while (!cola.empty()) {
        auto [d, i] = cola.top(); cola.pop();
        if (d > geo[i]) continue;
        int x = i % W, y = i / W;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) if ((dx || dy) && G(x + dx, y + dy)) {
            int32_t j = (y + dy) * W + x + dx;
            float nd = d + std::sqrt((float)(dx * dx + dy * dy)) * (1.0f + 1.5f / (1.0f + dist[j]));
            if (nd < geo[j]) { geo[j] = nd; ant[j] = i; cola.push({nd, j}); }
        }
    }
    for (int lado = 0; lado < 2; lado++) {
        float sg = lado == 0 ? 1.f : -1.f;
        int jh = lado == 0 ? MOLDE_HOMBRO_I : MOLDE_HOMBRO_D;
        float hx = cx + sg * medio * 0.95f, hy = (float)yh + H * 0.015f;
        int32_t mano = -1; float mx = -1;
        for (int y = yc; y < H * 66 / 100; y++) for (int x = 0; x < W; x++) {
            float lx = sg * (x - cx);
            if (lx < medio * 1.15f || !G(x, y)) continue;
            float d = geo[(size_t)y * W + x];
            if (d < 1e8f && d > mx) { mx = d; mano = y * W + x; }
        }
        float tx, ty;
        if (mano >= 0) { tx = (float)(mano % W); ty = (float)(mano / W); }
        else { tx = cx + sg * medio * 1.1f; ty = hy + H * 0.36f; }
        // Codo y muñeca sobre la recta hombro-mano, llevados al centro del brazo.
        float ex = hx + (tx - hx) * 0.43f, ey = hy + (ty - hy) * 0.43f;
        float wx = hx + (tx - hx) * 0.79f, wy = hy + (ty - hy) * 0.79f;
        centrar(ex, ey, 5); centrar(wx, wy, 4);
        pon(jh, hx, hy); pon(jh + 1, ex, ey); pon(jh + 2, wx, wy);

        int jc = lado == 0 ? MOLDE_CADERA_I : MOLDE_CADERA_D;
        auto pierna = [&](int y) {
            float mejor = cx + sg * medio * 0.5f; float md = 1e9;
            for (auto &q : segs(y)) {
                float a = (float)q.a, b = (float)q.b;
                if (sg > 0) a = std::max(a, cx); else b = std::min(b, cx);
                if (b - a < 2) continue;
                float c = 0.5f * (a + b), d = std::abs(c - (cx + sg * medio * 0.55f));
                if (d < md) { md = d; mejor = c; }
            }
            return mejor;
        };
        int yk = ye + (H * 95 / 100 - ye) / 2;
        yk -= H / 100;
        pon(jc, cx + sg * medio * 0.52f, ye - H * 0.035f);
        pon(jc + 1, pierna(yk), (float)yk);
        pon(jc + 2, pierna(H * 94 / 100), H * 0.945f);
    }
    return 1;
}
