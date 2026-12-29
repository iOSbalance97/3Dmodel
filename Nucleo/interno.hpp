#pragma once
#include "molde.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace molde {

struct V3 { float x = 0, y = 0, z = 0; };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cruz(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float largo(V3 a) { return std::sqrt(dot(a, a)); }
inline V3 unidad(V3 a) { float l = largo(a); return l > 1e-12f ? a * (1 / l) : V3{0, 0, 1}; }
inline float acota(float v, float a, float b) { return v < a ? a : v > b ? b : v; }
inline float suave(float a, float b, float x) { float t = acota((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }

struct Mascara {
    const MoldeVista v;
    int x0, y0, x1, y1;
    explicit Mascara(const MoldeVista &q) : v(q), x0(q.ancho), y0(q.alto), x1(0), y1(0) {
        // Ignora motas: una fila o columna cuenta con al menos 2 píxeles.
        std::vector<int> col(q.ancho, 0);
        for (int y = 0; y < q.alto; y++) {
            int n = 0;
            for (int x = 0; x < q.ancho; x++) if (en(x, y)) { n++; col[x]++; }
            if (n >= 2) { y0 = std::min(y0, y); y1 = y + 1; }
        }
        for (int x = 0; x < q.ancho; x++) if (col[x] >= 2) { x0 = std::min(x0, x); x1 = x + 1; }
    }
    bool valida() const { return x1 - x0 >= 8 && y1 - y0 >= 16; }
    bool en(int x, int y) const {
        return x >= 0 && y >= 0 && x < v.ancho && y < v.alto && v.rgba[((size_t)y * v.ancho + x) * 4 + 3] >= 128;
    }
};

// Distancia euclídea exacta. dentro=true: distancia de cada píxel activo al más cercano inactivo.
std::vector<float> edt2(const std::vector<uint8_t> &g, int W, int H, bool dentro, std::vector<int32_t> *cercano = nullptr);

} // namespace molde
