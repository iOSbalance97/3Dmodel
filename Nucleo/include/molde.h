// Molde3D: núcleo portable (C++17) con interfaz en C para poder llamarlo desde Swift.
//
// Ejes del modelo: X = derecha de la imagen frontal (izquierda del personaje),
// Y = arriba, Z = hacia la cámara frontal. Altura normalizada = 1, pies en Y = 0.
#ifndef MOLDE_H
#define MOLDE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { MOLDE_FRENTE = 0, MOLDE_ESPALDA = 1, MOLDE_LADO_IZQ = 2, MOLDE_LADO_DER = 3 };
// LADO_IZQ: se ve el costado izquierdo del personaje (mira hacia la IZQUIERDA de la imagen).
// LADO_DER: se ve el costado derecho del personaje (mira hacia la DERECHA de la imagen).

enum {
    MOLDE_CABEZA = 0, MOLDE_CUELLO,
    MOLDE_HOMBRO_I, MOLDE_CODO_I, MOLDE_MUNECA_I,
    MOLDE_HOMBRO_D, MOLDE_CODO_D, MOLDE_MUNECA_D,
    MOLDE_CADERA_I, MOLDE_RODILLA_I, MOLDE_TOBILLO_I,
    MOLDE_CADERA_D, MOLDE_RODILLA_D, MOLDE_TOBILLO_D,
    MOLDE_NUM_PUNTOS
};
// _I = izquierda del personaje = derecha de la imagen frontal.

typedef struct { int32_t x, y, w, h; } MoldeCaja;

// Imagen RGBA de 8 bits sin premultiplicar; el alfa es la silueta.
typedef struct {
    const uint8_t *rgba;
    int32_t ancho, alto;
    int32_t papel;
} MoldeVista;

// Relieve de una IA para una vista (frontal o de espaldas): volumen de densidad en el
// sistema de TripoSR (X hacia la cámara, Y a la derecha de la imagen, Z arriba),
// orden [x][y][z], n*n*n valores.
typedef struct {
    const float *densidad;
    int32_t n;
    float umbral;
    int32_t papel;            // MOLDE_FRENTE o MOLDE_ESPALDA
} MoldeRelieve;

typedef struct {
    int32_t resolucion;       // vóxeles de altura (96-512)
    int32_t triangulos;       // objetivo tras simplificar
    int32_t atlas;            // lado de la textura (1024-4096)
    int32_t esqueleto;        // 1 = añade huesos y pesos
    float altura;             // metros en el GLB
} MoldeOpciones;

typedef struct {
    int32_t numVertices, numIndices;
    const float *posiciones, *normales, *uv;  // 3, 3, 2 por vértice
    const uint32_t *indices;
    int32_t atlasLado;
    const uint8_t *atlasRGBA;
    int32_t numHuesos;
    const float *huesos;      // 3 por hueso
    const int32_t *padres;    // -1 = raíz
    const uint16_t *huesoVertice; // 4 por vértice
    const float *pesoVertice;     // 4 por vértice
} MoldeMalla;

typedef struct MoldeModelo MoldeModelo;

// Fondo liso: pone alfa 0 en lo conectado al borde. Devuelve 1 si el fondo era liso,
// 0 si no lo es (entonces no toca nada y hay que recortar con Vision).
int32_t molde_quitar_fondo(uint8_t *rgba, int32_t ancho, int32_t alto);

// Busca figuras de cuerpo entero en una hoja ya recortada, de izquierda a derecha.
int32_t molde_separar_hoja(const uint8_t *rgba, int32_t ancho, int32_t alto,
                           MoldeCaja *cajas, int32_t max);

// Extrae una figura a RGBA (w*h*4), borrando lo que pertenezca a las figuras vecinas.
void molde_extraer(const uint8_t *rgba, int32_t ancho, int32_t alto, MoldeCaja caja, uint8_t *salida);

// Propone el papel de cada vista (frente, espalda, lados) mirando las siluetas.
void molde_proponer_papeles(const MoldeVista *vistas, int32_t n, int32_t *papeles);

// Propone las articulaciones en la vista frontal: MOLDE_NUM_PUNTOS pares (x, y) de 0 a 1.
int32_t molde_proponer_puntos(MoldeVista frente, float *xy);

// puntos puede ser NULL (los propone él). Devuelve NULL si no hay vista frontal válida.
MoldeModelo *molde_crear(const MoldeVista *vistas, int32_t n, const float *puntos,
                         const MoldeRelieve *relieves, int32_t numRelieves, MoldeOpciones op);
// Forma completa de una IA: n*n*n valores en orden [x][y][z], positivos dentro. X a la derecha
// de la imagen frontal, Y arriba, Z hacia la cámara. Manda la forma; la hoja pone las
// proporciones, la textura y las articulaciones.
typedef struct { const float *valores; int32_t n; } MoldeCampo;
MoldeModelo *molde_crear_con_campo(const MoldeVista *vistas, int32_t n, const float *puntos,
                                   MoldeCampo campo, MoldeOpciones op);
MoldeMalla molde_malla(const MoldeModelo *m);
int32_t molde_guardar_glb(const MoldeModelo *m, const char *ruta);
void molde_liberar(MoldeModelo *m);

#ifdef __cplusplus
}
#endif
#endif
