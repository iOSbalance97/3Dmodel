# Molde3D

App de iPhone (iOS 17 o posterior) que convierte una hoja de personaje, o fotos sueltas, en un modelo 3D con textura y esqueleto. Todo se calcula en el teléfono.

## Cómo funciona

1. **Recorte**: fondo liso con el núcleo propio, o Vision de Apple si no lo es.
2. **Vistas**: separa las figuras de la hoja y propone frente, espalda y perfiles.
3. **Relieve con IA (opcional)**: TripoSR estudia el frente y la espalda.
4. **Volumen**: las siluetas fijan las proporciones; el relieve da la forma.
5. **Malla, textura y 22 huesos**, con los nombres del perfil humanoide de Godot.
6. **GLB** en la carpeta de la app, en Archivos.

## Carpetas

- `Nucleo`: C++ portable, sin dependencias de Apple.
- `App`: SwiftUI, Vision, SceneKit y MLX.
- `pruebas`: `sh pruebas/compilar.sh` y `probar.py`. Usa modelos GLB que pongas tú.

La IPA sin firmar la compila GitHub Actions y la publica en Releases.
