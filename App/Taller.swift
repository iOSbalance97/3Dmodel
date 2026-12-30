import Foundation
import SwiftUI

enum Papel: Int32, CaseIterable, Identifiable, Sendable {
    case frente = 0, espalda = 1, ladoIzq = 2, ladoDer = 3, ignorar = -1
    var id: Int32 { rawValue }
    var nombre: String {
        switch self {
        case .frente: "Frente"
        case .espalda: "Espalda"
        case .ladoIzq: "Perfil, mira a la izquierda ←"
        case .ladoDer: "Perfil, mira a la derecha →"
        case .ignorar: "No usar"
        }
    }
}

struct Figura: Identifiable, Sendable {
    let id = UUID()
    var imagen: Imagen
    var miniatura: UIImage
    var papel: Papel
}

/// Modelo terminado, copiado a memoria de Swift.
struct Malla: Sendable {
    var posiciones: [Float], normales: [Float], uv: [Float], indices: [UInt32]
    var atlas: Imagen
    var huesos: [Float], padres: [Int32], huesoVertice: [UInt16], pesoVertice: [Float]
    var archivo: URL
}

struct Ajustes: Sendable {
    var recorte: Recorte = .automatico
    var usarIA = true
    var calidad = Calidad.maxima
    var semilla: UInt64 = 42
    var triangulos = 30_000
    var altura = 1.75
}

@MainActor
final class Taller: ObservableObject {
    @Published var figuras: [Figura] = []
    @Published var puntos: [CGPoint] = []
    @Published var ajustes = Ajustes()
    @Published var malla: Malla?
    @Published var ocupado: String?
    @Published var error: String?
    @Published var nota: String?
    @Published var iaLista = MotorIA.descargado
    @Published var progreso: Double?
    @Published var avance: Double?
    private var parada: Parada?
    private var originales: [Imagen] = []
    private var descarga: Descarga?

    var hayFrente: Bool { figuras.contains { $0.papel == .frente } }

    func vaciar() { figuras = []; originales = []; puntos = []; malla = nil; nota = nil }

    func anadir(_ datos: [Data]) async {
        let nuevas = await Task.detached { datos.compactMap { Imagen(datos: $0) } }.value
        guard !nuevas.isEmpty else { error = "No he podido leer esas imágenes."; return }
        originales += nuevas
        await analizar()
    }

    /// Recorta, separa las figuras de cada imagen y propone qué vista es cada una.
    func analizar() async {
        guard !originales.isEmpty else { return }
        ocupado = "Separando las vistas…"; defer { ocupado = nil }
        let ims = originales, modo = ajustes.recorte
        do {
            let f = try await Task.detached(priority: .userInitiated) { try Self.separar(ims, modo) }.value
            guard !f.isEmpty else { throw ErrorMolde.texto("No encuentro figuras de cuerpo entero.") }
            figuras = f
            proponerPuntos()
        } catch { self.error = error.localizedDescription }
    }

    nonisolated private static func separar(_ ims: [Imagen], _ modo: Recorte) throws -> [Figura] {
        var trozos: [Imagen] = []
        for im in ims {
            let r = try Recortador.recortar(im, modo: modo)
            var cajas = [MoldeCaja](repeating: MoldeCaja(), count: 8)
            let n = r.px.withUnsafeBufferPointer { molde_separar_hoja($0.baseAddress!, Int32(r.ancho), Int32(r.alto), &cajas, 8) }
            for c in cajas.prefix(Int(n)) {
                var s = [UInt8](repeating: 0, count: Int(c.w) * Int(c.h) * 4)
                r.px.withUnsafeBufferPointer { molde_extraer($0.baseAddress!, Int32(r.ancho), Int32(r.alto), c, &s) }
                trozos.append(Imagen(ancho: Int(c.w), alto: Int(c.h), px: s))
            }
        }
        guard !trozos.isEmpty else { return [] }
        var papeles = [Int32](repeating: -1, count: trozos.count)
        conVistas(trozos.map { ($0, 0) }) { molde_proponer_papeles($0, Int32(trozos.count), &papeles) }
        // Si Vision ve una cara en la «espalda» y no en el «frente», están cambiados.
        if let a = papeles.firstIndex(of: 0), let b = papeles.firstIndex(of: 1),
           Recortador.confianzaCara(trozos[b]) > Recortador.confianzaCara(trozos[a]) + 0.3 { papeles.swapAt(a, b) }
        return zip(trozos, papeles).map { Figura(imagen: $0, miniatura: $0.uiImage, papel: Papel(rawValue: $1) ?? .ignorar) }
    }

    /// Presta las imágenes al núcleo mientras dura la llamada.
    nonisolated static func conVistas<R>(_ l: [(Imagen, Int32)], _ f: (UnsafePointer<MoldeVista>) -> R) -> R {
        var v: [MoldeVista] = []
        func paso(_ i: Int) -> R {
            if i == l.count { return v.withUnsafeBufferPointer { f($0.baseAddress!) } }
            return l[i].0.px.withUnsafeBufferPointer { p in
                v.append(MoldeVista(rgba: p.baseAddress, ancho: Int32(l[i].0.ancho), alto: Int32(l[i].0.alto), papel: l[i].1))
                return paso(i + 1)
            }
        }
        return paso(0)
    }

    func cambiar(_ id: UUID, a p: Papel) {
        guard let i = figuras.firstIndex(where: { $0.id == id }) else { return }
        // Cada papel solo puede tenerlo una figura: se intercambian.
        if p != .ignorar, let j = figuras.firstIndex(where: { $0.papel == p && $0.id != id }) { figuras[j].papel = figuras[i].papel }
        figuras[i].papel = p
        proponerPuntos()
    }

    func proponerPuntos() {
        guard let f = figuras.first(where: { $0.papel == .frente }) else { puntos = []; return }
        var xy = [Float](repeating: 0, count: Int(MOLDE_NUM_PUNTOS) * 2)
        let ok = Self.conVistas([(f.imagen, 0)]) { molde_proponer_puntos($0.pointee, &xy) }
        guard ok == 1 else { puntos = []; return }
        puntos = stride(from: 0, to: xy.count, by: 2).map { CGPoint(x: Double(xy[$0]), y: Double(xy[$0 + 1])) }
        for (i, p) in Recortador.articulaciones(f.imagen) where i < puntos.count { puntos[i] = p }
    }

    func descargarIA() async {
        progreso = 0; defer { progreso = nil; descarga = nil }
        let d = Descarga(); descarga = d
        do {
            try await d.empezar { [weak self] p in Task { @MainActor in if self?.progreso != nil { self?.progreso = min(1, p) } } }
            iaLista = MotorIA.descargado
        } catch is CancellationError {
        } catch let e as URLError where e.code == .cancelled {
        } catch { self.error = "No se ha podido descargar la IA: \(error.localizedDescription)" }
    }
    func cancelarDescarga() { descarga?.cancelar() }
    func borrarIA() { MotorIA.borrar(); iaLista = false }
    func pararCreacion() { parada?.pedir(); ocupado = "Parando…" }

    /// Devuelve true si hay un modelo nuevo que enseñar.
    func crear() async -> Bool {
        guard let frente = figuras.first(where: { $0.papel == .frente })?.imagen else { error = "Marca cuál de las figuras es el frente."; return false }
        ocupado = "Preparando…"; nota = nil
        UIApplication.shared.isIdleTimerDisabled = true
        defer { ocupado = nil; avance = nil; parada = nil; UIApplication.shared.isIdleTimerDisabled = false }
        let usadas = figuras.filter { $0.papel != .ignorar }.map { ($0.imagen, $0.papel.rawValue) }
        let pts = puntos.flatMap { [Float($0.x), Float($0.y)] }
        let aj = ajustes, inicio = Date()
        var campo: (valores: [Float], n: Int)?
        if aj.usarIA && iaLista {
            campo = await Task.detached(priority: .userInitiated) { MotorIA.leerForma(MotorIA.clave(frente, aj.calidad, aj.semilla)) }.value
        }
        let guardada = campo != nil
        if aj.usarIA && iaLista && !guardada {
            let p = Parada(); parada = p
            ocupado = "Esculpiendo el personaje…\nTarda unos minutos. No salgas de la app."; avance = 0
            do {
                let aviso: @Sendable (Double) -> Void = { [weak self] v in Task { @MainActor in
                    guard let self, self.avance != nil else { return }
                    self.avance = v
                    guard v > 0.08, v < 0.75, !p.pedida else { return }
                    let quedan = Int((Date().timeIntervalSince(inicio) * (1 - v) / v / 60).rounded(.up))
                    self.ocupado = "Esculpiendo el personaje…\nQuedan unos \(quedan) min. No salgas de la app."
                } }
                campo = try await Task.detached(priority: .userInitiated) { try MotorIA.esculpir(frente, calidad: aj.calidad, semilla: aj.semilla, parar: p, progreso: aviso) }.value
            } catch {
                if p.pedida { return false }
                self.error = error.localizedDescription; return false
            }
            avance = nil; parada = nil
        }
        ocupado = "Poniendo la textura y los huesos…"
        let forma = campo
        do {
            malla = try await Task.detached(priority: .userInitiated) { try Self.construir(usadas, pts, forma, aj) }.value
            let t = Int(Date().timeIntervalSince(inicio))
            nota = (forma == nil ? "Hecho sin IA, solo con siluetas" : "TripoSG, calidad \(aj.calidad.rawValue.lowercased()), variante \(aj.semilla)" + (guardada ? ", con la forma ya esculpida" : "")) + ", en \(t / 60) min \(t % 60) s"
            return true
        } catch { self.error = error.localizedDescription; return false }
    }

    nonisolated private static func construir(_ vistas: [(Imagen, Int32)], _ pts: [Float], _ campo: (valores: [Float], n: Int)?, _ aj: Ajustes) throws -> Malla {
        let altoMax = vistas.map(\.0.alto).max() ?? 0
        let op = MoldeOpciones(resolucion: campo == nil ? 288 : 512, triangulos: Int32(aj.triangulos), atlas: altoMax > 1150 ? 4096 : 2048, esqueleto: 1, altura: Float(aj.altura))
        let n = Int32(vistas.count), validos = pts.count == Int(MOLDE_NUM_PUNTOS) * 2
        let m = conVistas(vistas) { v -> OpaquePointer? in
            pts.withUnsafeBufferPointer { p in
                let xy = validos ? p.baseAddress : nil
                guard let campo else { return molde_crear(v, n, xy, nil, 0, op) }
                return campo.valores.withUnsafeBufferPointer { molde_crear_con_campo(v, n, xy, MoldeCampo(valores: $0.baseAddress, n: Int32(campo.n)), op) }
            }
        }
        guard let m else { throw ErrorMolde.texto("No he podido formar el modelo con esas vistas.") }
        defer { molde_liberar(m) }
        let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd HH.mm.ss"
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Personaje \(f.string(from: Date())).glb")
        guard molde_guardar_glb(m, url.path) == 1 else { throw ErrorMolde.texto("No se ha podido guardar el GLB. ¿Queda espacio libre?") }
        let q = molde_malla(m), nv = Int(q.numVertices), nh = Int(q.numHuesos), a = Int(q.atlasLado)
        func copia<T>(_ p: UnsafePointer<T>?, _ n: Int) -> [T] { n > 0 && p != nil ? Array(UnsafeBufferPointer(start: p, count: n)) : [] }
        return Malla(posiciones: copia(q.posiciones, nv * 3), normales: copia(q.normales, nv * 3), uv: copia(q.uv, nv * 2), indices: copia(q.indices, Int(q.numIndices)),
                     atlas: Imagen(ancho: a, alto: a, px: copia(q.atlasRGBA, a * a * 4)),
                     huesos: copia(q.huesos, nh * 3), padres: copia(q.padres, nh), huesoVertice: copia(q.huesoVertice, nh > 0 ? nv * 4 : 0), pesoVertice: copia(q.pesoVertice, nh > 0 ? nv * 4 : 0), archivo: url)
    }
}
