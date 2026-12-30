import CryptoKit
import Foundation
import TripoSG
import os

/// TripoSG (MIT, VAST-AI-Research) en la GPU del iPhone. Los pesos se bajan una vez del propio repositorio.
enum MotorIA {
    struct Archivo: Sendable { let nombre: String, bytes: Int64, sha: String }
    static let archivos = [
        Archivo(nombre: "imagen.safetensors", bytes: 323_404_608, sha: "00c530a47974beca40b41c8b4fb6f8e4ab877a1cd39a065c10584ec8648db462"),
        Archivo(nombre: "forma.safetensors", bytes: 227_919_954, sha: "f91469a72ceb2d8d0aebc2fe57faca2b86917c6c63569e75106b7ce76badfc0b"),
        Archivo(nombre: "red.safetensors", bytes: 1_561_939_440, sha: "6884f915d150cae709da5d1060e8004caf0c32339f1744bf6edfadfdc2e1dd5f"),
    ]
    static let origen = "https://github.com/iOSbalance97/3Dmodel/releases/download/motor-v1/"
    static var total: Int64 { archivos.map(\.bytes).reduce(0, +) }

    static var soporte: URL { FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0] }
    static var carpeta: URL {
        var d = soporte.appendingPathComponent("motor-v1", isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        var v = URLResourceValues(); v.isExcludedFromBackup = true; try? d.setResourceValues(v)
        return d
    }
    static func esta(_ a: Archivo) -> Bool {
        let t = (try? FileManager.default.attributesOfItem(atPath: carpeta.appendingPathComponent(a.nombre).path)[.size]) as? NSNumber
        return t?.int64Value == a.bytes
    }
    static var descargado: Bool { archivos.allSatisfy(esta) }
    static func borrar() { try? FileManager.default.removeItem(at: carpeta) }
    /// Quita el motor de la versión 0.1, que ya no se usa (1,7 GB).
    static func borrarAnterior() { try? FileManager.default.removeItem(at: soporte.appendingPathComponent("triposr.safetensors")) }

    static func huella(_ u: URL) throws -> String {
        let f = try FileHandle(forReadingFrom: u)
        defer { try? f.close() }
        var h = SHA256()
        while try autoreleasepool(invoking: { () throws -> Bool in
            guard let d = try f.read(upToCount: 8 << 20), !d.isEmpty else { return false }
            h.update(data: d); return true
        }) {}
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func esculpir(_ frente: Imagen, calidad: Calidad, semilla: UInt64, parar: Parada, progreso: @escaping @Sendable (Double) -> Void) throws -> (valores: [Float], n: Int) {
        let libre = Int64(os_proc_available_memory())
        guard libre > 2_300_000_000 else {
            throw ErrorMolde.texto("iOS solo deja \(libre / 1_000_000) MB a la app y el motor necesita unos 2.300. Cierra otras apps, sobre todo juegos, y vuelve a probar.")
        }
        var o = TripoSG.Opciones()
        switch calidad {
        case .rapida: o.tokens = 1024; o.pasos = 16; o.guiaHasta = 0.6
        case .alta: o.tokens = 2048; o.pasos = 25; o.guiaHasta = 1
        case .maxima: o.tokens = 2048; o.pasos = 50; o.guiaHasta = 1   // los ajustes del modelo original
        }
        o.semilla = semilla
        let v = try TripoSG.generar(px: entrada(frente), carpeta: carpeta, opciones: o, parar: { parar.pedida }, progreso: progreso)
        guardarForma(v, clave(frente, calidad, semilla))
        return v
    }

    // MARK: Última forma esculpida: permite rehacer el color, los huesos o el detalle sin volver a esculpir.

    private static var carpetaForma: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("forma-1", isDirectory: true)
    }
    static func clave(_ f: Imagen, _ c: Calidad, _ semilla: UInt64) -> String {
        var h = SHA256()
        h.update(data: Data("\(f.ancho)x\(f.alto) \(c.rawValue) \(semilla) ".utf8))
        f.px.withUnsafeBytes { h.update(bufferPointer: $0) }
        return h.finalize().prefix(16).map { String(format: "%02x", $0) }.joined()
    }
    static func hayForma(_ clave: String) -> Bool { FileManager.default.fileExists(atPath: carpetaForma.appendingPathComponent(clave).path) }

    static func guardarForma(_ v: (valores: [Float], n: Int), _ clave: String) {
        let fm = FileManager.default
        try? fm.removeItem(at: carpetaForma)
        try? fm.createDirectory(at: carpetaForma, withIntermediateDirectories: true)
        let corto = v.valores.map { Float16(max(-20, min(20, $0))) }
        try? corto.withUnsafeBytes { Data($0) }.write(to: carpetaForma.appendingPathComponent(clave), options: .atomic)
    }
    static func leerForma(_ clave: String) -> (valores: [Float], n: Int)? {
        guard let d = try? Data(contentsOf: carpetaForma.appendingPathComponent(clave), options: .mappedIfSafe) else { return nil }
        let total = d.count / 2, n = Int(cbrt(Double(total)).rounded())
        guard n > 32, n * n * n == total, d.count == total * 2 else { return nil }
        return (d.withUnsafeBytes { $0.bindMemory(to: Float16.self).map { Float($0) } }, n)
    }

    /// Igual que el código original: figura centrada en un cuadrado blanco con un 10 % de margen,
    /// reducida a 256 y recortada a 224, con la normalización de DINOv2.
    static func entrada(_ f: Imagen) -> [Float] {
        var x0 = f.ancho, x1 = -1, y0 = f.alto, y1 = -1
        for y in 0..<f.alto { for x in 0..<f.ancho where f.px[(y * f.ancho + x) * 4 + 3] > 0 {
            x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        } }
        let n = TripoSG.lado
        var s = [Float](repeating: 0, count: n * n * 3)
        let media: [Float] = [0.485, 0.456, 0.406], desv: [Float] = [0.229, 0.224, 0.225]
        guard x1 > x0, y1 > y0 else { return s }
        let lado = Float(max(x1 - x0 + 1, y1 - y0 + 1)) * 1.2, paso = lado / 256
        let ox = Float(x0 + x1 + 1) / 2 - lado / 2 + 16 * paso, oy = Float(y0 + y1 + 1) / 2 - lado / 2 + 16 * paso
        let k = max(2, min(12, Int(paso.rounded(.up)) + 1))
        for y in 0..<n { for x in 0..<n {
            var r: Float = 0, g: Float = 0, b: Float = 0
            for j in 0..<k { for i in 0..<k {
                let u = Int((ox + (Float(x) + (Float(i) + 0.5) / Float(k)) * paso).rounded(.down))
                let v = Int((oy + (Float(y) + (Float(j) + 0.5) / Float(k)) * paso).rounded(.down))
                guard u >= 0, v >= 0, u < f.ancho, v < f.alto else { r += 1; g += 1; b += 1; continue }
                let q = (v * f.ancho + u) * 4, a = Float(f.px[q + 3]) / 255, w = 1 - a
                r += Float(f.px[q]) / 255 * a + w; g += Float(f.px[q + 1]) / 255 * a + w; b += Float(f.px[q + 2]) / 255 * a + w
            } }
            let d = Float(k * k), o = (y * n + x) * 3
            s[o] = (r / d - media[0]) / desv[0]; s[o + 1] = (g / d - media[1]) / desv[1]; s[o + 2] = (b / d - media[2]) / desv[2]
        } }
        return s
    }
}

enum Calidad: String, CaseIterable, Identifiable, Sendable {
    case rapida = "Rápida", alta = "Alta", maxima = "Máxima"
    var id: String { rawValue }
}

/// Aviso de cancelación que se puede leer desde el hilo de cálculo.
final class Parada: @unchecked Sendable {
    private let l = NSLock(); private var v = false
    var pedida: Bool { l.lock(); defer { l.unlock() }; return v }
    func pedir() { l.lock(); v = true; l.unlock() }
}

/// Descarga de los tres archivos, con progreso y comprobación. Los que ya están no se repiten.
final class Descarga: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private var fin: CheckedContinuation<Void, Error>?
    private var progreso: (@Sendable (Double) -> Void)?
    private var tarea: URLSessionDownloadTask?
    private var actual = MotorIA.archivos[0], hechos: Int64 = 0, cancelada = false
    private lazy var sesion = URLSession(configuration: .default, delegate: self, delegateQueue: nil)

    func empezar(progreso: @escaping @Sendable (Double) -> Void) async throws {
        self.progreso = progreso
        defer { sesion.finishTasksAndInvalidate() }
        for a in MotorIA.archivos {
            if cancelada { throw CancellationError() }
            if !MotorIA.esta(a) {
                actual = a
                try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
                    fin = c
                    tarea = sesion.downloadTask(with: URL(string: MotorIA.origen + a.nombre)!)
                    tarea?.resume()
                }
            }
            hechos += a.bytes; progreso(Double(hechos) / Double(MotorIA.total))
        }
    }
    func cancelar() { cancelada = true; tarea?.cancel() }

    func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didWriteData: Int64, totalBytesWritten n: Int64, totalBytesExpectedToWrite t: Int64) {
        progreso?(Double(hechos + n) / Double(MotorIA.total))
    }
    func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo u: URL) {
        do {
            let c = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
            guard c == 200 else { throw ErrorMolde.texto("El servidor ha respondido con el código \(c).") }
            guard try MotorIA.huella(u) == actual.sha else { throw ErrorMolde.texto("Un archivo ha llegado incompleto o alterado. Vuelve a intentarlo.") }
            let d = MotorIA.carpeta.appendingPathComponent(actual.nombre)
            try? FileManager.default.removeItem(at: d)
            try FileManager.default.moveItem(at: u, to: d)
            terminar(.success(()))
        } catch { terminar(.failure(error)) }
    }
    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError e: Error?) { if let e { terminar(.failure(e)) } }
    private func terminar(_ r: Result<Void, Error>) { let c = fin; fin = nil; c?.resume(with: r) }
}
