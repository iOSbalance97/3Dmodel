import CryptoKit
import Foundation
import MLX
import TripoSRRuntime
import os

/// TripoSR (MIT, Tripo AI y Stability AI) ejecutado en la GPU del iPhone.
enum RelieveIA {
    static let bytes: Int64 = 1_674_793_528
    static let sha = "83563625f39180f505a3ccb855e67b59b65989f6545015672465d7487c4bc2cb"
    static let origen = URL(string: "https://huggingface.co/signalNotNoise/triposr-mlx/resolve/76f3028746d0b5f39b6ba0205ede9e28835f106d/triposr_swift_ready.safetensors")!

    static var archivo: URL {
        let d = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d.appendingPathComponent("triposr.safetensors")
    }
    static var descargado: Bool {
        let t = (try? FileManager.default.attributesOfItem(atPath: archivo.path)[.size]) as? NSNumber
        return t?.int64Value == bytes
    }
    static func borrar() { try? FileManager.default.removeItem(at: archivo) }

    /// Comprueba la descarga por bloques, sin cargarla en memoria.
    static func comprobar(_ u: URL) throws -> Bool {
        let f = try FileHandle(forReadingFrom: u)
        defer { try? f.close() }
        var h = SHA256()
        while try autoreleasepool(invoking: {
            guard let d = try f.read(upToCount: 8 << 20), !d.isEmpty else { return false }
            h.update(data: d); return true
        }) {}
        return h.finalize().map { String(format: "%02x", $0) }.joined() == sha
    }

    static let lado = 128
    static let umbral: Float = 25

    /// Devuelve un volumen de densidad por imagen (figuras ya recortadas).
    static func calcular(_ figuras: [Imagen], aviso: @escaping @Sendable (String) -> Void) throws -> [[Float]] {
        let libre = Int64(os_proc_available_memory())
        guard libre > 1_700_000_000 else {
            throw ErrorMolde.texto("Ahora mismo iOS solo deja \(libre / 1_000_000) MB a la app y el relieve con IA necesita unos 2.000. Cierra otras apps o crea el modelo sin IA.")
        }
        Memory.cacheLimit = 128 << 20
        defer { Memory.clearCache() }
        aviso("Cargando la IA…")
        let modelo = TripoSRModel()
        try modelo.loadWeights(from: archivo)
        // Con poca memoria se usa media precisión: la mitad de tamaño.
        let media = libre < 3_300_000_000
        if media { modelo.apply { $0.dtype == .float32 ? $0.asType(.float16) : $0 } }
        var r: [[Float]] = []
        for (i, f) in figuras.enumerated() {
            aviso("La IA estudia el relieve (\(i + 1) de \(figuras.count))…")
            var x = MLXArray(entrada(f), [1, 512, 512, 3])
            x = (x - MLXArray(TripoSRModel.imageNetMean, [1, 1, 1, 3])) / MLXArray(TripoSRModel.imageNetStd, [1, 1, 1, 3])
            if media { x = x.asType(.float16) }
            let planos = modelo.forwardTriplanes(image: x, alreadyNormalized: true).asType(.float32)
            planos.eval()
            Memory.clearCache()
            r.append(densidad(modelo, planos))
            guard r[i].contains(where: { $0 > umbral }) else { throw ErrorMolde.texto("La IA no ha reconocido volumen en la imagen.") }
        }
        return r
    }

    private static func densidad(_ m: TripoSRModel, _ planos: MLXArray) -> [Float] {
        let n = lado, R: Float = 0.87, lote = n * n
        var s = [Float](); s.reserveCapacity(n * n * n)
        let c = (0..<n).map { -R + 2 * R * Float($0) / Float(n - 1) }
        for x in 0..<n {
            var p = [Float](); p.reserveCapacity(lote * 3)
            for y in 0..<n { for z in 0..<n { p.append(c[x]); p.append(c[y]); p.append(c[z]) } }
            let d = m.evaluate(triplanes: planos, positions: MLXArray(p, [1, lote, 3])).density.asType(.float32)
            d.eval()
            s += d.reshaped([lote]).asArray(Float.self).map { $0.isFinite ? $0 : 0 }
        }
        return s
    }

    /// Como en el código original: figura al 85 % de un cuadrado, sobre gris medio, 512 x 512.
    static func entrada(_ f: Imagen) -> [Float] {
        var x0 = f.ancho, x1 = -1, y0 = f.alto, y1 = -1
        for y in 0..<f.alto { for x in 0..<f.ancho where f.px[(y * f.ancho + x) * 4 + 3] >= 128 {
            x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
        } }
        var s = [Float](repeating: 0.5, count: 512 * 512 * 3)
        guard x1 > x0, y1 > y0 else { return s }
        let lado = Float(max(x1 - x0 + 1, y1 - y0 + 1)) / 0.85
        let ox = Float(x0 + x1 + 1) / 2 - lado / 2, oy = Float(y0 + y1 + 1) / 2 - lado / 2, paso = lado / 512
        let k = max(1, min(6, Int(paso.rounded(.up))))
        for y in 0..<512 { for x in 0..<512 {
            var a: (Float, Float, Float) = (0, 0, 0)
            for j in 0..<k { for i in 0..<k {
                let u = Int((ox + (Float(x) + (Float(i) + 0.5) / Float(k)) * paso).rounded(.down))
                let v = Int((oy + (Float(y) + (Float(j) + 0.5) / Float(k)) * paso).rounded(.down))
                guard u >= 0, v >= 0, u < f.ancho, v < f.alto else { a.0 += 0.5; a.1 += 0.5; a.2 += 0.5; continue }
                let q = (v * f.ancho + u) * 4, t = Float(f.px[q + 3]) / 255, g = 0.5 * (1 - t)
                a.0 += Float(f.px[q]) / 255 * t + g; a.1 += Float(f.px[q + 1]) / 255 * t + g; a.2 += Float(f.px[q + 2]) / 255 * t + g
            } }
            let d = Float(k * k), o = (y * 512 + x) * 3
            s[o] = a.0 / d; s[o + 1] = a.1 / d; s[o + 2] = a.2 / d
        } }
        return s
    }
}

/// Descarga única de la IA, con progreso y comprobación.
final class Descarga: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private var fin: CheckedContinuation<Void, Error>?
    private var progreso: (@Sendable (Double) -> Void)?
    private var tarea: URLSessionDownloadTask?
    private lazy var sesion = URLSession(configuration: .default, delegate: self, delegateQueue: nil)

    func empezar(progreso: @escaping @Sendable (Double) -> Void) async throws {
        self.progreso = progreso
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            fin = c
            tarea = sesion.downloadTask(with: RelieveIA.origen)
            tarea?.resume()
        }
    }
    func cancelar() { tarea?.cancel() }

    func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didWriteData: Int64, totalBytesWritten n: Int64, totalBytesExpectedToWrite t: Int64) {
        progreso?(Double(n) / Double(RelieveIA.bytes))
    }
    func urlSession(_ s: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo u: URL) {
        do {
            guard (downloadTask.response as? HTTPURLResponse)?.statusCode == 200, try RelieveIA.comprobar(u) else {
                throw ErrorMolde.texto("La descarga ha llegado incompleta o alterada. Vuelve a intentarlo.")
            }
            RelieveIA.borrar()
            try FileManager.default.moveItem(at: u, to: RelieveIA.archivo)
            var a = RelieveIA.archivo, v = URLResourceValues(); v.isExcludedFromBackup = true
            try? a.setResourceValues(v)
            terminar(.success(()))
        } catch { terminar(.failure(error)) }
    }
    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError e: Error?) { if let e { terminar(.failure(e)) } }
    private func terminar(_ r: Result<Void, Error>) { fin?.resume(with: r); fin = nil }
}
