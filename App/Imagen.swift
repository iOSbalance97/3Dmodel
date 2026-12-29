import CoreGraphics
import CoreVideo
import ImageIO
import UIKit
import Vision

/// Imagen RGBA de 8 bits sin premultiplicar: el formato que usa el núcleo.
struct Imagen: Sendable {
    var ancho: Int
    var alto: Int
    var px: [UInt8]

    init(ancho: Int, alto: Int, px: [UInt8]) { self.ancho = ancho; self.alto = alto; self.px = px }

    /// Lee una foto ya girada según su orientación y con un tamaño máximo.
    init?(datos: Data, ladoMaximo: Int = 3200) {
        guard let f = CGImageSourceCreateWithData(datos as CFData, nil) else { return nil }
        let op: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: ladoMaximo,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(f, 0, op as CFDictionary) else { return nil }
        self.init(cg: cg)
    }

    init?(cg: CGImage) {
        let w = cg.width, h = cg.height
        var b = [UInt8](repeating: 0, count: w * h * 4)
        let bien = b.withUnsafeMutableBytes { m -> Bool in
            guard let c = CGContext(data: m.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                    space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            c.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard bien else { return nil }
        for i in stride(from: 0, to: b.count, by: 4) where b[i + 3] != 255 && b[i + 3] != 0 {
            let a = Int(b[i + 3])
            for k in 0..<3 { b[i + k] = UInt8(min(255, Int(b[i + k]) * 255 / a)) }
        }
        ancho = w; alto = h; px = b
    }

    var cgImage: CGImage? {
        guard let p = CGDataProvider(data: Data(px) as CFData) else { return nil }
        return CGImage(width: ancho, height: alto, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: ancho * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: p, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
    var uiImage: UIImage { cgImage.map { UIImage(cgImage: $0) } ?? UIImage() }

    /// Copia sobre un color liso, para los analizadores que no entienden de transparencia.
    func sobre(gris: UInt8) -> Imagen {
        var r = self
        for i in stride(from: 0, to: px.count, by: 4) {
            let a = Int(px[i + 3])
            for k in 0..<3 { r.px[i + k] = UInt8((Int(px[i + k]) * a + Int(gris) * (255 - a)) / 255) }
            r.px[i + 3] = 255
        }
        return r
    }

    func volteada() -> Imagen {
        var r = self
        for y in 0..<alto { for x in 0..<ancho {
            let a = (y * ancho + x) * 4, b = (y * ancho + ancho - 1 - x) * 4
            for k in 0..<4 { r.px[a + k] = px[b + k] }
        } }
        return r
    }
}

enum Recorte: String, CaseIterable, Identifiable {
    case automatico = "Automático", liso = "Fondo liso", ia = "Recorte de Apple", ambos = "Los dos"
    var id: String { rawValue }
}

enum ErrorMolde: LocalizedError {
    case texto(String)
    var errorDescription: String? { if case .texto(let t) = self { return t }; return nil }
}

enum Recortador {
    static func recortar(_ original: Imagen, modo: Recorte) throws -> Imagen {
        var liso = original
        var esLiso = false
        if modo != .ia {
            esLiso = liso.px.withUnsafeMutableBufferPointer {
                molde_quitar_fondo($0.baseAddress!, Int32(original.ancho), Int32(original.alto)) == 1
            }
        }
        if modo == .liso && !esLiso { throw ErrorMolde.texto("El fondo de esta imagen no es liso. Prueba con «Recorte de Apple».") }
        if esLiso && (modo == .liso || modo == .automatico) { return liso }
        guard let m = try mascara(original) else {
            if esLiso { return liso }
            throw ErrorMolde.texto("No encuentro ninguna figura en la imagen. Prueba con un fondo más liso y con el cuerpo entero.")
        }
        var r = original
        for i in 0..<(original.ancho * original.alto) {
            var a = m[i]
            if modo == .ambos && esLiso { a = max(a, liso.px[i * 4 + 3]) }
            r.px[i * 4 + 3] = min(original.px[i * 4 + 3], a)
        }
        return r
    }

    private static func mascara(_ im: Imagen) throws -> [UInt8]? {
        guard let cg = im.cgImage else { return nil }
        let pide = VNGenerateForegroundInstanceMaskRequest()
        let h = VNImageRequestHandler(cgImage: cg)
        try h.perform([pide])
        guard let o = pide.results?.first, !o.allInstances.isEmpty else { return nil }
        let b = try o.generateScaledMaskForImage(forInstances: o.allInstances, from: h)
        CVPixelBufferLockBaseAddress(b, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(b) else { return nil }
        let w = CVPixelBufferGetWidth(b), alto = CVPixelBufferGetHeight(b), fila = CVPixelBufferGetBytesPerRow(b)
        let flotante = CVPixelBufferGetPixelFormatType(b) == kCVPixelFormatType_OneComponent32Float
        var r = [UInt8](repeating: 0, count: im.ancho * im.alto)
        for y in 0..<im.alto {
            let yy = min(alto - 1, y * alto / im.alto)
            let p = base.advanced(by: yy * fila)
            for x in 0..<im.ancho {
                let xx = min(w - 1, x * w / im.ancho)
                r[y * im.ancho + x] = flotante
                    ? UInt8(max(0, min(1, p.assumingMemoryBound(to: Float.self)[xx])) * 255)
                    : p.assumingMemoryBound(to: UInt8.self)[xx]
            }
        }
        return r
    }

    /// ¿Se ve una cara de frente? Sirve para no confundir frente y espalda.
    static func confianzaCara(_ im: Imagen) -> Float {
        guard let cg = im.sobre(gris: 200).cgImage else { return 0 }
        let r = VNDetectFaceRectanglesRequest()
        try? VNImageRequestHandler(cgImage: cg).perform([r])
        return (r.results ?? []).filter { abs($0.yaw?.floatValue ?? 0) < 0.6 }.map(\.confidence).max() ?? 0
    }

    /// Articulaciones detectadas por Vision (personas reales o dibujos realistas), 0-1 con origen arriba.
    static func articulaciones(_ im: Imagen) -> [Int: CGPoint] {
        guard let cg = im.sobre(gris: 128).cgImage else { return [:] }
        let r = VNDetectHumanBodyPoseRequest()
        try? VNImageRequestHandler(cgImage: cg).perform([r])
        guard let o = r.results?.first else { return [:] }
        let mapa: [(VNHumanBodyPoseObservation.JointName, Int)] = [
            (.neck, 1), (.leftShoulder, 2), (.leftElbow, 3), (.leftWrist, 4), (.rightShoulder, 5), (.rightElbow, 6), (.rightWrist, 7),
            (.leftHip, 8), (.leftKnee, 9), (.leftAnkle, 10), (.rightHip, 11), (.rightKnee, 12), (.rightAnkle, 13)]
        var s: [Int: CGPoint] = [:]
        for (n, i) in mapa {
            if let p = try? o.recognizedPoint(n), p.confidence > 0.45 { s[i] = CGPoint(x: p.location.x, y: 1 - p.location.y) }
        }
        // Tiene que ver casi todo el cuerpo y con la izquierda del personaje a la derecha de la imagen.
        guard s.count >= 11, let a = s[2], let b = s[5], a.x > b.x else { return [:] }
        return s
    }
}
