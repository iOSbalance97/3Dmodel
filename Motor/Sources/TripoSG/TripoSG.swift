// TripoSG en MLX para iPhone. Solo inferencia.
// Modelo original: MIT, VAST-AI-Research. Partes adaptadas de Diffusers: Apache 2.0.
import Foundation
import MLX

/// Pesos de una de las tres partes. Las matrices comprimidas traen `scales` y `biases`.
final class Pesos {
    let d: [String: MLXArray]
    static let grupo = 64

    init(_ url: URL) throws { d = try loadArrays(url: url) }

    func lin(_ k: String, _ x: MLXArray) -> MLXArray {
        guard let w = d[k + ".weight"] else { fatalError("Falta el peso \(k)") }
        var y: MLXArray
        if let s = d[k + ".scales"] {
            let bits = w.dim(1) * 32 / (s.dim(1) * Self.grupo)
            y = quantizedMM(x, w, scales: s, biases: d[k + ".biases"], transpose: true, groupSize: Self.grupo, bits: bits)
        } else { y = matmul(x, w.T) }
        if let b = d[k + ".bias"] { y = y + b }
        return y
    }
    func ln(_ k: String, _ x: MLXArray, _ eps: Float = 1e-5) -> MLXArray {
        MLXFast.layerNorm(x, weight: d[k + ".weight"], bias: d[k + ".bias"], eps: eps)
    }
}

private func gelu(_ x: MLXArray) -> MLXArray { x * 0.5 * (1 + erf(x * Float(0.5).squareRoot())) }

private func ff(_ p: Pesos, _ k: String, _ x: MLXArray) -> MLXArray { p.lin(k + ".net.2", gelu(p.lin(k + ".net.0.proj", x))) }

private func sdpa(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
    let D = q.dim(3)
    let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(D).squareRoot(), mask: .none)
    return o.transposed(0, 2, 1, 3).reshaped([q.dim(0), q.dim(2), q.dim(1) * D])
}

private func atencion(_ p: Pesos, _ n: String, _ x: MLXArray, _ c: MLXArray?, cabezas H: Int, norma: Bool) -> MLXArray {
    let c2 = c ?? x, B = x.dim(0), N = x.dim(1), M = c2.dim(1)
    var q = p.lin(n + ".to_q", x), k = p.lin(n + ".to_k", c2), v = p.lin(n + ".to_v", c2)
    let D = q.dim(2) / H
    if c == nil {   // el modelo se entrenó con q, k y v intercaladas por cabeza
        let t = concatenated([q, k, v], axis: -1).reshaped([B, N, H, 3 * D])
        q = t[.ellipsis, 0..<D]; k = t[.ellipsis, D..<(2 * D)]; v = t[.ellipsis, (2 * D)...]
    } else {
        q = q.reshaped([B, N, H, D])
        let t = concatenated([k, v], axis: -1).reshaped([B, M, H, 2 * D])
        k = t[.ellipsis, 0..<D]; v = t[.ellipsis, D...]
    }
    q = q.transposed(0, 2, 1, 3); k = k.transposed(0, 2, 1, 3); v = v.transposed(0, 2, 1, 3)
    if norma {
        q = MLXFast.rmsNorm(q, weight: p.d[n + ".norm_q.weight"]!, eps: 1e-6)
        k = MLXFast.rmsNorm(k, weight: p.d[n + ".norm_k.weight"]!, eps: 1e-6)
    }
    return p.lin(n + ".to_out.0", sdpa(q, k, v))
}

public enum TripoSG {
    public static let lado = 224

    /// Codificador de imagen (DINOv2). `px`: [1, 224, 224, 3] ya normalizada.
    static func imagen(_ p: Pesos, _ px: MLXArray) -> MLXArray {
        var h = conv2d(px, p.d["parche.weight"]!, stride: 14) + p.d["parche.bias"]!
        h = h.reshaped([1, -1, 1024])
        h = concatenated([p.d["cls"]!, h], axis: 1) + p.d["pos"]!
        for i in 0..<24 {
            let k = "capa.\(i)", n = p.ln(k + ".norm1", h, 1e-6)
            let t = ["q", "k", "v"].map { p.lin("\(k).\($0)", n).reshaped([1, -1, 16, 64]).transposed(0, 2, 1, 3) }
            h = h + p.lin(k + ".o", sdpa(t[0], t[1], t[2])) * p.d[k + ".e1"]!
            h = h + p.lin(k + ".fc2", gelu(p.lin(k + ".fc1", p.ln(k + ".norm2", h, 1e-6)))) * p.d[k + ".e2"]!
            h.eval()
        }
        return p.ln("norma", h, 1e-6)
    }

    /// Un paso de la red: `x` [B, N, 64], `t` de 0 a 1000, `cond` [B, 257, 1024].
    static func red(_ p: Pesos, _ x: MLXArray, _ t: Float, _ cond: MLXArray, atras quiereParar: () -> Bool = { false }) -> MLXArray {
        let capas = 21, H = 16
        let f = (0..<1024).map { exp(-log(Float(10000)) * Float($0) / 1024) * t }
        let onda = MLXArray(f.map { sin($0) } + f.map { cos($0) }, [1, 2048]).asType(x.dtype)
        let te = p.lin("time_proj.linear_2", gelu(p.lin("time_proj.linear_1", onda))).reshaped([1, 1, 2048])
        var h = p.lin("proj_in", x)
        h = concatenated([broadcast(te, to: [h.dim(0), 1, 2048]), h], axis: 1)
        var pila: [MLXArray] = []
        for i in 0..<capas {
            if quiereParar() { break }
            let k = "blocks.\(i)"
            if i > capas / 2 { h = p.ln(k + ".skip_norm", p.lin(k + ".skip_linear", concatenated([pila.removeLast(), h], axis: -1))) }
            h = h + atencion(p, k + ".attn1", p.ln(k + ".norm1", h), nil, cabezas: H, norma: true)
            h = h + atencion(p, k + ".attn2", p.ln(k + ".norm2", h), cond, cabezas: H, norma: true)
            h = h + ff(p, k + ".ff", p.ln(k + ".norm3", h))
            if i < capas / 2 { pila.append(h) }
            h.eval()
        }
        return p.lin("proj_out", p.ln("norm_out", h)[0..., 1..., 0...])
    }

    static func forma(_ p: Pesos, _ z: MLXArray) -> (MLXArray, MLXArray) {
        var h = p.lin("post_quant", z)
        for i in 0..<16 {
            let k = "blocks.\(i)"
            h = h + atencion(p, k + ".attn1", p.ln(k + ".norm1", h), nil, cabezas: 8, norma: false)
            h = h + ff(p, k + ".ff", p.ln(k + ".norm3", h))
            h.eval()
        }
        let k = "blocks.16.attn2", c = p.ln(k + ".norm_cross", h)
        let t = concatenated([p.lin(k + ".to_k", c), p.lin(k + ".to_v", c)], axis: -1).reshaped([1, -1, 8, 256]).transposed(0, 2, 1, 3)
        return (t[.ellipsis, 0..<128], t[.ellipsis, 128...])
    }

    /// Valor de la forma en `n` puntos (x, y, z seguidos), como el original: positivo FUERA.
    static func campo(_ p: Pesos, _ kv: (MLXArray, MLXArray), _ pts: [Float]) -> [Float] {
        let n = pts.count / 3, x = MLXArray(pts, [n, 3])
        let e = (x.reshaped([n, 3, 1]) * MLXArray((0..<8).map { Float(1 << $0) }, [1, 1, 8])).reshaped([n, 24])
        var h = concatenated([x, sin(e), cos(e)], axis: -1).reshaped([1, n, 51]).asType(kv.0.dtype)
        h = p.lin("proj_query", h)
        let k = "blocks.16", q = p.lin(k + ".attn2.to_q", p.ln(k + ".norm2", h)).reshaped([1, n, 8, 128]).transposed(0, 2, 1, 3)
        h = h + p.lin(k + ".attn2.to_out.0", sdpa(q, kv.0, kv.1))
        h = h + ff(p, k + ".ff", p.ln(k + ".norm3", h))
        let r = (-p.lin("proj_out", p.ln("norm_out", h))).reshaped([n]).asType(.float32)
        r.eval()
        return r.asArray(Float.self)
    }

    public struct Opciones: Sendable {
        public var tokens = 1024, pasos = 16, guia: Float = 7, guiaHasta: Float = 0.6, semilla: UInt64 = 42, resolucion = 384
        public init() {}
    }

    public struct Parado: Error {}

    /// De una imagen a un volumen [x][y][z] de lado `resolucion + 1`, positivo dentro.
    /// `px`: 224 x 224 x 3 normalizada como DINOv2. Cada parte se carga, se usa y se suelta.
    public static func generar(px: [Float], carpeta: URL, opciones o: Opciones, parar: @escaping () -> Bool = { false },
                               progreso: (Double) -> Void) throws -> (valores: [Float], n: Int) {
        Memory.cacheLimit = 96 << 20
        defer { Memory.clearCache() }
        let cond: MLXArray = try autoreleasepool {
            let p = try Pesos(carpeta.appendingPathComponent("imagen.safetensors"))
            let e = imagen(p, MLXArray(px, [1, lado, lado, 3]).asType(.float16)); e.eval(); return e
        }
        Memory.clearCache(); progreso(0.03)
        var x = MLXRandom.normal([1, o.tokens, 64], key: MLXRandom.key(o.semilla))
        try autoreleasepool {
            let p = try Pesos(carpeta.appendingPathComponent("red.safetensors")), nulo = MLXArray.zeros(like: cond), doble = concatenated([nulo, cond], axis: 0)
            for i in 0..<o.pasos {
                if parar() { throw Parado() }
                let s = 1 - Float(i) / Float(o.pasos), xh = x.asType(.float16)
                var v: MLXArray
                if o.guia > 1 && Float(i + 1) / Float(o.pasos) <= o.guiaHasta + 1e-5 {
                    let w = red(p, concatenated([xh, xh], axis: 0), s * 1000, doble, atras: parar).asType(.float32)
                    v = w[0..<1] + o.guia * (w[1..<2] - w[0..<1])
                } else { v = red(p, xh, s * 1000, cond, atras: parar).asType(.float32) }
                x = x + v / Float(o.pasos); x.eval()
                progreso(0.03 + 0.72 * Double(i + 1) / Double(o.pasos))
            }
        }
        Memory.clearCache()
        return try autoreleasepool {
            let p = try Pesos(carpeta.appendingPathComponent("forma.safetensors")), kv = forma(p, x.asType(.float16))
            return try volumen(o.resolucion, parar: parar, progreso: { progreso(0.75 + 0.25 * $0) }) { campo(p, kv, $0).map { -$0 } }
        }
    }

    /// Muestreo de grueso a fino: solo se afina cerca de la superficie.
    public static func volumen(_ res: Int, parar: () -> Bool = { false }, progreso: (Double) -> Void = { _ in }, _ f: ([Float]) -> [Float]) throws -> (valores: [Float], n: Int) {
        let L: Float = 1.005, lote = 24_000
        var n = res / 4
        func evalua(_ idx: [Int32], _ m: Int, _ V: inout [Float], _ a: Double, _ b: Double) throws {
            var i = 0
            while i < idx.count {
                if parar() { throw Parado() }
                let e = min(idx.count, i + lote); var p = [Float](); p.reserveCapacity((e - i) * 3)
                for q in idx[i..<e] {
                    let q = Int(q), x = q / (m * m), y = q / m % m, z = q % m, k = 2 * L / Float(m - 1)
                    p.append(Float(x) * k - L); p.append(Float(y) * k - L); p.append(Float(z) * k - L)
                }
                let r = f(p); for (j, q) in idx[i..<e].enumerated() { V[Int(q)] = r[j].isFinite ? r[j] : -10 }
                i = e; progreso(a + (b - a) * Double(i) / Double(idx.count))
            }
        }
        var m = n + 1, V = [Float](repeating: -10, count: m * m * m)
        try evalua((0..<Int32(m * m * m)).map { $0 }, m, &V, 0, 0.2)
        while n < res {
            // Celdas con cambio de signo, ensanchadas una celda.
            var marca = [Bool](repeating: false, count: n * n * n)
            for x in 0..<n { for y in 0..<n { for z in 0..<n {
                let i = (x * m + y) * m + z; var hay = false, no = false
                for d in [0, 1, m, m + 1, m * m, m * m + 1, m * m + m, m * m + m + 1] { if V[i + d] > 0 { hay = true } else { no = true } }
                if hay && no { for a in max(0, x - 1)...min(n - 1, x + 1) { for b in max(0, y - 1)...min(n - 1, y + 1) { for c in max(0, z - 1)...min(n - 1, z + 1) { marca[(a * n + b) * n + c] = true } } } }
            } } }
            let n2 = n * 2, m2 = n2 + 1
            var W = [Float](repeating: 0, count: m2 * m2 * m2), idx: [Int32] = []
            V.withUnsafeBufferPointer { V in W.withUnsafeMutableBufferPointer { W in
                for x in 0..<m2 { for y in 0..<m2 { for z in 0..<m2 {
                    let a = x / 2, b = y / 2, c = z / 2, i = (a * m + b) * m + c
                    let da = (x & 1) * m * m, db = (y & 1) * m, dc = z & 1
                    let s0 = V[i] + V[i + da] + V[i + db] + V[i + da + db], s1 = V[i + dc] + V[i + da + dc] + V[i + db + dc] + V[i + da + db + dc]
                    W[(x * m2 + y) * m2 + z] = (s0 + s1) / 8
                    if marca[(min(a, n - 1) * n + min(b, n - 1)) * n + min(c, n - 1)] { idx.append(Int32((x * m2 + y) * m2 + z)) }
                } } }
            } }
            let ultimo = n2 >= res
            try evalua(idx, m2, &W, ultimo ? 0.45 : 0.2, ultimo ? 1 : 0.45)
            V = W; n = n2; m = m2
        }
        return (V, m)
    }
}
