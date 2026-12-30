import Foundation
import MLX
@testable import TripoSG

// Uso: ProbarMotor <carpeta de pesos> <carpeta de referencias>
let pesos = URL(fileURLWithPath: CommandLine.arguments[1]), ref = URL(fileURLWithPath: CommandLine.arguments[2])
setvbuf(stdout, nil, _IONBF, 0)
if CommandLine.arguments.contains("cpu") { Device.setDefault(device: Device(.cpu)) }
let r = try loadArrays(url: ref.appendingPathComponent("ref.safetensors"))
func compara(_ n: String, _ a: MLXArray, _ b: MLXArray) {
    let x = a.asType(.float32).reshaped([-1]), y = b.asType(.float32).reshaped([-1])
    print("PARIDAD Swift", n, a.shape, "error rel", (((x - y) * (x - y)).sum().sqrt() / (y * y).sum().sqrt()).item(Float.self))
}
let h = DType.float16
do { let p = try Pesos(pesos.appendingPathComponent("imagen.safetensors")); compara("imagen", TripoSG.imagen(p, r["px"]!.asType(h)), r["imagen"]!) }
do { let p = try Pesos(pesos.appendingPathComponent("red.safetensors")); let t = Date(); compara("red", TripoSG.red(p, r["x"]!.asType(h), 500, r["imagen"]!.asType(h)), r["red"]!); print("tiempo red", Date().timeIntervalSince(t)) }
do { let p = try Pesos(pesos.appendingPathComponent("forma.safetensors")); let v = TripoSG.campo(p, TripoSG.forma(p, r["x"]!.asType(h)), r["pts"]!.asArray(Float.self)); compara("forma", MLXArray(v), r["forma"]!) }
print("memoria pico MB", Memory.peakMemory >> 20)
// Esfera: comprueba el muestreo de grueso a fino.
let e = try TripoSG.volumen(128) { (p: [Float]) -> [Float] in
    var r = [Float]()
    for i in stride(from: 0, to: p.count, by: 3) {
        let a: Float = p[i] * p[i], b: Float = p[i + 1] * p[i + 1], c: Float = p[i + 2] * p[i + 2]
        r.append(0.7 - (a + b + c).squareRoot())
    }
    return r
}
let dentro = Double(e.valores.filter { $0 > 0 }.count), celda: Double = 2.01 / 128
let vol = dentro * celda * celda * celda
print("esfera", e.n, "volumen", vol, "esperado", 1.4368)
// Se ejecuta en GitHub con los pesos reales.
