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
let e = try TripoSG.volumen(128) { p in stride(from: 0, to: p.count, by: 3).map { 0.7 - (p[$0] * p[$0] + p[$0 + 1] * p[$0 + 1] + p[$0 + 2] * p[$0 + 2]).squareRoot() } }
let vol = Double(e.valores.filter { $0 > 0 }.count) * pow(2.01 / 128, 3); print("esfera", e.n, "volumen", vol, "esperado", 4.0 / 3 * Double.pi * 0.343)
