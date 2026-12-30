import SceneKit
import SwiftUI

struct Visor: View {
    let malla: Malla
    let nota: String?
    @State private var modo = 0
    @State private var andar = false

    var body: some View {
        VStack(spacing: 0) {
            Escena(malla: malla, modo: modo, andar: andar)
            VStack(spacing: 12) {
                if let nota { Text(nota).font(.footnote).foregroundStyle(.secondary) }
                Text("\(malla.indices.count / 3) triángulos · \(malla.padres.count) huesos · textura de \(malla.atlas.ancho) px")
                    .font(.footnote).foregroundStyle(.secondary)
                Picker("Ver", selection: $modo) { Text("Color").tag(0); Text("Arcilla").tag(1); Text("Malla").tag(2) }.pickerStyle(.segmented)
                HStack {
                    Toggle(isOn: $andar) { Label("Probar a andar", systemImage: "figure.walk") }.toggleStyle(.button)
                    Spacer()
                    ShareLink(item: malla.archivo) { Label("Compartir GLB", systemImage: "square.and.arrow.up") }.buttonStyle(.borderedProminent)
                }
            }
            .padding()
        }
        .navigationTitle("Modelo").navigationBarTitleDisplayMode(.inline)
    }
}

struct Escena: UIViewRepresentable {
    let malla: Malla
    let modo: Int
    let andar: Bool

    final class Memoria { var material = SCNMaterial(); var huesos: [SCNNode] = []; var textura: CGImage?; var andando = false }
    func makeCoordinator() -> Memoria { Memoria() }

    func makeUIView(context: Context) -> SCNView {
        let v = SCNView()
        v.backgroundColor = UIColor(white: 0.13, alpha: 1)
        v.allowsCameraControl = true
        v.autoenablesDefaultLighting = true
        v.antialiasingMode = .multisampling4X
        let e = SCNScene(); v.scene = e
        let c = context.coordinator
        c.textura = malla.atlas.cgImage

        let nv = malla.posiciones.count / 3
        func fuente(_ d: [Float], _ s: SCNGeometrySource.Semantic, _ k: Int) -> SCNGeometrySource {
            SCNGeometrySource(data: d.withUnsafeBufferPointer { Data(buffer: $0) }, semantic: s, vectorCount: nv, usesFloatComponents: true,
                              componentsPerVector: k, bytesPerComponent: 4, dataOffset: 0, dataStride: k * 4)
        }
        let g = SCNGeometry(sources: [fuente(malla.posiciones, .vertex, 3), fuente(malla.normales, .normal, 3), fuente(malla.uv, .texcoord, 2)],
                            elements: [SCNGeometryElement(indices: malla.indices, primitiveType: .triangles)])
        c.material.lightingModel = .physicallyBased
        c.material.roughness.contents = 0.85
        c.material.metalness.contents = 0.0
        g.materials = [c.material]
        let nodo = SCNNode(geometry: g)
        e.rootNode.addChildNode(nodo)

        let nh = malla.padres.count
        if nh > 0 {
            let p = { (i: Int) in SCNVector3(malla.huesos[i * 3], malla.huesos[i * 3 + 1], malla.huesos[i * 3 + 2]) }
            var inversas: [NSValue] = []
            for i in 0..<nh {
                let n = SCNNode(), a = p(i), padre = Int(malla.padres[i])
                if padre >= 0 {
                    let b = p(padre)
                    n.position = SCNVector3(a.x - b.x, a.y - b.y, a.z - b.z)
                    c.huesos[padre].addChildNode(n)
                } else { n.position = a; e.rootNode.addChildNode(n) }
                c.huesos.append(n)
                inversas.append(NSValue(scnMatrix4: SCNMatrix4MakeTranslation(-a.x, -a.y, -a.z)))
            }
            let pesos = fuente(malla.pesoVertice, .boneWeights, 4)
            let ind = SCNGeometrySource(data: malla.huesoVertice.withUnsafeBufferPointer { Data(buffer: $0) }, semantic: .boneIndices, vectorCount: nv,
                                        usesFloatComponents: false, componentsPerVector: 4, bytesPerComponent: 2, dataOffset: 0, dataStride: 8)
            let s = SCNSkinner(baseGeometry: g, bones: c.huesos, boneInverseBindTransforms: inversas, boneWeights: pesos, boneIndices: ind)
            s.skeleton = c.huesos[0]
            nodo.skinner = s
        }
        let (lo, hi) = g.boundingBox
        let alto = max(hi.y - lo.y, hi.x - lo.x)
        let camara = SCNNode(); camara.camera = SCNCamera(); camara.camera?.fieldOfView = 35
        camara.camera?.zNear = 0.01
        camara.position = SCNVector3(0, (lo.y + hi.y) / 2, alto * 2.0)
        e.rootNode.addChildNode(camara); v.pointOfView = camara
        v.defaultCameraController.target = SCNVector3(0, (lo.y + hi.y) / 2, 0)
        v.defaultCameraController.interactionMode = .orbitTurntable
        return v
    }

    func updateUIView(_ v: SCNView, context: Context) {
        let c = context.coordinator
        c.material.fillMode = modo == 2 ? .lines : .fill
        if modo == 0, let t = c.textura { c.material.diffuse.contents = t } else { c.material.diffuse.contents = UIColor(white: 0.78, alpha: 1) }
        guard c.huesos.count == 22, andar != c.andando else { return }
        c.andando = andar
        // Hueso, eje y amplitud en grados de un paso.
        let paso: [(Int, SCNVector3, Float, Float)] = [
            (14, SCNVector3(1, 0, 0), -26, 24), (18, SCNVector3(1, 0, 0), 24, -26),
            (15, SCNVector3(1, 0, 0), 6, 42), (19, SCNVector3(1, 0, 0), 42, 6),
            (7, SCNVector3(1, 0, 0), 22, -22), (11, SCNVector3(1, 0, 0), -22, 22),
            (8, SCNVector3(1, 0, 0), -12, -32), (12, SCNVector3(1, 0, 0), -32, -12),
            (2, SCNVector3(0, 1, 0), 5, -5)]
        for (i, eje, a, b) in paso {
            let h = c.huesos[i]
            h.removeAllAnimations()
            guard andar else { continue }
            let k = CABasicAnimation(keyPath: "rotation")
            k.fromValue = NSValue(scnVector4: SCNVector4(eje.x, eje.y, eje.z, a * .pi / 180))
            k.toValue = NSValue(scnVector4: SCNVector4(eje.x, eje.y, eje.z, b * .pi / 180))
            k.duration = 0.55; k.autoreverses = true; k.repeatCount = .infinity
            k.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            h.addAnimation(k, forKey: "andar")
        }
    }
}
