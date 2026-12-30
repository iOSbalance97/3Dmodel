import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct Inicio: View {
    @EnvironmentObject var t: Taller
    @State private var hoja: [PhotosPickerItem] = []
    @State private var sueltas: [PhotosPickerItem] = []
    @State private var archivos = false
    @State private var verPuntos = false
    @State private var verModelo = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    PhotosPicker(selection: $hoja, maxSelectionCount: 1, matching: .images) {
                        Label("Una hoja con varias caras del personaje", systemImage: "person.3.sequence.fill")
                    }
                    PhotosPicker(selection: $sueltas, maxSelectionCount: 4, matching: .images) {
                        Label("Una foto, o una por cada lado", systemImage: "photo.on.rectangle.angled")
                    }
                    Button { archivos = true } label: { Label("Elegir desde Archivos", systemImage: "folder") }
                } footer: {
                    Text("Lo que mejor sale: cuerpo entero, brazos separados del cuerpo, frente, perfil y espalda a la misma altura, y fondo liso de un color que no lleve el personaje.")
                }
                if !t.figuras.isEmpty { vistas; ajustes; accion }
                Section("Motor de esculpido") { ia }
            }
            .navigationTitle("Molde3D")
            .toolbar { if !t.figuras.isEmpty { Button("Vaciar", role: .destructive) { t.vaciar() } } }
            .navigationDestination(isPresented: $verPuntos) { EditorPuntos() }
            .navigationDestination(isPresented: $verModelo) { if let m = t.malla { Visor(malla: m, nota: t.nota) } }
            .fileImporter(isPresented: $archivos, allowedContentTypes: [.image], allowsMultipleSelection: true) { r in
                guard case .success(let us) = r else { return }
                let d = us.compactMap { u -> Data? in
                    let p = u.startAccessingSecurityScopedResource(); defer { if p { u.stopAccessingSecurityScopedResource() } }
                    return try? Data(contentsOf: u)
                }
                Task { await t.anadir(d) }
            }
            .onChange(of: hoja) { cargar(hoja) { hoja = [] } }
            .onChange(of: sueltas) { cargar(sueltas) { sueltas = [] } }
            .alert("Aviso", isPresented: Binding(get: { t.error != nil }, set: { if !$0 { t.error = nil } })) { Button("Vale") {} } message: { Text(t.error ?? "") }
            .overlay { if let o = t.ocupado { Espera(texto: o, avance: t.avance) { t.pararCreacion() } } }
        }
    }

    private func cargar(_ l: [PhotosPickerItem], _ fin: () -> Void) {
        guard !l.isEmpty else { return }
        fin()
        Task {
            var d: [Data] = []
            for i in l { if let x = try? await i.loadTransferable(type: Data.self) { d.append(x) } }
            await t.anadir(d)
        }
    }

    private var vistas: some View {
        Section {
            ForEach(t.figuras) { f in
                HStack(spacing: 14) {
                    Image(uiImage: f.miniatura).resizable().scaledToFit().frame(width: 84, height: 120)
                        .background(.white.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                    Picker("Vista", selection: Binding(get: { f.papel }, set: { t.cambiar(f.id, a: $0) })) {
                        ForEach(Papel.allCases) { Text($0.nombre).tag($0) }
                    }
                    .labelsHidden()
                }
            }
            Picker("Recorte", selection: $t.ajustes.recorte) { ForEach(Recorte.allCases) { Text($0.rawValue).tag($0) } }
                .onChange(of: t.ajustes.recorte) { Task { await t.analizar() } }
        } header: { Text("Vistas encontradas") } footer: {
            Text("Corrige lo que no cuadre. En los perfiles cuenta hacia dónde mira el personaje en la imagen.")
        }
    }

    private var ajustes: some View {
        Section("Modelo") {
            Button { verPuntos = true } label: { Label("Ajustar articulaciones", systemImage: "figure.arms.open") }.disabled(t.puntos.isEmpty)
            Picker("Detalle", selection: $t.ajustes.triangulos) {
                Text("Ligero (10.000)").tag(10_000); Text("Juego (30.000)").tag(30_000); Text("Alto (80.000)").tag(80_000); Text("Máximo (150.000)").tag(150_000)
            }
            Stepper("Altura: \(t.ajustes.altura.formatted(.number.precision(.fractionLength(2)))) m", value: $t.ajustes.altura, in: 0.3...4, step: 0.05)
        }
    }

    private var accion: some View {
        Section {
            Button {
                Task { if await t.crear() { verModelo = true } }
            } label: { Text("Crear modelo 3D").bold().frame(maxWidth: .infinity) }
            .disabled(!t.hayFrente || t.ocupado != nil || t.progreso != nil)
        }
    }

    @ViewBuilder private var ia: some View {
        if let p = t.progreso {
            ProgressView(value: p) { Text(p >= 1 ? "Comprobando el archivo…" : "Descargando: \(Int(p * 100)) %") }
            Button("Cancelar") { t.cancelarDescarga() }
        } else if t.iaLista {
            Toggle("Esculpir con IA", isOn: $t.ajustes.usarIA)
            if t.ajustes.usarIA {
                Picker("Calidad", selection: $t.ajustes.calidad) { ForEach(Calidad.allCases) { Text($0.rawValue).tag($0) } }
                Text("«Rápida» es solo para probar. «Máxima» usa los ajustes del modelo original y es bastante más lenta: mejor con el iPhone cargando.").font(.footnote).foregroundStyle(.secondary)
                Button("Probar otra variante") { t.ajustes.semilla = UInt64.random(in: 1...9999) }
                Text("Variante \(String(t.ajustes.semilla)). Si no te convence el resultado, cambia de variante y créalo otra vez.").font(.footnote).foregroundStyle(.secondary)
                Text("La última forma queda guardada: si solo cambias el detalle, las articulaciones, la altura o las vistas de espalda y perfil, se rehace sin volver a esculpir.").font(.footnote).foregroundStyle(.secondary)
            }
            Button("Borrar el motor (libera 2,1 GB)", role: .destructive) { t.borrarIA() }
        } else {
            Text("TripoSG esculpe la cara, el pelo y la ropa en tu iPhone. Se descarga una vez y luego funciona sin internet.")
                .font(.footnote).foregroundStyle(.secondary)
            Button("Descargar el motor (2,1 GB)") { Task { await t.descargarIA() } }
        }
    }
}

struct Espera: View {
    let texto: String
    var avance: Double?
    var parar: () -> Void = {}
    var body: some View {
        ZStack {
            Color.black.opacity(0.55).ignoresSafeArea()
            VStack(spacing: 14) {
                if let avance {
                    Text(texto).multilineTextAlignment(.center)
                    ProgressView(value: avance)
                    Text("\(Int(avance * 100)) %").monospacedDigit()
                    Button("Cancelar", role: .cancel, action: parar)
                } else { ProgressView().controlSize(.large); Text(texto).multilineTextAlignment(.center) }
            }
                .padding(28).background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20)).padding(40)
        }
    }
}

/// Arrastrar las articulaciones sobre la vista frontal.
struct EditorPuntos: View {
    @EnvironmentObject var t: Taller
    @State private var activo: Int?
    static let nombres = ["Cabeza", "Cuello", "Hombro izq.", "Codo izq.", "Muñeca izq.", "Hombro der.", "Codo der.", "Muñeca der.",
                          "Cadera izq.", "Rodilla izq.", "Tobillo izq.", "Cadera der.", "Rodilla der.", "Tobillo der."]
    static let lineas = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13)]

    var body: some View {
        VStack {
            Text(activo.map { Self.nombres[$0] } ?? "Arrastra cada punto a su sitio").font(.headline).padding(.top)
            if let f = t.figuras.first(where: { $0.papel == .frente }) {
                GeometryReader { g in
                    let e = min((g.size.width - 40) / CGFloat(f.imagen.ancho), (g.size.height - 40) / CGFloat(f.imagen.alto))
                    let w = CGFloat(f.imagen.ancho) * e, h = CGFloat(f.imagen.alto) * e
                    let ox = (g.size.width - w) / 2, oy = (g.size.height - h) / 2
                    let en = { (p: CGPoint) in CGPoint(x: ox + p.x * w, y: oy + p.y * h) }
                    ZStack {
                        Image(uiImage: f.miniatura).resizable().frame(width: w, height: h).position(x: g.size.width / 2, y: g.size.height / 2)
                        Path { c in for (a, b) in Self.lineas where t.puntos.count > max(a, b) { c.move(to: en(t.puntos[a])); c.addLine(to: en(t.puntos[b])) } }
                            .stroke(.cyan.opacity(0.8), lineWidth: 2)
                        ForEach(t.puntos.indices, id: \.self) { i in
                            Circle().fill(activo == i ? .yellow : .orange).stroke(.black, lineWidth: 1.5).frame(width: 18, height: 18).position(en(t.puntos[i]))
                        }
                    }
                    .contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                        if activo == nil {
                            let d = t.puntos.map { hypot(en($0).x - v.startLocation.x, en($0).y - v.startLocation.y) }
                            if let m = d.min(), m < 44 { activo = d.firstIndex(of: m) }
                        }
                        if let a = activo { t.puntos[a] = CGPoint(x: min(1, max(0, (v.location.x - ox) / w)), y: min(1, max(0, (v.location.y - oy) / h))) }
                    }.onEnded { _ in activo = nil })
                }
            }
            Text("«Izq.» es la izquierda del personaje, que en la imagen queda a la derecha.").font(.footnote).foregroundStyle(.secondary).padding()
        }
        .navigationTitle("Articulaciones").navigationBarTitleDisplayMode(.inline)
        .toolbar { Button("Restablecer") { t.proponerPuntos() } }
    }
}
