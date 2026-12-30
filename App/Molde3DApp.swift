import SwiftUI

@main
struct Molde3DApp: App {
    @StateObject private var taller = Taller()
    init() { MotorIA.borrarAnterior() }
    var body: some Scene {
        WindowGroup {
            Inicio()
                .environmentObject(taller)
                .preferredColorScheme(.dark)
                .tint(.orange)
        }
    }
}
