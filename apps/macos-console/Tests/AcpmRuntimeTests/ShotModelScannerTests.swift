import Foundation
import Testing
@testable import AcpmRuntimeCore

@Suite("ShotModelScanner")
struct ShotModelScannerTests {
    @Test("isValidModelDirectory recognizes transnetv2.onnx for shot capability")
    func validatesShotModelDirectory() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("acpm-shot-valid-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        #expect(!ModelPathScanner.isValidModelDirectory(root, capability: "shot"))
        try Data("onnx".utf8).write(to: root.appendingPathComponent("transnetv2.onnx"))
        #expect(ModelPathScanner.isValidModelDirectory(root, capability: "shot"))
    }

    @Test("scanDefaultLocations discovers video-shot-transnetv2 from HuggingFace Hub cache")
    func discoversTransNetV2FromHFHub() throws {
        let fm = FileManager.default
        let fakeHome = fm.temporaryDirectory.appendingPathComponent("acpm-shot-home-\(UUID().uuidString)")
        let snapDir = fakeHome
            .appendingPathComponent(".cache/huggingface/hub/models--elya5--transnetv2/snapshots/e1cfcb717af91e41ffb84b5fd851505682c576ee")
        let refsDir = fakeHome
            .appendingPathComponent(".cache/huggingface/hub/models--elya5--transnetv2/refs")
        try fm.createDirectory(at: snapDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: refsDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: fakeHome) }

        try "e1cfcb717af91e41ffb84b5fd851505682c576ee".write(
            to: refsDir.appendingPathComponent("main"),
            atomically: true,
            encoding: .utf8
        )
        try Data("onnx-stub".utf8).write(to: snapDir.appendingPathComponent("transnetv2.onnx"))

        let found = ModelPathScanner.scanDefaultLocations(homeDirectory: fakeHome, bundleResourcesURL: nil)
        let shot = try #require(found.first(where: { $0.modelId == "video-shot-transnetv2" }))
        #expect(shot.capability == "shot")
        #expect(shot.detectedQuant == "fp32")
        #expect(shot.path == snapDir.resolvingSymlinksInPath().path)
    }
}
