import Foundation
import Testing
@testable import AcpmRuntimeCore

@Suite("ShotModelScanner")
struct ShotModelScannerTests {
    @Test("isValidModelDirectory recognizes transnetv2.onnx and SAM 2.1 layouts")
    func validatesShotAndSam2ModelDirectories() throws {
        let fm = FileManager.default
        let shotRoot = fm.temporaryDirectory.appendingPathComponent("acpm-shot-valid-\(UUID().uuidString)")
        let sam2Root = fm.temporaryDirectory.appendingPathComponent("acpm-sam2-valid-\(UUID().uuidString)")
        try fm.createDirectory(at: shotRoot, withIntermediateDirectories: true)
        try fm.createDirectory(at: sam2Root, withIntermediateDirectories: true)
        defer {
            try? fm.removeItem(at: shotRoot)
            try? fm.removeItem(at: sam2Root)
        }

        #expect(!ModelPathScanner.isValidModelDirectory(shotRoot, capability: "shot"))
        try Data("onnx".utf8).write(to: shotRoot.appendingPathComponent("transnetv2.onnx"))
        #expect(ModelPathScanner.isValidModelDirectory(shotRoot, capability: "shot"))

        #expect(!ModelPathScanner.isValidModelDirectory(sam2Root, capability: "segment"))
        try Data("{}".utf8).write(to: sam2Root.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: sam2Root.appendingPathComponent("video_preprocessor_config.json"))
        try Data("weights".utf8).write(to: sam2Root.appendingPathComponent("model.safetensors"))
        #expect(ModelPathScanner.isValidModelDirectory(sam2Root, capability: "segment"))
    }
}
