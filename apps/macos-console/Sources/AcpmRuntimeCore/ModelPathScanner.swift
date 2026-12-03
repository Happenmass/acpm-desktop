import Foundation

public enum ModelPathScanner {
    public static func detectQuant(in directory: URL) -> String? {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return nil
        }

        if let quant = json["quantization"] as? [String: Any],
           let bits = quant["bits"] as? Int
        {
            return "\(bits)bit"
        }

        if let dtype = json["torch_dtype"] as? String {
            switch dtype.lowercased() {
            case "bfloat16", "bf16":
                return "bf16"
            case "float16", "fp16":
                return "fp16"
            default:
                break
            }
        }
        return nil
    }

    public static func isValidModelDirectory(_ directory: URL, capability: String) -> Bool {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }

        if capability == "vad" {
            let seg = directory.appendingPathComponent("segmentation.onnx").path
            let mod = directory.appendingPathComponent("model.onnx").path
            return fm.fileExists(atPath: seg) || fm.fileExists(atPath: mod)
        }

        if capability == "shot" {
            let tn = directory.appendingPathComponent("transnetv2.onnx").path
            let mod = directory.appendingPathComponent("model.onnx").path
            return fm.fileExists(atPath: tn) || fm.fileExists(atPath: mod)
        }

        let configPath = directory.appendingPathComponent("config.json").path
        guard fm.fileExists(atPath: configPath),
              let entries = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        else {
            return false
        }
        let hasSafetensors = entries.contains { $0.pathExtension.lowercased() == "safetensors" }
        if capability == "segment" {
            let vidPrep = directory.appendingPathComponent("video_preprocessor_config.json").path
            let prep = directory.appendingPathComponent("preprocessor_config.json").path
            return hasSafetensors && (fm.fileExists(atPath: vidPrep) || fm.fileExists(atPath: prep))
        }
        return hasSafetensors
    }
}
