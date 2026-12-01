import Foundation
import Testing
import MLX
import MLXAudioCore

@testable import MLXAudioSTT

struct IncrementalMelSpectrogramTests {
    private static func ensureMetallib() {
        guard GPU.metallib == nil else { return }
        if let envPath = ProcessInfo.processInfo.environment["ACPM_TEST_METALLIB"],
           FileManager.default.fileExists(atPath: envPath)
        {
            GPU.metallib = URL(fileURLWithPath: envPath)
            return
        }
        var dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        for _ in 0..<8 {
            let candidate = dir.appendingPathComponent(".cache/mlx-metallib/0.33.0/default.metallib")
            if FileManager.default.fileExists(atPath: candidate.path) {
                GPU.metallib = candidate
                return
            }
            dir = dir.deletingLastPathComponent()
        }
    }

    @Test func firstChunkSingleSampleDoesNotCrash() {
        Self.ensureMetallib()
        let mel = IncrementalMelSpectrogram(sampleRate: 16000, nFft: 400, hopLength: 160, nMels: 128)
        let out = mel.process(samples: [0.1])
        #expect(out == nil)
    }

    @Test func firstChunkTwoSamplesDoesNotCrash() {
        Self.ensureMetallib()
        let mel = IncrementalMelSpectrogram(sampleRate: 16000, nFft: 400, hopLength: 160, nMels: 128)
        let out = mel.process(samples: [0.1, -0.2])
        #expect(out == nil)
    }

    @Test func streamingRawLogMelMatchesOfflineComputeMelSpectrogram() {
        Self.ensureMetallib()
        let sampleRate = 16000
        let totalSamples = 172_800 // 10.80s
        var audio = [Float](repeating: 0, count: totalSamples)
        for i in 0..<totalSamples {
            let t = Float(i) / Float(sampleRate)
            audio[i] = 0.25 * sin(2 * .pi * 220 * t)
                + 0.15 * sin(2 * .pi * 880 * t)
                + 0.05 * cos(2 * .pi * 2400 * t)
        }

        let offline = computeMelSpectrogram(
            audio: MLXArray(audio),
            sampleRate: sampleRate,
            nFft: 400,
            hopLength: 160,
            nMels: 128,
            melScale: .slaney,
            hannPeriodic: true
        )

        let inc = IncrementalMelSpectrogram(
            sampleRate: sampleRate,
            nFft: 400,
            hopLength: 160,
            nMels: 128,
            melScale: .slaney,
            hannPeriodic: true
        )
        var rawChunks: [MLXArray] = []
        let chunkSize = 5120 // 320ms
        var offset = 0
        while offset < audio.count {
            let end = min(offset + chunkSize, audio.count)
            if let out = inc.processRawLogMel(samples: Array(audio[offset..<end])) {
                rawChunks.append(out.logMel)
            }
            offset = end
        }
        if let tail = inc.flushRawLogMel() {
            rawChunks.append(tail.logMel)
        }

        let combinedRaw = MLX.concatenated(rawChunks, axis: 0)
        let streamingNorm = IncrementalMelSpectrogram.normalizeLogMel(combinedRaw)
        eval(offline, streamingNorm)

        #expect(streamingNorm.shape == offline.shape)
        guard streamingNorm.shape == offline.shape else { return }
        let maxDiff = MLX.abs(streamingNorm - offline).max().item(Float.self)
        #expect(maxDiff < 2e-4)
    }

    @Test func perWindowNormalizationIsolatesQuietTailFromLoudHead() {
        Self.ensureMetallib()
        let sampleRate = 16000
        // 8.0s loud burst (amplitude 0.9) followed by 3.0s quiet speech-level sine (amplitude 0.03)
        let window1Count = 128_000
        let window2Count = 48_000
        var window1 = [Float](repeating: 0, count: window1Count)
        var window2 = [Float](repeating: 0, count: window2Count)
        for i in 0..<window1Count {
            let t = Float(i) / Float(sampleRate)
            window1[i] = 0.9 * sin(2 * .pi * 440 * t)
        }
        for i in 0..<window2Count {
            let t = Float(i) / Float(sampleRate)
            window2[i] = 0.03 * sin(2 * .pi * 300 * t)
        }

        let inc = IncrementalMelSpectrogram(sampleRate: sampleRate, nFft: 400, hopLength: 160, nMels: 128)
        let raw1 = inc.processRawLogMel(samples: window1)!
        let raw2 = inc.processRawLogMel(samples: window2)!
        let tail = inc.flushRawLogMel()

        let w2Raw = tail != nil ? MLX.concatenated([raw2.logMel, tail!.logMel], axis: 0) : raw2.logMel
        // raw1 ends at frame 798 (127680); raw2[0..2] cover boundary frames (127840, 128000, 128160)
        // touching window1, while raw2[3...] aligns 1:1 with w2Offline[2...] (purely inside window2).
        let w2PureRaw = w2Raw[3...]
        let w2StreamingNorm = IncrementalMelSpectrogram.normalizeLogMel(w2PureRaw)

        let w2Offline = computeMelSpectrogram(
            audio: MLXArray(window2),
            sampleRate: sampleRate,
            nFft: 400,
            hopLength: 160,
            nMels: 128,
            melScale: .slaney,
            hannPeriodic: true
        )[2...]
        eval(w2StreamingNorm, w2Offline)

        #expect(raw1.logMel.dim(0) > 0)
        #expect(w2StreamingNorm.shape == w2Offline.shape)
        guard w2StreamingNorm.shape == w2Offline.shape else { return }
        let maxDiff = MLX.abs(w2StreamingNorm - w2Offline).max().item(Float.self)
        #expect(maxDiff < 1e-4)
    }

    @Test func qwenStreamingTextMergerHandlesCJKAndMixedOverlaps() {
        #expect(
            QwenStreamingTextMerger.merge(
                base: "可以配置到 CutFlow 项目里的一个。",
                segment: "项目里的一个 Skill 包的示例。"
            ) == "可以配置到 CutFlow 项目里的一个 Skill 包的示例。"
        )
        #expect(
            QwenStreamingTextMerger.merge(
                base: "然后。",
                segment: "然后我们就开始"
            ) == "然后我们就开始"
        )
        #expect(
            QwenStreamingTextMerger.merge(
                base: "稀奇古怪的。",
                segment: "稀奇古怪的。"
            ) == "稀奇古怪的。"
        )
        #expect(
            QwenStreamingTextMerger.merge(
                base: "可以配置到 CutFlow 项目里的一个。",
                segment: "你的一个 Skill 包的示例。"
            ) == "可以配置到 CutFlow 项目里的一个 Skill 包的示例。"
        )
        #expect(
            QwenStreamingTextMerger.merge(
                base: "创建出。",
                segment: "一点创建出来一个工具"
            ) == "创建出来一个工具"
        )
        #expect(
            QwenStreamingTextMerger.merge(
                base: "language Chinese<asr_text>第一段",
                segment: "language Chinese<asr_text>第一段后面"
            ) == "第一段后面"
        )
        #expect(
            QwenStreamingTextMerger.merge(
                base: "we should build a",
                segment: "build a fast tool"
            ) == "we should build a fast tool"
        )
    }
}

