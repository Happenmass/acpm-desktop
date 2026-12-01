//
//  IncrementalMelSpectrogram.swift
//  MLXAudioSTT
//
//  Created by Prince Canuma on 07/02/2026.
//

import Foundation
import MLX
import MLXAudioCore

/// Computes mel spectrograms incrementally using an overlap-save approach.
///
/// Maintains a rolling buffer of `nFft - hopLength` samples between calls
/// so that STFT frames spanning chunk boundaries are computed correctly.
/// The first chunk uses reflect padding at the start; subsequent chunks
/// overlap with the tail of the previous chunk.
public class IncrementalMelSpectrogram {
    public struct RawLogMelOutput {
        public let logMel: MLXArray
        public let frameMeanSquares: [Float]
    }

    private let nFft: Int
    private let hopLength: Int
    private let nMels: Int
    private let sampleRate: Int

    /// Overlap samples kept between chunks
    private let overlapSize: Int

    /// Pre-computed resources
    private let window: MLXArray
    private let filters: MLXArray

    /// Rolling buffer of leftover samples from previous chunk
    private var overlapBuffer: [Float] = []

    /// Whether this is the first chunk (needs reflect padding)
    private var isFirstChunk: Bool = true

    /// Total mel frames produced so far
    private(set) var totalFrames: Int = 0

    public init(
        sampleRate: Int = 16000,
        nFft: Int = 400,
        hopLength: Int = 160,
        nMels: Int = 128,
        melScale: MelScale = .slaney,
        hannPeriodic: Bool = true
    ) {
        self.sampleRate = sampleRate
        self.nFft = nFft
        self.hopLength = hopLength
        self.nMels = nMels
        self.overlapSize = nFft - hopLength

        self.window = hanningWindow(size: nFft, periodic: hannPeriodic)
        self.filters = melFilters(
            sampleRate: sampleRate,
            nFft: nFft,
            nMels: nMels,
            norm: "slaney",
            melScale: melScale
        )
    }

    /// Normalize raw log10 mel spectrogram (`[numFrames, nMels]`) using Whisper/Qwen3-ASR dynamic range scaling.
    public static func normalizeLogMel(_ logMel: MLXArray) -> MLXArray {
        let maxVal = logMel.max()
        let clamped = MLX.maximum(logMel, maxVal - MLXArray(Float(8.0)))
        return (clamped + MLXArray(Float(4.0))) / MLXArray(Float(4.0))
    }

    /// Process new audio samples and return raw (unnormalized) log10 mel frames plus per-frame energy.
    public func processRawLogMel(samples: [Float]) -> RawLogMelOutput? {
        guard !samples.isEmpty else { return nil }

        let signal: [Float]

        if isFirstChunk {
            // Reflect padding at the start (nFft/2 samples)
            let padSize = nFft / 2
            var prefix: [Float] = []
            if samples.count > 1 {
                let reflectLen = min(padSize, samples.count - 1)
                if reflectLen > 0 {
                    prefix = Array(samples[1...reflectLen].reversed())
                }
            }

            if prefix.isEmpty {
                let fill = samples.first ?? 0
                prefix = [Float](repeating: fill, count: padSize)
            } else if prefix.count < padSize {
                // If samples are shorter than padSize, repeat the reflected prefix
                while prefix.count < padSize {
                    let needed = padSize - prefix.count
                    prefix.append(contentsOf: prefix.prefix(needed))
                }
            }
            signal = prefix + samples
            isFirstChunk = false
        } else {
            // Prepend overlap from previous chunk
            signal = overlapBuffer + samples
        }

        // Calculate how many complete frames we can compute
        let numFrames = max(0, (signal.count - nFft) / hopLength + 1)
        guard numFrames > 0 else {
            // Not enough samples yet - save everything as overlap
            overlapBuffer = signal
            return nil
        }

        // Save leftover samples for next chunk
        let consumedSamples = (numFrames - 1) * hopLength + nFft
        if consumedSamples < signal.count {
            overlapBuffer = Array(signal[(consumedSamples - overlapSize)...])
        } else {
            overlapBuffer = Array(signal.suffix(overlapSize))
        }

        let output = computeRawLogMel(signal: signal, numFrames: numFrames)
        totalFrames += numFrames
        return output
    }

    /// Process new audio samples and return normalized mel frames.
    ///
    /// - Parameter samples: Raw audio samples as Float array
    /// - Returns: Mel spectrogram frames `[newFrames, nMels]`, or nil if not enough samples
    public func process(samples: [Float]) -> MLXArray? {
        guard let output = processRawLogMel(samples: samples) else { return nil }
        return Self.normalizeLogMel(output.logMel)
    }

    /// Process remaining samples at session end and return raw (unnormalized) log10 mel frames.
    public func flushRawLogMel() -> RawLogMelOutput? {
        guard !overlapBuffer.isEmpty else { return nil }

        // Reflect padding at the end (nFft/2 samples), matching DSP.stft / WhisperFeatureExtractor.
        var signal = overlapBuffer
        overlapBuffer = []

        let padSize = nFft / 2
        var suffix: [Float] = []
        if signal.count > 1 {
            let reflectLen = min(padSize, signal.count - 1)
            let start = signal.count - 1 - reflectLen
            let end = signal.count - 1
            if start < end {
                suffix = Array(signal[start..<end].reversed())
            }
        }
        if suffix.isEmpty {
            let fill = signal.last ?? 0
            suffix = [Float](repeating: fill, count: padSize)
        } else if suffix.count < padSize {
            while suffix.count < padSize {
                let needed = padSize - suffix.count
                suffix.append(contentsOf: suffix.prefix(needed))
            }
        }
        signal += suffix

        if signal.count < nFft {
            signal += [Float](repeating: 0, count: nFft - signal.count)
        }

        let rawFrameCount = max(0, (signal.count - nFft) / hopLength + 1)
        // Drop the last centered frame when totalFrames + rawFrameCount > 1, matching DSP.computeMelSpectrogram.
        let numFrames = (totalFrames + rawFrameCount > 1) ? max(0, rawFrameCount - 1) : rawFrameCount
        guard numFrames > 0 else { return nil }

        let output = computeRawLogMel(signal: signal, numFrames: numFrames)
        totalFrames += numFrames
        return output
    }

    /// Process remaining samples at session end.
    public func flush() -> MLXArray? {
        guard let output = flushRawLogMel() else { return nil }
        return Self.normalizeLogMel(output.logMel)
    }

    private func computeRawLogMel(signal: [Float], numFrames: Int) -> RawLogMelOutput {
        let signalArray = MLXArray(signal)
        let framesStacked = asStrided(
            signalArray,
            [numFrames, nFft],
            strides: [hopLength, 1],
            offset: 0
        )

        let meanSquaresArray = (framesStacked * framesStacked).mean(axis: 1)
        let windowed = framesStacked * window
        let fft = MLXFFT.rfft(windowed, axis: 1)
        let magnitudes = MLX.abs(fft).square()
        eval(meanSquaresArray, magnitudes)

        let frameMeanSquares = meanSquaresArray.asArray(Float.self)

        var melSpec = MLX.matmul(magnitudes, filters)
        melSpec = MLX.maximum(melSpec, MLXArray(Float(1e-10)))
        melSpec = MLX.log10(melSpec)
        eval(melSpec)

        return RawLogMelOutput(logMel: melSpec, frameMeanSquares: frameMeanSquares)
    }

    /// Reset state for a new session.
    public func reset() {
        overlapBuffer = []
        isFirstChunk = true
        totalFrames = 0
    }
}
