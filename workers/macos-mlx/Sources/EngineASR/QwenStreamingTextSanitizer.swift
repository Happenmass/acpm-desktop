import Foundation

/// Strips Qwen3-ASR streaming language/marker headers (`language <Lang><asr_text>`)
/// from progressive `(confirmed, provisional)` decoder strings while preserving clean
/// boundary splitting and exposing the detected language label when present.
public enum QwenStreamingTextSanitizer {
    public static func sanitize(
        confirmedRaw: String,
        provisionalRaw: String
    ) -> (confirmed: String, provisional: String, detectedLanguage: String?) {
        let combined = confirmedRaw + provisionalRaw
        let chars = Array(combined)
        let splitOffset = confirmedRaw.count
        var kept = Array(repeating: true, count: chars.count)
        var detectedLanguage: String?

        var idx = 0
        while idx < chars.count {
            guard isHeaderBoundary(chars: chars, at: idx) else {
                idx += 1
                continue
            }
            if let match = matchCompleteHeader(chars: chars, at: idx) {
                if let lang = match.language, lang.lowercased() != "none" {
                    detectedLanguage = lang
                }
                for pos in match.removeRange {
                    kept[pos] = false
                }
                idx = match.nextIndex
                continue
            }
            idx += 1
        }

        // Hide an incomplete `language ...<asr_` prefix currently forming at the tail.
        var lastKeptIndices: [Int] = []
        lastKeptIndices.reserveCapacity(chars.count)
        for i in 0..<chars.count where kept[i] {
            lastKeptIndices.append(i)
        }
        if !lastKeptIndices.isEmpty {
            let tailString = String(lastKeptIndices.map { chars[$0] })
            if let tailStripCount = trailingIncompleteHeaderCount(in: tailString) {
                let startDrop = lastKeptIndices.count - tailStripCount
                for pos in lastKeptIndices[startDrop...] {
                    kept[pos] = false
                }
            }
        }

        var confirmed = ""
        var provisional = ""
        for i in 0..<chars.count where kept[i] {
            if i < splitOffset {
                confirmed.append(chars[i])
            } else {
                provisional.append(chars[i])
            }
        }

        // Collapse leading whitespace uncovered right after stripping an opening header.
        confirmed = trimLeadingSpacesOnly(confirmed)
        if confirmed.isEmpty {
            provisional = trimLeadingSpacesOnly(provisional)
        }
        return (confirmed, provisional, detectedLanguage)
    }

    private struct CompleteHeaderMatch {
        let removeRange: Range<Int>
        let nextIndex: Int
        let language: String?
    }

    private static func isHeaderBoundary(chars: [Character], at index: Int) -> Bool {
        if index == 0 { return true }
        return chars[index - 1].isWhitespace || chars[index - 1] == ">"
    }

    private static func matchCompleteHeader(chars: [Character], at start: Int) -> CompleteHeaderMatch? {
        let count = chars.count
        let asrTag = Array("<asr_text>")
        if startsWithASCII(chars: chars, at: start, pattern: asrTag) {
            var end = start + asrTag.count
            while end < count && chars[end] == " " {
                end += 1
            }
            return CompleteHeaderMatch(removeRange: start..<end, nextIndex: end, language: nil)
        }

        let langPrefix = Array("language ")
        guard startsWithASCIICaseInsensitive(chars: chars, at: start, pattern: langPrefix) else {
            return nil
        }

        var cursor = start + langPrefix.count
        while cursor < count && chars[cursor] == " " {
            cursor += 1
        }
        let langStart = cursor
        while cursor < count && isLanguageChar(chars[cursor]) && (cursor - langStart) < 32 {
            cursor += 1
        }
        let rawLang = String(chars[langStart..<cursor]).trimmingCharacters(in: .whitespaces)
        guard !rawLang.isEmpty, startsWithASCII(chars: chars, at: cursor, pattern: asrTag) else {
            return nil
        }

        var end = cursor + asrTag.count
        while end < count && chars[end] == " " {
            end += 1
        }
        return CompleteHeaderMatch(removeRange: start..<end, nextIndex: end, language: rawLang)
    }

    private static func trailingIncompleteHeaderCount(in text: String) -> Int? {
        // Incomplete `<asr_text>` tag at the very end.
        let lower = text.lowercased()
        let fullTag = "<asr_text>"
        for len in stride(from: min(fullTag.count - 1, lower.count), through: 1, by: -1) {
            let suffix = String(lower.suffix(len))
            if fullTag.hasPrefix(suffix) && !suffix.isEmpty {
                // Also drop immediately preceding `language <Lang>` if attached.
                let prefixBeforeTag = String(text.dropLast(len))
                if let langOffset = matchTrailingLanguagePrefixLength(in: prefixBeforeTag) {
                    return len + langOffset
                }
                if len >= 2 { // `<a` .. `<asr_text` never occurs naturally in dictation
                    return len
                }
            }
        }

        if let langOffset = matchTrailingLanguagePrefixLength(in: text) {
            // Only strip bare `"language"` when at the very start of the stream so real mid-sentence
            // English speech like `"the language "` stays visible unless `<asr_...` starts forming.
            if langOffset == text.count {
                return langOffset
            }
        }
        return nil
    }

    private static func matchTrailingLanguagePrefixLength(in text: String) -> Int? {
        let chars = Array(text)
        guard !chars.isEmpty else { return nil }
        for idx in (0..<chars.count).reversed() {
            guard idx == 0 || chars[idx - 1].isWhitespace else { continue }
            let suffix = String(chars[idx...])
            let lower = suffix.lowercased()
            if "language".hasPrefix(lower) && !lower.isEmpty {
                return chars.count - idx
            }
            if lower.hasPrefix("language ") {
                let rest = suffix.dropFirst("language ".count)
                if rest.count <= 32 && rest.allSatisfy(isLanguageChar) {
                    return chars.count - idx
                }
            }
            if chars[idx].isWhitespace {
                // Stop scanning back further than the latest token boundary once non-matching.
                continue
            }
        }
        return nil
    }

    private static func isLanguageChar(_ c: Character) -> Bool {
        guard let scalar = c.unicodeScalars.first, c.unicodeScalars.count == 1 else { return false }
        return (scalar >= "A" && scalar <= "Z")
            || (scalar >= "a" && scalar <= "z")
            || c == " "
            || c == "-"
    }

    private static func startsWithASCII(chars: [Character], at index: Int, pattern: [Character]) -> Bool {
        guard index + pattern.count <= chars.count else { return false }
        for i in 0..<pattern.count where chars[index + i] != pattern[i] {
            return false
        }
        return true
    }

    private static func startsWithASCIICaseInsensitive(chars: [Character], at index: Int, pattern: [Character]) -> Bool {
        guard index + pattern.count <= chars.count else { return false }
        for i in 0..<pattern.count where chars[index + i].lowercased() != pattern[i].lowercased() {
            return false
        }
        return true
    }

    private static func trimLeadingSpacesOnly(_ s: String) -> String {
        guard let first = s.firstIndex(where: { $0 != " " && $0 != "\t" }) else {
            return ""
        }
        return String(s[first...])
    }
}
