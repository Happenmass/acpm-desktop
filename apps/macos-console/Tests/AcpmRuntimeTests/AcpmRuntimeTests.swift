import AcpmClient
import AcpmRuntimeCore
import CFNetwork
import Foundation
import os
import Testing

struct AcpmRuntimeTests {
    @Test func advisesHardwareTiersAndFormatsCounters() {
        let g8 = HardwareAdvisor.advise(physicalMemoryBytes: 8 * 1_073_741_824)
        #expect(g8.tier == .compact8GB)
        #expect(g8.ramGB == 8)

        let g16 = HardwareAdvisor.advise(physicalMemoryBytes: 16 * 1_073_741_824)
        #expect(g16.tier == .balanced16GB)
        #expect(g16.recommendedModels.contains("speech-vad-pyannote"))

        let g36 = HardwareAdvisor.advise(physicalMemoryBytes: 36 * 1_073_741_824)
        #expect(g36.tier == .pro24GBPlus)
        #expect(g36.recommendedModels.contains("qwen3-tts-1.7b"))

        #expect(HardwareAdvisor.formatIdleCountdown(1100) == "18m 20s")
        #expect(HardwareAdvisor.formatIdleCountdown(45) == "45s")
        #expect(HardwareAdvisor.formatIdleCountdown(3660) == "1h 1m")
        #expect(HardwareAdvisor.formatIdleCountdown(1200, compact: true) == "20m")
        #expect(HardwareAdvisor.formatIdleCountdown(1198, compact: true) == "20m")
        #expect(HardwareAdvisor.formatIdleCountdown(1141, compact: true) == "20m")
        #expect(HardwareAdvisor.formatIdleCountdown(1140, compact: true) == "19m")
        #expect(HardwareAdvisor.formatIdleCountdown(61, compact: true) == "2m")
        #expect(HardwareAdvisor.formatIdleCountdown(60, compact: true) == "1m")
        #expect(HardwareAdvisor.formatIdleCountdown(59, compact: true) == "59s")
        #expect(HardwareAdvisor.formatIdleCountdown(0, compact: true) == "0s")
        #expect(HardwareAdvisor.formatIdleCountdown(3600, compact: true) == "1h 0m")
        #expect(HardwareAdvisor.formatIdleCountdown(3660, compact: true) == "1h 1m")
        #expect(HardwareAdvisor.formatBytes(1_073_741_824) == "1.00 GB")

        let failure = DiagnosticFailure(
            timestampMs: 1763872800000,
            requestId: "req-xyz",
            caller: "yanmo-ime",
            modelId: "yanmo-correct-4b-cot",
            operation: "chat_completions",
            stage: "MODEL_PREPARE",
            code: .modelNotInstalled,
            detail: "MISSING_WEIGHT_FILES",
            nativeCode: nil,
            elapsedMs: 12
        )
        let copied = HardwareAdvisor.formatFailureDiagnostic(failure)
        #expect(copied.contains("request_id=req-xyz"))
        #expect(copied.contains("detail=MISSING_WEIGHT_FILES"))
    }

    @Test @MainActor func viewModelAppliesSystemEventsLive() {
        let vm = RuntimeViewModel()
        vm.models = [
            ModelStatusInfo(
                id: "yanmo-correct-4b-cot",
                capability: "llm",
                displayName: "Yanmo 4B CoT",
                selectedVariant: "darwin-arm64-mlx-8bit",
                installed: true,
                state: "STOPPED",
                pinPolicy: "auto",
                idleTimeoutSec: 1200,
                memory: ResourceVectorDTO(unifiedMB: 0)
            ),
        ]
        vm.config = SystemConfigResponse(
            budgetTier: "balanced",
            effectiveBudget: ResourceVectorDTO(unifiedMB: 16000),
            dataDir: "/tmp/data",
            modelsDir: "/tmp/data/models",
            voicesDir: "/tmp/data/voices",
            configPath: "/tmp/data/config.json",
            httpBaseUrl: "http://127.0.0.1:18790"
        )

        vm.applySystemEvent(.modelStateChanged(
            modelId: "yanmo-correct-4b-cot",
            state: "WARM",
            memory: ResourceVectorDTO(unifiedMB: 5265),
            tsMs: 123
        ))
        #expect(vm.models.first?.state == "WARM")
        #expect(vm.models.first?.memory.totalMB == 5265)
        #expect(vm.models.first?.idleRemainingSec == 1200)

        vm.applySystemEvent(.downloadProgress(ModelDownloadState(
            modelId: "qwen3-asr-0.6b",
            variantId: "darwin-arm64-mlx-4bit",
            status: .downloading,
            downloadedBytes: 512,
            totalBytes: 1024,
            filesCompleted: 0,
            filesTotal: 1,
            sha256Verified: false,
            updatedAt: "2026-11-23T12:00:00Z"
        )))
        #expect(vm.downloads["qwen3-asr-0.6b"]?.downloadedBytes == 512)

        vm.applySystemEvent(.batchProgress(SpeechBatchState(
            batchId: "sb_1",
            model: "qwen3-tts-1.7b",
            status: .running,
            total: 4,
            completed: 2,
            failed: 0,
            createdAt: "2026-11-23T12:00:00Z",
            updatedAt: "2026-11-23T12:00:05Z",
            items: []
        )))
        #expect(vm.batches.first?.completed == 2)

        vm.applySystemEvent(.configChanged(
            budgetTier: "eco",
            budget: ResourceVectorDTO(unifiedMB: 9800)
        ))
        #expect(vm.config?.budgetTier == "eco")
        #expect(vm.config?.effectiveBudget.totalMB == 9800)
        #expect(vm.liveEvents.count >= 2)
    }

    @Test func resolvesDaemonSpecFromWorkspaceOrBundledLayout() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("acpm-console-test-\(UUID().uuidString)")
        let contents = tmp.appendingPathComponent("AcpmRuntime.app/Contents")
        let macos = contents.appendingPathComponent("MacOS")
        let helpers = contents.appendingPathComponent("Helpers")
        let resources = contents.appendingPathComponent("Resources")
        try FileManager.default.createDirectory(at: macos, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: helpers, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: resources, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let daemon = helpers.appendingPathComponent("acpmd")
        let mlx = helpers.appendingPathComponent("acpm-worker-mlx")
        let speech = helpers.appendingPathComponent("acpm-worker-speech")
        let reg = resources.appendingPathComponent("default-registry.json")
        for execURL in [daemon, mlx, speech] {
            try Data("#!/bin/sh\nexit 0\n".utf8).write(to: execURL)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: execURL.path)
        }
        try Data("{}".utf8).write(to: reg)

        let infoPlist = contents.appendingPathComponent("Info.plist")
        try Data(
            """
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
            <plist version="1.0"><dict>
              <key>CFBundleIdentifier</key><string>com.acpm.test.runtime</string>
              <key>CFBundleExecutable</key><string>AcpmRuntime</string>
            </dict></plist>
            """.utf8
        ).write(to: infoPlist)
        let appExe = macos.appendingPathComponent("AcpmRuntime")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: appExe)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: appExe.path)

        let appBundle = try #require(Bundle(url: tmp.appendingPathComponent("AcpmRuntime.app")))
        let spec = try #require(DaemonSupervisor.resolveDaemonLaunchSpec(bundle: appBundle))
        #expect(spec.executableURL.path == daemon.path)
        #expect(spec.arguments.contains("--worker-mlx-bin"))
        #expect(spec.arguments.contains("--worker-speech-bin"))
        #expect(spec.arguments.contains(reg.path))
    }

    @Test func sanitizedDaemonEnvironmentStripsAmbientProxyAndPropagatesConfiguredProxy() {
        let base: [String: String] = [
            "HOME": "/Users/test",
            "PATH": "/usr/bin:/bin",
            "http_proxy": "http://127.0.0.1:49516",
            "https_proxy": "http://127.0.0.1:49516",
            "HTTP_PROXY": "http://127.0.0.1:49516",
            "HTTPS_PROXY": "http://127.0.0.1:49516",
            "ALL_PROXY": "socks5://127.0.0.1:49516",
            "SSL_CERT_FILE": "/tmp/proxy_cert.pem",
            "CURL_CA_BUNDLE": "/tmp/proxy_cert.pem",
            "REQUESTS_CA_BUNDLE": "/tmp/proxy_cert.pem",
            "ACPM_DOWNLOAD_PROXY": "http://127.0.0.1:9999",
        ]

        let clean = DaemonSupervisor.sanitizedDaemonEnvironment(base: base, configuredProxyURL: "  ")
        #expect(clean["HOME"] == "/Users/test")
        #expect(clean["PATH"] == "/usr/bin:/bin")
        #expect(clean["http_proxy"] == nil)
        #expect(clean["https_proxy"] == nil)
        #expect(clean["HTTP_PROXY"] == nil)
        #expect(clean["HTTPS_PROXY"] == nil)
        #expect(clean["ALL_PROXY"] == nil)
        #expect(clean["SSL_CERT_FILE"] == nil)
        #expect(clean["CURL_CA_BUNDLE"] == nil)
        #expect(clean["REQUESTS_CA_BUNDLE"] == nil)
        #expect(clean["ACPM_DOWNLOAD_PROXY"] == nil)

        let withProxy = DaemonSupervisor.sanitizedDaemonEnvironment(
            base: base,
            configuredProxyURL: "  socks5://127.0.0.1:7897  "
        )
        #expect(withProxy["HTTP_PROXY"] == nil)
        #expect(withProxy["SSL_CERT_FILE"] == nil)
        #expect(withProxy["ACPM_DOWNLOAD_PROXY"] == "socks5://127.0.0.1:7897")
    }

    @Test func scansLocalMLXAndVadDirectoriesDeterministically() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("acpm-scanner-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let llm9bSibling = root.appendingPathComponent(".cache/codex/models/yanmo-polish/2026-11-23/qwen38-9b-distill-sft-v6-mlx8")
        let hf4bRepo = root.appendingPathComponent(".cache/huggingface/hub/models--Happenmasss--yanmo-correct-4b-cot-mlx-8bit")
        let hf4bSnap = hf4bRepo.appendingPathComponent("snapshots/rev4b")
        let hf9bRepo = root.appendingPathComponent(".cache/huggingface/hub/models--Happenmasss--yanmo-correct-9b-cot-mlx-8bit")
        let hf9bSnap = hf9bRepo.appendingPathComponent("snapshots/rev9b")
        let nonMlxAsrDir = root.appendingPathComponent(".cache/huggingface/hub/models--Qwen--Qwen3-ASR-0.6B-hf/snapshots/snap0")
        let asrDir = root.appendingPathComponent(".cache/huggingface/hub/models--mlx-community--Qwen3-ASR-0.6B-4bit/snapshots/snap1")
        let ttsVoiceDesign = root.appendingPathComponent(".cache/huggingface/local-models/mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16")
        let ttsDir = root.appendingPathComponent(".cache/huggingface/local-models/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16")
        let vadDir = root.appendingPathComponent("AppResources/models/speech-vad-pyannote")
        for dir in [llm9bSibling, hf4bSnap, hf9bSnap, nonMlxAsrDir, asrDir, ttsVoiceDesign, ttsDir, vadDir] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try FileManager.default.createDirectory(at: hf4bRepo.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: hf9bRepo.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try Data("rev4b".utf8).write(to: hf4bRepo.appendingPathComponent("refs/main"))
        try Data("rev9b".utf8).write(to: hf9bRepo.appendingPathComponent("refs/main"))

        for dir in [llm9bSibling, hf4bSnap, hf9bSnap] {
            try Data(#"{"model_type":"qwen3_5","quantization":{"bits":8,"group_size":64}}"#.utf8)
                .write(to: dir.appendingPathComponent("config.json"))
            try Data("weights".utf8).write(to: dir.appendingPathComponent("model.safetensors"))
        }

        try Data(#"{"model_type":"qwen3_asr","torch_dtype":"bfloat16"}"#.utf8)
            .write(to: nonMlxAsrDir.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(to: nonMlxAsrDir.appendingPathComponent("model.safetensors"))

        try Data(#"{"model_type":"qwen3_asr","quantization":{"bits":4,"group_size":64}}"#.utf8)
            .write(to: asrDir.appendingPathComponent("config.json"))
        try Data("weights".utf8).write(to: asrDir.appendingPathComponent("model.safetensors"))

        for dir in [ttsVoiceDesign, ttsDir] {
            try Data(#"{"model_type":"qwen3_tts","torch_dtype":"bfloat16"}"#.utf8)
                .write(to: dir.appendingPathComponent("config.json"))
            try Data("weights".utf8).write(to: dir.appendingPathComponent("model.safetensors"))
        }

        try Data("onnx".utf8).write(to: vadDir.appendingPathComponent("segmentation.onnx"))

        #expect(ModelPathScanner.detectQuant(in: hf4bSnap) == "8bit")
        #expect(ModelPathScanner.detectQuant(in: asrDir) == "4bit")
        #expect(ModelPathScanner.detectQuant(in: ttsDir) == "bf16")
        #expect(ModelPathScanner.isValidModelDirectory(hf4bSnap, capability: "llm"))
        #expect(ModelPathScanner.isValidModelDirectory(vadDir, capability: "vad"))
    }

    @Test func exportsRedactedDiagnosticsWithoutBearerTokenOrPayloads() throws {
        let secretToken = "sk-acpm-super-secret-bearer-token-999"
        let discJSON = """
        {
          "version": 1,
          "pid": 777,
          "started_at": "2026-11-23T15:00:00Z",
          "http_base_url": "http://127.0.0.1:18790",
          "native_ipc_path": "/tmp/acpm.sock",
          "token": "\(secretToken)",
          "platform": "darwin-arm64",
          "capabilities": ["llm", "asr", "tts", "vad"],
          "mdns_hostname": "acpm.local",
          "mdns_base_url": "http://acpm.local:18790"
        }
        """
        let disc = try JSONDecoder().decode(RuntimeDiscovery.self, from: Data(discJSON.utf8))
        let cfg = SystemConfigResponse(
            budgetTier: "balanced",
            effectiveBudget: ResourceVectorDTO(unifiedMB: 16000),
            dataDir: "/tmp/data",
            modelsDir: "/tmp/data/models",
            voicesDir: "/tmp/data/voices",
            configPath: "/tmp/data/config.json",
            mdnsHostname: "acpm.local",
            mdnsBaseUrl: "http://acpm.local:18790",
            httpBaseUrl: "http://127.0.0.1:18790"
        )
        let status = SystemStatusResponse(
            platform: "darwin-arm64",
            pid: 777,
            budget: ResourceVectorDTO(unifiedMB: 16000),
            used: ResourceVectorDTO(unifiedMB: 140),
            memoryPressure: "normal",
            thermalState: "nominal",
            loadedModels: [],
            activeRequests: 0,
            queuedRequests: 0,
            callerCounts: ["yanmo-ime": 3]
        )

        let data = try DiagnosticsExporter.buildJSONData(
            appVersion: "0.2.0",
            hardware: HardwareAdvisor.advise(physicalMemoryBytes: 24 * 1_073_741_824),
            connected: true,
            discovery: disc,
            status: status,
            models: [],
            config: cfg,
            recentFailures: []
        )
        let rawText = String(decoding: data, as: UTF8.self)
        #expect(!rawText.contains(secretToken))
        #expect(!rawText.contains(#""token""#))
        #expect(rawText.contains("acpm.local"))
        #expect(rawText.contains("yanmo-ime"))

        let decoded = try JSONDecoder().decode(RedactedDiagnosticsBundle.self, from: data)
        #expect(decoded.appVersion == "0.2.0")
        #expect(decoded.hostRamGB == 24)
        #expect(decoded.systemStatus?.pid == 777)
    }

    @Test @MainActor func managesAppearanceTabsToastAndOnboardingState() throws {
        let suiteName = "com.acpm.test.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        #expect(ConsoleTab.allCases.count == 5)
        #expect(ConsoleTab.allCases.contains(.playground))
        #expect(ConsoleTab.allCases.contains(.voices))

        let vm = RuntimeViewModel(userDefaults: defaults)
        #expect(vm.appearance == .system)
        #expect(vm.hasCompletedOnboarding == false)
        #expect(vm.statusBarVisualState == .offline)

        vm.connected = true
        #expect(vm.statusBarVisualState == .idle)

        vm.models = [
            ModelStatusInfo(
                id: "yanmo-correct-4b-cot",
                capability: "llm",
                displayName: "Yanmo 4B CoT",
                selectedVariant: "darwin-arm64-mlx-8bit",
                installed: true,
                state: "RUNNING",
                pinPolicy: "auto",
                idleTimeoutSec: 1200,
                memory: ResourceVectorDTO(unifiedMB: 5100)
            ),
        ]
        #expect(vm.statusBarVisualState == .busy)
        #expect(vm.hasActiveRuntimeWork == true)

        vm.appearance = .dark
        vm.completeOnboarding(navigateToPlayground: true)
        #expect(vm.selectedTab == .playground)

        vm.showToast("测试提示", kind: .success)
        #expect(vm.toast?.message == "测试提示")
        #expect(vm.toast?.kind == .success)

        vm.showToast("严重错误", kind: .error)
        #expect(vm.toast?.kind == .error)
        #expect(vm.lastErrorMessage == "严重错误")

        #expect(RuntimeViewModel.abbreviateHomePath("/Users/demo/models/a", homePath: "/Users/demo") == "~/models/a")
        #expect(RuntimeViewModel.localizedBatchStatus(.completedWithErrors) == "部分失败")
        #expect(RuntimeViewModel.localizedDownloadStatus(.verifying) == "校验中")

        let vmReloaded = RuntimeViewModel(userDefaults: defaults)
        #expect(vmReloaded.appearance == .dark)
        #expect(vmReloaded.hasCompletedOnboarding == true)
    }

    @Test func comparesSemanticVersionsAccurately() {
        #expect(AppUpdater.isNewerVersion("v0.2.1", than: "0.2.0"))
        #expect(AppUpdater.isNewerVersion("0.3.0", than: "0.2.9"))
        #expect(AppUpdater.isNewerVersion("1.0.0", than: "0.9.9"))
        #expect(AppUpdater.isNewerVersion("0.2.1", than: "0.2.1-beta.1"))
        #expect(!AppUpdater.isNewerVersion("0.2.0", than: "0.2.0"))
        #expect(!AppUpdater.isNewerVersion("v0.2.0", than: "0.2.1"))
        #expect(!AppUpdater.isNewerVersion("0.2.1-rc.1", than: "0.2.1"))
        #expect(!AppUpdater.isNewerVersion("invalid", than: "0.2.0"))
    }

    @Test func parsesGitHubLatestReleaseAndRejectsDraftOrUntrustedHost() throws {
        let validJSON = """
        {
          "tag_name": "v0.2.1",
          "name": "AcpmRuntime v0.2.1",
          "body": "Bug fixes and auto updater.",
          "html_url": "https://github.com/Happenmass/acpm-desktop/releases/tag/v0.2.1",
          "draft": false,
          "prerelease": false,
          "assets": [
            {
              "name": "AcpmRuntime-macos-arm64.dmg",
              "browser_download_url": "https://github.com/Happenmass/acpm-desktop/releases/download/v0.2.1/AcpmRuntime-macos-arm64.dmg",
              "size": 48945216,
              "digest": "sha256:51281786126c8db9282200fc26ecb9627d9885927933143484bce9868413ced3"
            },
            {
              "name": "AcpmRuntime-macos-arm64.dmg.sha256",
              "browser_download_url": "https://objects.githubusercontent.com/github-production-release-asset/AcpmRuntime-macos-arm64.dmg.sha256",
              "size": 94
            }
          ]
        }
        """
        let parsedUpdate = try AppUpdater.parseLatestRelease(Data(validJSON.utf8), currentVersion: "0.2.0")
        let update = try #require(parsedUpdate)
        #expect(update.version == "0.2.1")
        #expect(update.dmgSize == 48945216)
        #expect(update.expectedSHA256 == "51281786126c8db9282200fc26ecb9627d9885927933143484bce9868413ced3")
        #expect(update.sha256URL != nil)

        #expect(try AppUpdater.parseLatestRelease(Data(validJSON.utf8), currentVersion: "0.2.1") == nil)

        let draftJSON = validJSON.replacingOccurrences(of: "\"draft\": false", with: "\"draft\": true")
        #expect(try AppUpdater.parseLatestRelease(Data(draftJSON.utf8), currentVersion: "0.2.0") == nil)

        let untrustedJSON = validJSON.replacingOccurrences(
            of: "https://github.com/Happenmass/acpm-desktop/releases/download/v0.2.1/AcpmRuntime-macos-arm64.dmg",
            with: "https://evil.example.com/AcpmRuntime-macos-arm64.dmg"
        )
        #expect(throws: AppUpdaterError.self) {
            _ = try AppUpdater.parseLatestRelease(Data(untrustedJSON.utf8), currentVersion: "0.2.0")
        }
    }

    @Test func parsesAndComputesSHA256Checksums() throws {
        let validHash = "51281786126C8DB9282200FC26ECB9627D9885927933143484BCE9868413CED3"
        #expect(AppUpdater.parseSHA256Text("\(validHash)  AcpmRuntime-macos-arm64.dmg\n") == validHash.lowercased())
        #expect(AppUpdater.parseSHA256Text("sha256:\(validHash)") == validHash.lowercased())
        #expect(AppUpdater.parseSHA256Text("not-a-hash") == nil)

        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("acpm-sha-test-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Data("hello acpm".utf8).write(to: tmp)
        let computed = try AppUpdater.sha256Hex(of: tmp)
        #expect(computed == "ddc3d3c580e15abd99578210327d2830155dc51338410b75b2a290187f2a7645")
    }

    @Test func validatesWritableAppBundleInstallTargets() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("acpm-target-test-\(UUID().uuidString)")
        let appURL = tmp.appendingPathComponent("AcpmRuntime.app", isDirectory: true)
        try FileManager.default.createDirectory(at: appURL, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let writable = AppUpdater.resolveInstallTarget(bundleURL: appURL)
        #expect(writable == .writableApp(appURL.resolvingSymlinksInPath()))

        let nonApp = AppUpdater.resolveInstallTarget(bundleURL: tmp.appendingPathComponent("AcpmRuntime"))
        #expect(!nonApp.isWritableApp)

        let dmgVolumeApp = URL(fileURLWithPath: "/Volumes/AcpmRuntime/AcpmRuntime.app")
        #expect(!AppUpdater.resolveInstallTarget(bundleURL: dmgVolumeApp).isWritableApp)

        let teamOutput = """
        Identifier=com.acpm.desktop.runtime
        TeamIdentifier=299DDXTQH5
        """
        #expect(AppUpdater.extractTeamIdentifier(fromCodesignOutput: teamOutput) == "299DDXTQH5")
        #expect(AppUpdater.extractTeamIdentifier(fromCodesignOutput: "TeamIdentifier=not set") == nil)
    }

    @Test func parsesUpdateProxyURLConfigurations() throws {
        #expect(try AppUpdater.parseProxyURL("") == nil)
        #expect(try AppUpdater.parseProxyURL("   \n ") == nil)

        let bare = try #require(try AppUpdater.parseProxyURL("127.0.0.1:7890"))
        #expect(bare.scheme == "http")
        #expect(bare.host == "127.0.0.1")
        #expect(bare.port == 7890)
        #expect(!bare.isSocks)
        #expect((bare.connectionProxyDictionary[kCFNetworkProxiesHTTPSEnable as String] as? Int) == 1)

        let http = try #require(try AppUpdater.parseProxyURL("http://127.0.0.1:8888/"))
        #expect(http.scheme == "http")
        #expect(http.port == 8888)

        let socks = try #require(try AppUpdater.parseProxyURL("socks5://127.0.0.1:7891"))
        #expect(socks.isSocks)
        #expect(socks.host == "127.0.0.1")
        #expect(socks.port == 7891)
        #expect((socks.connectionProxyDictionary[kCFNetworkProxiesSOCKSEnable as String] as? Int) == 1)

        for bad in ["ftp://127.0.0.1:21", "http://127.0.0.1", "http://127.0.0.1:99999", "not a proxy"] {
            #expect(throws: AppUpdaterError.self) {
                _ = try AppUpdater.parseProxyURL(bad)
            }
        }
    }

    @Test func downloadsFileViaBackgroundURLSessionAndComputesSHA256() async throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("acpm-dl-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let srcURL = tmp.appendingPathComponent("source.dmg")
        let dstURL = tmp.appendingPathComponent("downloaded.dmg")
        let payload = Data(repeating: 0x5A, count: 2 * 1024 * 1024)
        try payload.write(to: srcURL)
        let expectedHash = try AppUpdater.sha256Hex(of: srcURL)

        let config = try AppUpdater.makeSessionConfiguration(
            proxyURLString: "",
            requestTimeout: 10,
            resourceTimeout: 30
        )
        let progressState = OSAllocatedUnfairLock<Int64>(initialState: 0)
        try await AppUpdater.downloadFile(
            request: URLRequest(url: srcURL),
            to: dstURL,
            fallbackTotalBytes: Int64(payload.count),
            configuration: config
        ) { downloaded, _, _ in
            progressState.withLock { $0 = max($0, downloaded) }
        }

        let actualHash = try AppUpdater.sha256Hex(of: dstURL)
        #expect(actualHash == expectedHash)
        let observedDownloaded = progressState.withLock { $0 }
        #expect(observedDownloaded >= 0)
    }

    @Test @MainActor func skillSyncManagerInstallsDetectsOutdatedProtectsModifiedAndAutoSyncs() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("acpm-skill-sync-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let bundledDir = root.appendingPathComponent("Bundle/Resources/skills/acpm-audio", isDirectory: true)
        let homeDir = root.appendingPathComponent("Home", isDirectory: true)
        let appSupportDir = root.appendingPathComponent("AppSupport", isDirectory: true)
        for dir in [
            bundledDir.appendingPathComponent("references", isDirectory: true),
            bundledDir.appendingPathComponent("scripts", isDirectory: true),
            homeDir.appendingPathComponent(".gemini/config/skills", isDirectory: true),
            homeDir.appendingPathComponent(".agents/skills/acpm-audio", isDirectory: true),
            homeDir.appendingPathComponent(".claude/skills/acpm-audio", isDirectory: true),
        ] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        try Data("# acpm-audio v1\n".utf8).write(to: bundledDir.appendingPathComponent("SKILL.md"))
        try Data("ref v1\n".utf8).write(to: bundledDir.appendingPathComponent("references/api-reference.md"))
        try Data("print('v1')\n".utf8).write(to: bundledDir.appendingPathComponent("scripts/acpm_audio.py"))

        // Outdated external directory copy (like npx skills) in ~/.agents/skills/acpm-audio
        let agentsSkill = homeDir.appendingPathComponent(".agents/skills/acpm-audio")
        try Data("# acpm-audio old\n".utf8).write(to: agentsSkill.appendingPathComponent("SKILL.md"))

        // Locally modified copy with prior manifest in ~/.claude/skills/acpm-audio
        let claudeSkill = homeDir.appendingPathComponent(".claude/skills/acpm-audio")
        try Data("# acpm-audio custom edited\n".utf8).write(to: claudeSkill.appendingPathComponent("SKILL.md"))
        let priorManifest = SkillManifest(
            skillName: SkillSyncManager.skillName,
            appVersion: "0.2.1",
            contentSHA256: String(repeating: "a", count: 64),
            files: ["SKILL.md": String(repeating: "a", count: 64)]
        )
        try SkillSyncManager.writeManifest(priorManifest, to: claudeSkill)

        let suiteName = "com.acpm.skill.test.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let manager = SkillSyncManager(
            userDefaults: defaults,
            homeDirectory: homeDir,
            applicationSupportDirectory: appSupportDir,
            bundledSkillDirectory: bundledDir,
            appVersion: "0.2.2"
        )

        #expect(manager.hasBundledSkill)
        let initialByKind = Dictionary(uniqueKeysWithValues: manager.targets.map { ($0.kind, $0) })
        #expect(initialByKind[.antigravity]?.status == .notInstalled)
        #expect(initialByKind[.agents]?.status == .outdated(installedVersion: nil))
        #expect(initialByKind[.claude]?.status == .locallyModified(baseVersion: "0.2.1"))

        // Install Antigravity target as managed symlink
        try manager.syncTarget(.antigravity)
        let afterInstall = Dictionary(uniqueKeysWithValues: manager.targets.map { ($0.kind, $0) })
        #expect(afterInstall[.antigravity]?.status == .synced)
        #expect(afterInstall[.antigravity]?.installMode == .managedSymlink)

        // Startup auto-sync upgrades outdated ~/.agents copy without overwriting ~/.claude local edits
        let syncedCount = manager.performStartupCheckAndAutoSync()
        #expect(syncedCount == 1)
        let afterAuto = Dictionary(uniqueKeysWithValues: manager.targets.map { ($0.kind, $0) })
        #expect(afterAuto[.agents]?.status == .synced)
        #expect(afterAuto[.agents]?.installMode == .managedSymlink)
        #expect(afterAuto[.claude]?.status == .locallyModified(baseVersion: "0.2.1"))

        // Explicit force overwrite syncs modified target
        try manager.syncTarget(.claude, forceOverwriteModified: true)
        let afterForce = Dictionary(uniqueKeysWithValues: manager.targets.map { ($0.kind, $0) })
        #expect(afterForce[.claude]?.status == .synced)

        // Simulate app upgrade to 0.2.3 changing bundled SKILL.md -> managed copy updates on launch
        try Data("# acpm-audio v2\n".utf8).write(to: bundledDir.appendingPathComponent("SKILL.md"))
        let upgraded = SkillSyncManager(
            userDefaults: defaults,
            homeDirectory: homeDir,
            applicationSupportDirectory: appSupportDir,
            bundledSkillDirectory: bundledDir,
            appVersion: "0.2.3"
        )
        let upgradedCount = upgraded.performStartupCheckAndAutoSync()
        #expect(upgradedCount == 3)
        for kind in [SkillTargetKind.antigravity, .agents, .claude] {
            let st = upgraded.targets.first { $0.kind == kind }
            #expect(st?.status == .synced)
            #expect(st?.installedVersion == "0.2.3")
        }
    }

    @Test @MainActor func viewModelHandlesMultiClipVoiceSelectionAndMatchState() async throws {
        let vm = RuntimeViewModel()
        let json = """
        {
          "voice_id": "v_multi1",
          "name": "阳光播客男",
          "reference_text": "大家好",
          "language": "zh",
          "duration_ms": 4000,
          "sha256": "abc",
          "created_at": "2026-12-03T00:00:00Z",
          "clip_count": 194,
          "total_duration_ms": 1450000,
          "default_clip_id": "c_001",
          "tags": ["intro", "forensic"]
        }
        """
        let profile = try JSONDecoder().decode(VoiceProfile.self, from: Data(json.utf8))
        #expect(profile.clipCount == 194)
        #expect(profile.totalDurationMs == 1450000)
        #expect(profile.tags == ["intro", "forensic"])

        vm.voices = [profile]
        await vm.selectVoice(nil)
        #expect(vm.selectedVoiceId == nil)
        #expect(vm.selectedVoiceClips.isEmpty)
        vm.playgroundTTSMatchedClipId = "c_001"
        vm.playgroundTTSMatchedScore = 0.875
        #expect(vm.playgroundTTSMatchedClipId == "c_001")
    }

    @Test func modelActivityTrackerHoldsBusyAcrossRapidTransitionsWithoutSleep() {
        var tracker = ModelActivityTracker(holdDuration: .seconds(2))
        let t0 = Date(timeIntervalSince1970: 1_000)

        func makeModel(state: String, pinPolicy: String = "auto", remaining: UInt64? = 1200) -> ModelStatusInfo {
            ModelStatusInfo(
                id: "qwen3-asr-1.7b",
                capability: "asr",
                displayName: "Qwen3 ASR 1.7B",
                selectedVariant: "darwin-arm64-mlx-8bit",
                runtimeId: "mlx-swift",
                installed: true,
                state: state,
                pinPolicy: pinPolicy,
                idleTimeoutSec: 1200,
                idleRemainingSec: remaining,
                memory: ResourceVectorDTO(unifiedMB: 2400)
            )
        }

        // WARM -> RUNNING triggers visual change and sets hold.
        #expect(tracker.recordState(modelId: "qwen3-asr-1.7b", previousRawState: "WARM", newState: "RUNNING", now: t0) == true)
        let runningPres = tracker.presentation(for: makeModel(state: "RUNNING", remaining: nil), now: t0)
        #expect(runningPres.effectiveState == "RUNNING")
        #expect(runningPres.idleRemainingSec == nil)
        #expect(runningPres.isBusy == true)

        // Rapid RUNNING -> WARM (at t0 + 0.2s) holds busy without visual change.
        let t1 = t0.addingTimeInterval(0.2)
        #expect(tracker.recordState(modelId: "qwen3-asr-1.7b", previousRawState: "RUNNING", newState: "WARM", now: t1) == false)
        let heldWarm = makeModel(state: "WARM", remaining: 1200)
        let heldPres = tracker.presentation(for: heldWarm, now: t1.addingTimeInterval(1.0))
        #expect(heldPres.effectiveState == "RUNNING")
        #expect(heldPres.idleRemainingSec == nil)
        #expect(heldPres.isBusy == true)

        // Polling sync with WARM preserves active hold until expiry.
        tracker.sync(models: [heldWarm], now: t1.addingTimeInterval(1.0))
        #expect(tracker.presentation(for: heldWarm, now: t1.addingTimeInterval(1.5)).effectiveState == "RUNNING")

        // Next chunk RUNNING extends hold without visual flip.
        let t2 = t1.addingTimeInterval(1.5)
        #expect(tracker.recordState(modelId: "qwen3-asr-1.7b", previousRawState: "WARM", newState: "RUNNING", now: t2) == false)

        // After hold expires past t2 + 2.0s, presentation reveals authoritative server countdown (Some or nil).
        let tExpired = t2.addingTimeInterval(2.1)
        #expect(tracker.pruneExpired(now: tExpired) == ["qwen3-asr-1.7b"])
        let settledWithCountdown = tracker.presentation(for: makeModel(state: "WARM", remaining: 1198), now: tExpired)
        #expect(settledWithCountdown.effectiveState == "WARM")
        #expect(settledWithCountdown.idleRemainingSec == 1198)
        #expect(settledWithCountdown.isBusy == false)

        let settledAsrStream = tracker.presentation(for: makeModel(state: "WARM", remaining: nil), now: tExpired)
        #expect(settledAsrStream.effectiveState == "WARM")
        #expect(settledAsrStream.idleRemainingSec == nil)

        // Terminal states (UNLOADING / STOPPED) clear active holds immediately.
        #expect(tracker.recordState(modelId: "qwen3-asr-1.7b", previousRawState: "WARM", newState: "RUNNING", now: tExpired) == true)
        #expect(tracker.recordState(modelId: "qwen3-asr-1.7b", previousRawState: "RUNNING", newState: "WARM", now: tExpired.addingTimeInterval(0.1)) == false)
        #expect(tracker.recordState(modelId: "qwen3-asr-1.7b", previousRawState: "WARM", newState: "UNLOADING", now: tExpired.addingTimeInterval(0.2)) == true)
        #expect(tracker.nextExpiryDate == nil)
        #expect(tracker.presentation(for: makeModel(state: "STOPPED", remaining: nil), now: tExpired.addingTimeInterval(0.3)).effectiveState == "STOPPED")
    }

    @Test @MainActor func viewModelStabilizesPresentationAndEventsDuringStreaming() async throws {
        let vm = RuntimeViewModel(runningReleaseDelay: .milliseconds(120))
        vm.connected = true
        let initialModel = ModelStatusInfo(
            id: "qwen3-asr-1.7b",
            capability: "asr",
            displayName: "Qwen3 ASR 1.7B",
            selectedVariant: "darwin-arm64-mlx-8bit",
            runtimeId: "mlx-swift",
            installed: true,
            state: "WARM",
            pinPolicy: "auto",
            idleTimeoutSec: 1200,
            idleRemainingSec: 900,
            memory: ResourceVectorDTO(unifiedMB: 2400)
        )
        vm.models = [initialModel]
        vm.status = SystemStatusResponse(
            platform: "darwin-arm64",
            pid: 100,
            budget: ResourceVectorDTO(unifiedMB: 16000),
            used: ResourceVectorDTO(unifiedMB: 2400),
            memoryPressure: "normal",
            thermalState: "nominal",
            loadedModels: [initialModel],
            activeRequests: 0,
            queuedRequests: 0,
            callerCounts: [:]
        )

        // WARM -> WARM preserves existing countdown rather than resetting to 1200s.
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "WARM",
            memory: ResourceVectorDTO(unifiedMB: 2400),
            tsMs: 100
        ))
        #expect(vm.models.first?.idleRemainingSec == 900)
        #expect(vm.liveEvents.isEmpty)

        // Transition to RUNNING updates presentation, marks busy, and preserves runtimeId.
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "RUNNING",
            memory: ResourceVectorDTO(unifiedMB: 2500),
            tsMs: 200
        ))
        let runningModel = try #require(vm.models.first)
        #expect(runningModel.runtimeId == "mlx-swift")
        #expect(vm.modelPresentation(for: runningModel).effectiveState == "RUNNING")
        #expect(vm.modelPresentation(for: runningModel).idleRemainingSec == nil)
        #expect(vm.statusBarVisualState == .busy)
        #expect(vm.displayedActiveRequests == 1)
        let eventsAfterRun = vm.liveEvents.count
        #expect(eventsAfterRun == 1)

        // Rapid WARM <-> RUNNING between chunks keeps presentation busy with zero extra liveEvents.
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "WARM",
            memory: ResourceVectorDTO(unifiedMB: 2500),
            tsMs: 250
        ))
        let warmRaw = try #require(vm.models.first)
        #expect(warmRaw.state == "WARM")
        #expect(vm.modelPresentation(for: warmRaw).effectiveState == "RUNNING")
        #expect(vm.modelPresentation(for: warmRaw).idleRemainingSec == nil)
        #expect(vm.statusBarVisualState == .busy)
        #expect(vm.liveEvents.count == eventsAfterRun)

        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "RUNNING",
            memory: ResourceVectorDTO(unifiedMB: 2520),
            tsMs: 300
        ))
        #expect(vm.liveEvents.count == eventsAfterRun)

        // After final WARM event and hold expiry, presentation settles cleanly back to WARM.
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "WARM",
            memory: ResourceVectorDTO(unifiedMB: 2520),
            tsMs: 350
        ))
        try await Task.sleep(for: .milliseconds(250))
        let settledRaw = try #require(vm.models.first)
        #expect(vm.modelPresentation(for: settledRaw).effectiveState == "WARM")
        #expect(vm.modelPresentation(for: settledRaw).idleRemainingSec == 1200)
        #expect(vm.statusBarVisualState == .idle)
        #expect(vm.displayedActiveRequests == 0)
        #expect(vm.liveEvents.count == eventsAfterRun + 1)

        // Terminal state immediately interrupts any active hold.
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "RUNNING",
            memory: ResourceVectorDTO(unifiedMB: 2520),
            tsMs: 700
        ))
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "WARM",
            memory: ResourceVectorDTO(unifiedMB: 2520),
            tsMs: 720
        ))
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "UNLOADING",
            memory: ResourceVectorDTO(unifiedMB: 0),
            tsMs: 740
        ))
        let unloadingRaw = try #require(vm.models.first)
        #expect(vm.modelPresentation(for: unloadingRaw).effectiveState == "UNLOADING")
        #expect(vm.modelPresentation(for: unloadingRaw).idleRemainingSec == nil)
        vm.applySystemEvent(.modelStateChanged(
            modelId: "qwen3-asr-1.7b",
            state: "STOPPED",
            memory: ResourceVectorDTO(unifiedMB: 0),
            tsMs: 760
        ))
        let stoppedRaw = try #require(vm.models.first)
        #expect(vm.modelPresentation(for: stoppedRaw).effectiveState == "STOPPED")
        #expect(vm.statusBarVisualState == .idle)
    }

    @Test @MainActor func tracksAvailableModelUpdatesAndPreservesMtpFieldsAcrossStateEvents() {
        let vm = RuntimeViewModel()
        vm.models = [
            ModelStatusInfo(
                id: "yanmo-correct-4b-cot",
                capability: "llm",
                displayName: "Yanmo 4B CoT",
                selectedVariant: "darwin-arm64-mlx-8bit",
                installed: true,
                state: "STOPPED",
                pinPolicy: "auto",
                idleTimeoutSec: 1200,
                memory: ResourceVectorDTO(unifiedMB: 0),
                mtpPath: "/tmp/mtp-v17",
                mtpEnabled: true,
                installSource: .managed,
                installedRevision: "v14",
                availableRevision: "v17",
                updateAvailable: true,
                updateDownloadBytes: 2_000_000
            ),
            ModelStatusInfo(
                id: "qwen3-asr-1.7b",
                capability: "asr",
                displayName: "Qwen3 ASR",
                installed: true,
                state: "STOPPED",
                pinPolicy: "auto",
                idleTimeoutSec: 600,
                memory: ResourceVectorDTO(unifiedMB: 0)
            ),
        ]
        #expect(vm.availableModelUpdateCount == 1)

        vm.applySystemEvent(.modelStateChanged(
            modelId: "yanmo-correct-4b-cot",
            state: "WARM",
            memory: ResourceVectorDTO(unifiedMB: 5130),
            tsMs: 999
        ))
        let updated = vm.models.first { $0.id == "yanmo-correct-4b-cot" }
        #expect(updated?.mtpEnabled == true)
        #expect(updated?.mtpPath == "/tmp/mtp-v17")
        #expect(updated?.updateAvailable == true)
        #expect(updated?.availableRevision == "v17")

        vm.applySystemEvent(.modelUpdatesChecked(
            checkedAt: "2026-12-07T12:05:00Z",
            updatesAvailable: 1,
            modelIds: ["yanmo-correct-4b-cot"]
        ))
        #expect(vm.liveEvents.first?.kind == "模型更新")
    }
}
