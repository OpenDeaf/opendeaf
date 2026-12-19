# OpenDeaf iOS App (`apps/ios`)

Native SwiftUI + RealityKit + CoreML / Apple MLX iOS client for **OpenDeaf1** — designed to translate spoken and written Cantonese (and 60+ languages) into continuous 55-bone 3D Hong Kong Sign Language (HKSL) **100% offline in airplane mode**, or optionally connect to a self-hosted `services/bridge` server on your LAN.

## Requirements

- Xcode 16+ / iOS 18.0+ (iPhone or iPad with Apple Silicon recommended for on-device CoreML/MLX inference)
- Swift Package dependencies (resolved automatically via `Package.resolved`):
  - [`VRMKit` / `VRMRealityKit`](https://github.com/tattn/VRMKit)
  - [`libwebp-Xcode`](https://github.com/SDWebImage/libwebp-Xcode)

## 1. Add a 3D Humanoid Avatar (`.vrm`)

To keep this Apache-2.0 source repository lightweight and cleanly separated from third-party 3D mesh assets, `OpenDeafHuman.vrm` (~24 MB) is **not committed to git**.

1. Place any **VRM 0.x or VRM 1.0** humanoid avatar (ideally with 52 ARKit facial blendshapes for HKSL non-manual markers) at:
   ```text
   apps/ios/OpenDeaf/Resources/OpenDeafHuman.vrm
   ```
   For example, you can use a CC BY 4.0 VRM avatar from [TLTMedia/valid-vrm-avatars](https://github.com/TLTMedia/valid-vrm-avatars) (derived from Google VALID; see [OpenDeaf/Resources/CREDITS.md](OpenDeaf/Resources/CREDITS.md) for attribution).
2. Re-register the `.vrm` file in the Xcode project (either drag it into `OpenDeaf/Resources` in Xcode with **Copy Bundle Resources** checked, or run):
   ```sh
   python3 apps/ios/generate_xcodeproj.py
   ```
   > Note: You can also import a custom `.vrm` file at runtime inside the app's **Settings** sheet without rebuilding.

## 2. Download Offline Model Weights (`OpenDeaf1-0.8B`)

Download the 588 MB airplane-mode Apple Silicon bundle from Hugging Face:

- **[`OpenDeaf/OpenDeaf1-0.8B`](https://huggingface.co/OpenDeaf/OpenDeaf1-0.8B)** (Apple MLX 4-bit planner + CoreML `MotionCFMStep.mlpackage` + `MotionVAEDecode.mlpackage` + FP16 HKSL lexicon bank)

Place or import the `.opendeaf` bundle through the in-app **Offline Model Manager** in **Settings**, or via Finder / Files app sharing into the app's Documents directory.

## 3. Configure Signing & Build in Xcode

1. Open `apps/ios/OpenDeaf.xcodeproj` in Xcode.
2. Select the `OpenDeaf` and `OpenDeafTests` targets -> **Signing & Capabilities**.
3. Choose your own **Apple Developer Team** (the repository ships with `DEVELOPMENT_TEAM = ""`) and customize the Bundle Identifier if installing on a physical device.
4. Build and run (`Cmd+R`) on iOS Simulator or a connected iPhone.

## 4. Optional Local Bridge Mode

For real-time 4B or flagship 35B-A3B Pro document translation on your own workstation/server:

1. Start `services/bridge` locally on port `8731` (see [`services/bridge/README.md`](../../services/bridge/README.md)).
2. In the app's **Settings** sheet, enter your bridge URL (default: `http://127.0.0.1:8731` on Simulator, or `http://<your-lan-host>:8731` on a physical iPhone).

## Safety & Honesty Notice

Automated offline benchmarks carry `"human_or_deaf_validation": false` until native Hong Kong Deaf signers and certified HKSL interpreters evaluate and co-design the system. **Never** use generated sign animations as a substitute for qualified human HKSL interpreters in medical, legal, financial, or emergency situations.
