<p align="center">
  <a href="https://opendeaf.ai">
    <img src="https://opendeaf.ai/brand/opendeaf-logo-1024.png" width="104" height="104" alt="OpenDeaf" />
  </a>
</p>

<h1 align="center">OpenDeaf</h1>

<p align="center">
  <strong>The World's First Open-Weights Foundation Model Family for 3D Sign Language.</strong><br/>
  OpenDeaf1 is built to scale to every sign language on Earth.<br/>
  Hong Kong Sign Language (HKSL) is our flagship release and first benchmark.
</p>

<p align="center">
  <a href="https://opendeaf.ai"><strong>Website &amp; 3D Demos</strong></a> ·
  <a href="https://huggingface.co/OpenDeaf"><strong>Hugging Face Models</strong></a> ·
  <a href="https://opendeaf.ai/charter/"><strong>Data &amp; Ethics Charter</strong></a> ·
  <a href="https://opendeaf.ai/eval/"><strong>Deaf Blind Eval</strong></a> ·
  <a href="https://outsmartchad.com/writing/2026-12-19-opendeaf1-two-tier-sign-language/"><strong>Technical Report</strong></a>
</p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-0D9488.svg" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg" />
  <img alt="iOS 18+" src="https://img.shields.io/badge/iOS-18.0%2B%20SwiftUI%20%2B%20CoreML-111827.svg" />
  <img alt="Rig: opensign.vrm55.v1" src="https://img.shields.io/badge/3D%20Rig-opensign.vrm55.v1-0F766E.svg" />
</p>

---

OpenDeaf is a frontier AI research lab building models that turn language into continuous 3D signing. Our shared semantic backbone handles **60+ input languages**. A common motion representation captures **55 bones in `rot6d`** and **ARKit-52 facial controls**. Extending it to ASL, CSL, BSL, JSL, LSF, Auslan and beyond means working with Deaf communities on each language’s grammar and vocabulary.

## Offline Local Edge (0.8B)

[**OpenDeaf1-0.8B Edge**](https://huggingface.co/OpenDeaf/OpenDeaf1-0.8B) runs **100% offline** on iPhone and Apple Silicon Macs, even in airplane mode. One **588 MB** package combines a 4-bit MLX planner with CoreML 3D motion at **~85 ms** end to end. Everyday conversations stay on your device. No cloud, telemetry or subscription. Free forever for personal use.

[Build the iOS app](apps/ios/README.md)

## Cloud & On-Prem 3D Translation API (35B-A3B Pro / 4B)

Use the [hosted cloud API](https://opendeaf.ai/api/) for high-throughput apps and broadcasts, or run an [air-gapped workstation](https://opendeaf.ai/enterprise/) inside an enterprise, hospital or public agency.

- **OpenDeaf1-4B** streams 3D signing into developer apps and live broadcasts.
- **OpenDeaf1-35B-A3B Pro** processes complex official PDFs with deterministic parsing and V1–V6 safety checks. Parsing took **20.6 ms** on a four-page government document.

Pro scored **360/360** on Cantonese grammatical status, **356/360** across 60 input languages and **0.8059 F1** on directed events.

> **Research preview** · `"human_or_deaf_validation": false`
>
> These are automated benchmarks. Use qualified interpreters in medical, legal, financial and emergency settings. [Help evaluate HKSL clips without captions →](https://opendeaf.ai/eval/)

---

## OpenDeaf1 model family

| Model | Role | Specs & Key Metrics | License | Weights |
| :--- | :--- | :--- | :--- | :--- |
| **`OpenDeaf1-0.8B`** | Offline Edge | 588 MB · Apple MLX 4-bit + CoreML Motion · ~85 ms offline | Apache-2.0 | [`OpenDeaf/OpenDeaf1-0.8B`](https://huggingface.co/OpenDeaf/OpenDeaf1-0.8B) |
| **`OpenDeaf1-4B`** | Streaming API planner | 4.0B · `extra833` F1 `0.7906` · 0 false assertions on `held107` | Apache-2.0 | [`OpenDeaf/OpenDeaf1-4B`](https://huggingface.co/OpenDeaf/OpenDeaf1-4B) |
| **`OpenDeaf1-35B-A3B-Pro`** | Document API planner | 3B active / 35B MoE · `360/360` Cant. status · `0.8059` F1 | Apache-2.0 | [`OpenDeaf/OpenDeaf1-35B-A3B-Pro`](https://huggingface.co/OpenDeaf/OpenDeaf1-35B-A3B-Pro) |
| **`OpenDeaf1-Motion-32M-Fast`** | 4-Step Shortcut CFM DiT 3D Motion | 31.6M params · `17.25 ms` Apple Silicon / `36.5 ms` GPU · `0.0 mm` pen | Research preview | [`OpenDeaf/OpenDeaf1-Motion-32M-Fast`](https://huggingface.co/OpenDeaf/OpenDeaf1-Motion-32M-Fast) |
| **`OpenDeaf1-VAE-10M`** | 6-Group 3D Kinematic Motion Codec | 9.7M params · 55-Bone `rot6d` + ARKit-52 · `6.17 ms` decode | Research preview | [`OpenDeaf/OpenDeaf1-VAE-10M`](https://huggingface.co/OpenDeaf/OpenDeaf1-VAE-10M) |

<sub>Source code is Apache-2.0. The v1 motion weights are a research preview with upstream dataset restrictions, including SignVerse-2M (CC BY-NC 4.0). See the [Data & Ethics Charter](https://opendeaf.ai/charter/) and individual model cards.</sub>

---

## Architecture Overview

OpenDeaf decouples **semantic planning & verification** from **continuous 3D kinematic motion synthesis**, enforcing fail-closed invariants between layers:

```text
  PDF / DOCX / HTML / Cantonese ASR / Text
                      │
                      ▼
  ┌──────────────────────────────────────────────────────────┐
  │ 1. Clean-Room Document Ingestion & SourceLedger          │
  │    • Span-grounded blocks, tables, PCPD PII indexing     │
  │    • Rational HKSL numeral / currency / date compositor  │
  │    • 8-slot 3D spatial discourse locus tracker           │
  └──────────────────────────┬───────────────────────────────┘
                             │
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ 2. Two-Tier Semantic Planner + V1–V6 Verifier            │
  │    • Tier 0/1: Deterministic + OpenDeaf1-0.8B / 4B       │
  │    • Tier 2:   OpenDeaf1-35B-A3B-Pro (MoE)               │
  │    • Bidirectional Verifier (polarity, numerals, loci)   │
  │    • Fail-closed High-Stakes Abstention Gate             │
  └──────────────────────────┬───────────────────────────────┘
                             │  ClausePlanV2 + 128D Discourse State
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ 3. OpenSign V3 Continuous 3D Motion Engine               │
  │    • 4-Step Shortcut CFM DiT (32M, CFG-distilled)        │
  │    • 6-Group Kinematic MotionVAE (10M, 30 Hz, 112D)      │
  │    • 55-Bone rot6d + 52 ARKit NMMs (opensign.vrm55.v1)   │
  │    • Differentiable FK, SO(3) C¹ seams, 0.0 mm torso SDF │
  └──────────────────────────┬───────────────────────────────┘
                             │  opendeaf.motion.v3 (.od3m / 800 B/frame)
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │ 4. Offline iOS App (SwiftUI + RealityKit + CoreML/MLX)   │
  │    • 100% airplane-mode playback on iPhone in 588 MB     │
  │    • Optional LAN FastAPI bridge (services/bridge)       │
  └──────────────────────────────────────────────────────────┘
```

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [`packages/doc_translator/`](packages/doc_translator/) | Clean-room Apache-2.0 document translator (`PDF`, `DOCX`, `HTML`, `Markdown`, `ASR`) -> `SourceLedger`, rational HKSL numeral/currency/date compositor, 8-slot spatial discourse loci, `TwoTierRouter`, and V1–V6 bidirectional verifier + fail-closed abstention gate. |
| [`packages/pose/`](packages/pose/) | Canonical `opendeaf.motion.v3` binary wire codec (`.od3m`, 800 bytes/frame), `opensign.vrm55.v1` 55-bone rig contract, golden test vectors, and pose filters. |
| [`packages/safety-lexicon/`](packages/safety-lexicon/) | High-stakes safety lexicon and everyday-safe vocabulary manifests shared by the FastAPI bridge and iOS app. |
| [`models/opensign-v3/`](models/opensign-v3/) | Differentiable 55-bone forward kinematics, SO(3) Lie operators & C¹ seam blending, physics/contact/ROM losses, continuous 6-group MotionVAE, duration-conditioned Chunk Flow Matching DiT, DiT-LoRA, and 4-step Shortcut CFM sampling. |
| [`scripts/data_engine/`](scripts/data_engine/) | Clean-room Tier-A/B/C/D licensing firewall (`LicenseFirewall`), HKSAR civic open-data harvester (`info.gov.hk`, `data.gov.hk`, LegCo Hansard), Cantonese rescue Re-LID + CJK MinHash deduplication, counterfactual negation/scope/passive/numeral generator, Sze (2022) HKSL NMM motion augmentation, and 3D pose QC gate. |
| [`scripts/`](scripts/) | Standalone release & training utilities: Shortcut CFM distiller (`distill_shortcut_cfm.py`), Swift FP16 lexicon exporter (`export_swift_lexicon_bank.py`), 6-way Cantonese status prelabeler (`pillar_a_status_prelabel.py`), and SHA-256 Hugging Face release stager (`stage_hf_release.py`). |
| [`services/bridge/`](services/bridge/) | Optional local/on-premise FastAPI bridge serving `/api/v3/doc/*`, `/api/v3/motion/*`, and optional `OpenDeaf1-35B-A3B-Pro` vLLM status scoring (`pro35_server.py`). |
| [`apps/ios/`](apps/ios/) | Native SwiftUI + RealityKit + CoreML iOS application with offline 0.8B bundle support, VRM 0.x/1.0 3D avatar stage, personal sign bank, document translator sheet, and optional LAN bridge client. |

---

## Quickstart

### Prerequisites

- Python `3.11+`
- For `models/opensign-v3` and `scripts/`: `torch>=2.4`, `safetensors>=0.4.5`, `pyyaml`, `numpy`, `pydantic>=2.9`, `jieba`, `opencc-purepy`, and `zstd` (or `zstandard`)
- For `services/bridge`: `fastapi`, `uvicorn`, `httpx`, `python-multipart`

Install core dependencies into a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional: ML / OpenSign V3 & FastAPI bridge extras
pip install -e ".[ml,bridge]"
```

### 1. Document Translator (`packages/doc_translator`)

```sh
pytest packages/doc_translator/tests
```

```python
from opendeaf_doc_translator import TwoTierRouter, ingest_txt

doc = ingest_txt(
    "長者醫療券每年金額為 HK$2,000；如尚未登記，請勿提交重複申請。",
    domain="civic_gov",
)
router = TwoTierRouter()
result = router.translate(doc)
print(result.verification.passed, len(result.plan.clauses), len(result.ledger.quantities))
```

### 2. Clean-Room Data Engine (`scripts/data_engine`)

```sh
PYTHONPATH=.:packages/pose/python:models/opensign-v3 \
  pytest scripts/data_engine/test_data_engine.py
```

```python
from pathlib import Path
from scripts.data_engine.license_guard import BuildMode, LicenseFirewall, load_country_config, records_from_config

cfg_path = Path("scripts/data_engine/configs/hk_hksl.yaml")
fw = LicenseFirewall.from_yaml(cfg_path)
allowed, blocked = fw.filter_manifest(records_from_config(load_country_config(cfg_path)), BuildMode.OPEN_WEIGHTS_COMMERCIAL)
print(f"Commercial Tier-A allowed={len(allowed)}, blocked={len(blocked)}")
```

### 3. OpenSign V3 3D Motion Engine (`models/opensign-v3`)

```sh
PYTHONPATH=packages/pose/python:models/opensign-v3:scripts \
  pytest models/opensign-v3/tests/test_pillar_a_native_cfm.py
```

### 4. Local FastAPI Bridge (`services/bridge`)

```sh
PYTHONPATH=packages/pose/python:packages/doc_translator:models/opensign-v3:services/bridge \
  python -m uvicorn opendeaf_bridge.main:app --host 127.0.0.1 --port 8731
```

### 5. Offline iOS App (`apps/ios`)

See [`apps/ios/README.md`](apps/ios/README.md) for instructions on adding a VRM 0.x/1.0 avatar (`OpenDeaf/Resources/OpenDeafHuman.vrm`), downloading [`OpenDeaf/OpenDeaf1-0.8B`](https://huggingface.co/OpenDeaf/OpenDeaf1-0.8B), and building in Xcode.

---

## Data Provenance & Ethics Charter

OpenDeaf enforces a fail-closed, four-tier clean-room licensing firewall in code ([`scripts/data_engine/license_guard.py`](scripts/data_engine/license_guard.py)):

- **Tier A (`OPEN_WEIGHTS_COMMERCIAL`)**: Permissive open data (`CC0`, `CC-BY`, `MIT`, `Apache-2.0`, HKSAR Open Data Terms) with commercial-safe 3D rigs (`opensign.vrm55.v1`, Meta MHR, NAVER Anny, VRM 1.0).
- **Tier B (`OPEN_WEIGHTS_SHAREALIKE`)**: Share-alike open corpora (`CC-BY-SA`), excluded from Apache-2.0 commercial builds.
- **Tier C (`RESEARCH_EVAL_ONLY`)**: Non-commercial / academic / permission-pending sources and NC mesh rigs (`SMPL-X`, `MANO`, `WiLoR`), hard-blocked from commercial releases.
- **Tier D (Red-Line Blocked)**: Unlicensed web/broadcast scrapes — unconditionally rejected in all modes.

Read the full charter at **[opendeaf.ai/charter](https://opendeaf.ai/charter/)**.

---

## Contributing & Community

We especially welcome Hong Kong Deaf signers, certified HKSL interpreters, Deaf NGOs, linguists, and accessibility engineers. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md), or try our [caption-hidden blind evaluation](https://opendeaf.ai/eval/).

## License

All source code in this repository is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE). Third-party avatar attribution guidelines are documented in [`apps/ios/OpenDeaf/Resources/CREDITS.md`](apps/ios/OpenDeaf/Resources/CREDITS.md).
