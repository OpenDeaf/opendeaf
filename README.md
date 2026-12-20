<p align="center">
  <a href="https://opendeaf.ai">
    <img src="https://opendeaf.ai/brand/opendeaf-logo-1024.png" width="96" height="96" alt="OpenDeaf" />
  </a>
</p>

<h1 align="center">OpenDeaf</h1>

<p align="center">
  <strong>An open-weights foundation model family for real-time 3D sign language generation from text, speech, and documents.</strong><br/>
  Starting deeply with Hong Kong Sign Language (HKSL) — designed to scale to every sign language.
</p>

<p align="center">
  <a href="https://opendeaf.ai"><strong>Website &amp; Demos</strong></a> ·
  <a href="https://huggingface.co/OpenDeaf"><strong>Hugging Face Models</strong></a> ·
  <a href="https://opendeaf.ai/charter/"><strong>Data &amp; Ethics Charter</strong></a> ·
  <a href="https://opendeaf.ai/eval/"><strong>Deaf Blind Eval</strong></a> ·
  <a href="https://outsmartchad.com/writing/2026-12-19-opendeaf1-two-tier-sign-language/"><strong>Technical Report</strong></a>
</p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-0D9488.svg" />
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg" />
  <img alt="iOS 18+" src="https://img.shields.io/badge/iOS-18.0%2B%20SwiftUI%20%2B%20CoreML-111827.svg" />
  <img alt="Rig: opendeaf.vrm55.v1" src="https://img.shields.io/badge/3D%20Rig-opendeaf.vrm55.v1-0F766E.svg" />
</p>

---

### Why OpenDeaf

Written captions are not a first language for many Deaf signers. Sign languages are full 3D visual languages with their own syntax, negation, spatial references, and facial grammar.

OpenDeaf is an open-weights attempt to build practical infrastructure for that gap: decoupling language planning (**60+ input languages**) from continuous 3D kinematic motion (**55-bone continuous 3D rotations (`rot6d`) + ARKit-52 facial controls**). We start with **Hong Kong Sign Language (HKSL)** and Cantonese because solving one under-resourced, high-nuance language thoroughly is the most honest path toward supporting ASL, CSL, BSL, JSL, LSF, Auslan, and other sign languages with local Deaf communities.

### Two Ways to Run

- **Offline Local Edge (`OpenDeaf1-0.8B`)** — Runs **100% offline** on iPhone and Apple Silicon Macs in a **588 MB** bundle (~85 ms end-to-end, MLX 4-bit planner + CoreML 3D motion). Everyday conversations stay private on-device. ([Build the iOS app](apps/ios/README.md))
- **Streaming & Document Translation Engine (`OpenDeaf1-4B` / `OpenDeaf1-35B-A3B-Pro`)** — Built for apps, broadcasts, hospitals, and public agencies via [hosted API](https://opendeaf.ai/api/) or [private on-premise deployment](https://opendeaf.ai/enterprise/). `OpenDeaf1-35B-A3B-Pro` combines deterministic PDF/DOCX parsing (`20.6 ms` on a four-page HKSAR government notice) with 6-point deterministic verification (`360/360` Cantonese polarity & aspect, `356/360` across 60 languages, `0.8059` event & polarity F1).

> **Research preview** · `"human_or_deaf_validation": false`
>
> Current metrics are automated benchmarks, not clinical or linguistic certification. Always use qualified human interpreters for medical, legal, financial, and emergency communication. [Help evaluate HKSL clips without captions →](https://opendeaf.ai/eval/)

---

## OpenDeaf model family

| Model | Role | Specs & Key Metrics | License | Weights |
| :--- | :--- | :--- | :--- | :--- |
| **`OpenDeaf1-0.8B`** | Offline Edge | 588 MB · Apple MLX 4-bit + CoreML Motion · ~85 ms offline | Apache-2.0 | [`OpenDeaf/OpenDeaf1-0.8B`](https://huggingface.co/OpenDeaf/OpenDeaf1-0.8B) |
| **`OpenDeaf1-4B`** | Streaming API planner | 4.0B · Event & polarity F1 `0.7906` (`extra833`) · 0 false assertions (`held107`) | Apache-2.0 | [`OpenDeaf/OpenDeaf1-4B`](https://huggingface.co/OpenDeaf/OpenDeaf1-4B) |
| **`OpenDeaf1-35B-A3B-Pro`** | Document API planner | 3B active / 35B MoE · `360/360` Cantonese polarity · `0.8059` event F1 | Apache-2.0 | [`OpenDeaf/OpenDeaf1-35B-A3B-Pro`](https://huggingface.co/OpenDeaf/OpenDeaf1-35B-A3B-Pro) |
| **`OpenDeaf1-Motion-32M-Fast`** | 4-Step Shortcut CFM DiT 3D Motion | 31.6M params · `17.25 ms` Apple Silicon / `36.5 ms` GPU · `0.0 mm` pen | Research preview | [`OpenDeaf/OpenDeaf1-Motion-32M-Fast`](https://huggingface.co/OpenDeaf/OpenDeaf1-Motion-32M-Fast) |
| **`OpenDeaf1-VAE-10M`** | Part-Factorized 3D Motion VAE | 9.7M params · 55-Bone `rot6d` + ARKit-52 · `6.17 ms` decode | Research preview | [`OpenDeaf/OpenDeaf1-VAE-10M`](https://huggingface.co/OpenDeaf/OpenDeaf1-VAE-10M) |

<sub>Source code is Apache-2.0. The v1 motion weights are a research preview with upstream dataset restrictions, including SignVerse-2M (CC BY-NC 4.0). See the [Data & Ethics Charter](https://opendeaf.ai/charter/) and individual model cards.</sub>

---

## Architecture Overview

OpenDeaf checks the meaning of a sign plan before generating 3D motion. If the plan fails verification, the [review gate](packages/doc_translator/opendeaf_doc_translator/verifier.py) returns `abstain_to_human` with the reasons and redacted excerpts. It allows no motion frames for that plan. High-stakes documents can also trigger review for ambiguous references, unknown signs or low confidence.

```text
              PDF / DOCX / HTML / Cantonese ASR / Text
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ 1. Document parsing and source tracking                         │
│    • License checks, source spans and tables                    │
│    • Personal data redaction under Hong Kong’s PDPO (Cap. 486)  │
│    • HKSL numerals, currencies and dates                        │
│    • Eight spatial reference points for people and objects      │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. Semantic planning and six verification checks                │
│    • Tier 0  Deterministic rules                                │
│    • Tier 1  OpenDeaf1-0.8B or OpenDeaf1-4B                     │
│    • Tier 2  OpenDeaf1-35B-A3B-Pro                              │
│    • Check polarity, numbers and spatial references             │
│    • Stop for human review if the final checks fail             │
└────────────────────────────────┬────────────────────────────────┘
                                 │  Sign plan + 128D state
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. OpenDeaf Motion (opendeaf.motion.v3)                         │
│    • Four-step Shortcut CFM DiT (32M, CFG-distilled)            │
│    • Part-factorized MotionVAE (10M, 30 Hz, 112D)               │
│    • opendeaf.vrm55.v1 with 55 bones and 52 ARKit controls      │
│    • Forward kinematics, SO(3) joins and collision checks       │
└────────────────────────────────┬────────────────────────────────┘
                                 │  .od3m (800 bytes per frame)
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. Offline iOS app                                              │
│    • SwiftUI, RealityKit, Core ML and MLX                       │
│    • Airplane-mode playback with a 588 MB bundle                │
│    • Optional FastAPI bridge on the local network               │
└─────────────────────────────────────────────────────────────────┘
```

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [`packages/doc_translator/`](packages/doc_translator/) | License-audited Apache-2.0 document translator (`PDF`, `DOCX`, `HTML`, `Markdown`, `ASR`) -> `SourceLedger`, rational HKSL numeral/currency/date compositor, 8-slot spatial discourse loci, `TwoTierRouter`, and six verification checks and a human review gate. |
| [`packages/pose/`](packages/pose/) | Canonical `opendeaf.motion.v3` compact binary motion format (`.od3m`, 800 bytes/frame), `opendeaf.vrm55.v1` 55-bone rig contract, golden test vectors, and pose filters. |
| [`packages/safety-lexicon/`](packages/safety-lexicon/) | High-stakes safety lexicon and everyday-safe vocabulary manifests shared by the FastAPI bridge and iOS app. |
| [`models/opendeaf-motion/`](models/opendeaf-motion/) | Differentiable 55-bone forward kinematics, SO(3) Lie operators & C¹ seam blending, physics/contact/ROM losses, continuous 6-group MotionVAE, duration-conditioned Chunk Flow Matching DiT, DiT-LoRA, and 4-step Shortcut CFM sampling. |
| [`scripts/data_engine/`](scripts/data_engine/) | License-audited Tier-A/B/C/D data firewall (`LicenseFirewall`), HKSAR civic open-data harvester (`info.gov.hk`, `data.gov.hk`, LegCo Hansard), Cantonese rescue Re-LID + CJK MinHash deduplication, counterfactual negation/scope/passive/numeral generator, Sze (2022) HKSL NMM motion augmentation, and 3D pose QC gate. |
| [`scripts/`](scripts/) | Standalone release & training utilities: Shortcut CFM distiller (`distill_shortcut_cfm.py`), Swift FP16 lexicon exporter (`export_swift_lexicon_bank.py`), 6-way Cantonese status prelabeler (`pillar_a_status_prelabel.py`), and SHA-256 Hugging Face release stager (`stage_hf_release.py`). |
| [`services/bridge/`](services/bridge/) | Optional local/on-premise FastAPI bridge serving `/api/v3/doc/*`, `/api/v3/motion/*`, and optional `OpenDeaf1-35B-A3B-Pro` vLLM status scoring (`pro35_server.py`). |
| [`apps/ios/`](apps/ios/) | Native SwiftUI + RealityKit + CoreML iOS application with offline 0.8B bundle support, VRM 0.x/1.0 3D avatar stage, personal sign bank, document translator sheet, and optional LAN bridge client. |

---

## Quickstart

### Prerequisites

- Python `3.11+`
- For `models/opendeaf-motion` and `scripts/`: `torch>=2.4`, `safetensors>=0.4.5`, `pyyaml`, `numpy`, `pydantic>=2.9`, `jieba`, `opencc-purepy`, and `zstd` (or `zstandard`)
- For `services/bridge`: `fastapi`, `uvicorn`, `httpx`, `python-multipart`

Install core dependencies into a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional: ML / OpenDeaf Motion & FastAPI bridge extras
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

### 2. License-Audited Data Engine (`scripts/data_engine`)

```sh
PYTHONPATH=.:packages/pose/python:models/opendeaf-motion \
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

### 3. OpenDeaf Motion (`models/opendeaf-motion`)

```sh
pip install -e ./models/opendeaf-motion
opendeaf-plan --help
PYTHONPATH=packages/pose/python:models/opendeaf-motion:scripts \
  pytest models/opendeaf-motion/tests/test_opendeaf_motion.py
```

### 4. Local FastAPI Bridge (`services/bridge`)

```sh
PYTHONPATH=packages/pose/python:packages/doc_translator:models/opendeaf-motion:services/bridge \
  python -m uvicorn opendeaf_bridge.main:app --host 127.0.0.1 --port 8731
```

### 5. Offline iOS App (`apps/ios`)

See [`apps/ios/README.md`](apps/ios/README.md) for instructions on adding a VRM 0.x/1.0 avatar (`OpenDeaf/Resources/OpenDeafHuman.vrm`), downloading [`OpenDeaf/OpenDeaf1-0.8B`](https://huggingface.co/OpenDeaf/OpenDeaf1-0.8B), and building in Xcode.

---

## Data Provenance & Ethics Charter

OpenDeaf enforces a strict four-tier license-audited firewall in code ([`scripts/data_engine/license_guard.py`](scripts/data_engine/license_guard.py)):

- **Tier A (`OPEN_WEIGHTS_COMMERCIAL`)**: Permissive open data (`CC0`, `CC-BY`, `MIT`, `Apache-2.0`, HKSAR Open Data Terms) with commercial-safe 3D rigs (`opendeaf.vrm55.v1`, Meta MHR, NAVER Anny, VRM 1.0).
- **Tier B (`OPEN_WEIGHTS_SHAREALIKE`)**: Share-alike open corpora (`CC-BY-SA`), excluded from Apache-2.0 commercial builds.
- **Tier C (`RESEARCH_EVAL_ONLY`)**: Non-commercial / academic / permission-pending sources and NC mesh rigs (`SMPL-X`, `MANO`, `WiLoR`), hard-blocked from commercial releases.
- **Tier D (Red-Line Blocked)**: Unlicensed web/broadcast scrapes — unconditionally rejected in all modes.

Read the full charter at **[opendeaf.ai/charter](https://opendeaf.ai/charter/)**.

---

## Acknowledgments

OpenDeaf would not exist without the open-source, 3D, and sign-linguistics work we build upon:

- **Base Language Models**: The Alibaba Qwen team (`Qwen3.5` and `Qwen4` open-weights families).
- **Sign-Language Linguistics & Open Motion Research**: Hong Kong Sign Language linguistic scholarship (including Felix Sze's work on HKSL non-manual markers), the SignVerse and open 3D sign-motion research community, and open civic corpora from the HKSAR Government (`info.gov.hk`, `data.gov.hk`, LegCo).
- **On-Device & 3D Infrastructure**: Apple MLX and CoreML, VRM Consortium (`opendeaf.vrm55.v1`), Three.js, RealityKit, and the broader open 3D graphics ecosystem.

Most importantly, sign language belongs to Deaf communities. We welcome Hong Kong Deaf signers, certified HKSL interpreters, Deaf NGOs, linguists, and engineers to critique, test, and shape where this goes next — see [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), or our [caption-hidden blind evaluation](https://opendeaf.ai/eval/).

## License

All source code in this repository is licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE). Third-party avatar attribution guidelines are documented in [`apps/ios/OpenDeaf/Resources/CREDITS.md`](apps/ios/OpenDeaf/Resources/CREDITS.md).
