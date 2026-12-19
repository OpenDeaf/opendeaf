# Contributing to OpenDeaf

Thank you for helping build open, offline, Deaf-first 3D sign language accessibility infrastructure.

## Ways to Contribute

1. **Deaf Community & HKSL Interpreter Review (Highest Impact):**
   Try the [caption-hidden blind evaluation](https://opendeaf.ai/eval/) and tell us where handshapes, palm orientation, spatial loci, HKSL non-manual markers (brows, head tilt, mouthing), or clause ordering break down.
2. **Engineering & Research Pull Requests:**
   - Document translator improvements (`packages/doc_translator`)
   - Clean-room Tier-A civic datasets & regional sign-language configs (`scripts/data_engine/configs/country_template.yaml`)
   - OpenSign V3 motion generation, biomechanics, & CoreML/MLX speedups (`models/opensign-v3`)
   - Offline iOS / SwiftUI / RealityKit accessibility UX (`apps/ios`)

## Clean-Room Licensing Rules (Mandatory)

All code contributions are accepted under the **Apache License 2.0** ([LICENSE](LICENSE)).

- **NEVER** submit or link unlicensed scraped video/text corpora (Tier D).
- **NEVER** introduce `SMPL-X`, `MANO`, `WiLoR`, or other non-commercial mesh/rig dependencies into commercial-safe pipelines (`BuildMode.OPEN_WEIGHTS_COMMERCIAL`).
- **NEVER** commit model weights (`*.safetensors`, `*.pt`, `*.bin`, `*.mlpackage`), third-party `.vrm` binaries, `.env` files, API keys, or personal/infrastructure hostnames and IPs.
- Preserve `"human_or_deaf_validation": false` on all automated benchmark receipts until independent Deaf/interpreter evaluations are formally conducted and documented.

## Development & Test Checklist

Before opening a pull request, run the offline test suites from the repository root:

```sh
# 1. Document translator (V1-V6 verifier, numerals, discourse loci, ingest)
pytest packages/doc_translator/tests

# 2. Clean-room data engine (LicenseFirewall, HKSAR civic ingest, counterfactual gen, pose QC)
PYTHONPATH=.:packages/pose/python:models/opensign-v3 \
  pytest scripts/data_engine/test_data_engine.py

# 3. OpenSign V3 (DiT-LoRA, Shortcut CFM, 128D discourse conditioning, ridge warm-start)
PYTHONPATH=packages/pose/python:models/opensign-v3:scripts \
  pytest models/opensign-v3/tests/test_pillar_a_native_cfm.py

# 4. Pose wire codec & Bridge API tests
PYTHONPATH=packages/pose/python:packages/doc_translator:models/opensign-v3:services/bridge \
  pytest packages/pose/python/tests services/bridge/tests/test_doc_api.py
```
