# Security & Privacy Policy

## Privacy by Architecture

OpenDeaf is built so individuals, hospitals, schools, courts, and newsrooms can run sign language translation **100% offline or air-gapped on-premise**:

- **Zero mandatory cloud calls or telemetry:** `apps/ios` runs `OpenDeaf1-0.8B` offline on-device (enforcing Apple's `SFSpeechRecognitionRequest.requiresOnDeviceRecognition = true` whenever on-device dictation models are available on the device). `services/bridge` defaults to `127.0.0.1` with zero external API keys required; for non-localhost LAN/workstation deployments, terminate behind HTTPS/TLS or an encrypted WireGuard/Tailscale tunnel.
- **PCPD PII Indexing & Redaction:** `packages/doc_translator/opendeaf_doc_translator/ingest/pii.py` detects Hong Kong IDs, bank account numbers, emails, and personal phone numbers non-destructively, and `services/bridge` masks detected PII before optional remote LLM / Pro35 prompts by default (`OPENDEAF_REDACT_REMOTE_PII=1`).
- **Fail-Closed High-Stakes Safety Gate:** Medical, legal, financial, and emergency clauses pass through deterministic V1–V6 verification (polarity, numeral/currency conservation, spatial loci) and abstain rather than emit unverified assertions.
- **Strict Clean-Room Licensing Firewall:** `scripts/data_engine/license_guard.py` enforces fail-closed blocking on unlicensed scrapes and non-commercial rigs during commercial builds.

## Reporting a Vulnerability

If you discover a security vulnerability, privacy leak, or high-stakes safety failure (such as polarity inversion, numeral corruption, path traversal in `services/bridge`, or PII leakage):

1. **Please do NOT open a public GitHub issue for exploitable vulnerabilities.**
2. Report it privately using GitHub Security Advisories on [`OpenDeaf/opendeaf`](https://github.com/OpenDeaf/opendeaf/security/advisories/new).
3. Include a minimal reproduction, affected file/version, and impact summary.

We aim to acknowledge reports within 72 hours and publish a fix and advisory promptly once verified.
