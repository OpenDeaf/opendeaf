# Third-Party 3D Avatar Attribution

- **OpenDeafHuman.vrm** (`Asian_M_1_Casual.vrm` optimized via `scripts/prepare_vrm_avatar.py`):
  - **Original 3D Avatar:** Google **VALID** (Visually Aligned Inclusive Dataset) — `google-research/google-research`, licensed under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
  - **VRM 1.0 & ARKit 52 Blendshape Conversion:** [TLTMedia/valid-vrm-avatars](https://github.com/TLTMedia/valid-vrm-avatars), licensed under **CC BY 4.0**.
  - **OpenDeaf Modifications:** Pruned unreferenced morph targets outside `VRMC_vrm.expressions` and downscaled embedded textures to <= 1024px (`68.78 MB -> 25.01 MB`) for mobile and web playback.

## Optional OpenDeaf signers

This source distribution includes no VRM models. The app looks for the two
optional filenames below and falls back to `OpenDeafHuman.vrm`. Only supply
assets you have permission to use. Run `python3 apps/ios/generate_xcodeproj.py`
after adding local files to the resource directory. The renderer checks the asset
SHA-256 and joint bindings against the built-in profiles and
`OpenDeafRigCapabilities.json`. Custom rigs need a matching capability profile.

| Mobile VRM | TLTMedia source | OpenDeaf wardrobe |
| --- | --- | --- |
| `OpenDeaf_Sam.vrm` | [Asian_M_3_Busi.vrm](https://github.com/TLTMedia/valid-vrm-avatars/blob/master/Asian/Asian_M_3_Busi.vrm) | Matte midnight navy suit, blue shirt and striped tie |
| `OpenDeaf_Amy.vrm` | [Asian_F_2_Busi.vrm](https://github.com/TLTMedia/valid-vrm-avatars/blob/master/Asian/Asian_F_2_Busi.vrm) | Matte charcoal jacket and slate teal top |

Both signers use the [Google VALID Avatar Library](https://github.com/google/valid-avatar-library) by Tiffany D. Do, Steve Zelenty, Mar Gonzalez-Franco and Ryan P. McMahan. The original library carries the [MIT license](https://github.com/google/valid-avatar-library/blob/main/LICENSE), reproduced below.

[TLTMedia](https://github.com/TLTMedia/valid-vrm-avatars#attribution) converted the avatars to VRM and added facial blendshapes. TLTMedia publishes its conversions under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

OpenDeaf separated and recolored the garments, adjusted skin and cornea shading, generated tangents, resized textures to at most 1024 pixels and removed unused targets. Both adaptations add a weighted jaw, separate tongue articulation, 52 custom ARKit controls including residual eyelid motion, and fingertip adjustments for pinch contact. OpenDeaf also lifted Amy’s fringe for brow visibility.

**Distribution review required.** The source VRMs contain restrictive author-only, noncommercial, no-modification and no-redistribution flags that conflict with TLTMedia’s public CC BY 4.0 notice. The exports retain those flags. Resolve this discrepancy with the publisher before distributing these files.

### VALID license notice

```text
MIT License

Copyright (c) 2022 Tiffany Do

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
