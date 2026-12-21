# Viewer assets

- `inter.woff2` is Inter Regular 4.001. Copyright 2016 [The Inter Project Authors](https://github.com/rsms/inter). Distributed under the [SIL Open Font License 1.1](Inter-LICENSE.txt).
- `vendor/three.module.min.js`, `vendor/BufferGeometryUtils.js` and `vendor/RoundedBoxGeometry.js` are from [Three.js](https://github.com/mrdoob/three.js), under the [MIT license](vendor/LICENSE).
- `cortex.bin` is a static 91,131-point illustration derived from the CC0 [Brain Explorer atlas](https://github.com/StarKnightt/brain-explorer/blob/master/THIRD_PARTY_NOTICES.md), based on [OpenNeuro ds006128](https://doi.org/10.18112/openneuro.ds006128.v1.0.11). It stores sample positions, normals and visibility values. It contains no robot recordings, neural activity or learned weights. Its shape makes no claim about the anatomy of Cadence.

The XRP illustration in `xrp-model.js` uses procedural shapes and nominal dimensions.

The optional offline renderer in `reel.mjs` uses Node.js and `@napi-rs/canvas`. It expects `REEL_ASSETS` to point to a local directory with `archive.json` and `course.json` responses from the theater endpoints and four Inter font files named `Inter-400.ttf`, `Inter-500.ttf`, `Inter-600.ttf` and `Inter-700.ttf`. Those optional inputs are separate from the browser viewer.
