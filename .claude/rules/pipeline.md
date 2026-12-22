---
paths:
  - "nwo/pipeline/**"
  - "nwo/export/**"
---

# Blender pipeline

Details and CLI options are in [pipeline](../../docs/pipeline.md); these are the traps.

- Keep native Y-up values for numerical checks; apply the presentation basis to displayed objects only.
- Build a candidate `.blend`, reopen and validate it in a separate Blender process, then promote atomically. One failed model must not discard the other results.
- Lighting defaults are review lighting, not game lighting; the captured Veldin look is opt-in. Missing Cycles or HDRI must fail loudly; never edit global Blender preferences.
- Any code change invalidates cached builds (`run.py` fingerprints the package); that is intended.
