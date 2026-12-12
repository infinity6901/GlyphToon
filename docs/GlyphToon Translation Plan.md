# GlyphToon Scanlation Pipeline: Translation, Inpainting & SFX Plan (v2.2)

This is the revised plan for taking GlyphToon from "retypeset English bubbles in a new font" to a full **Scan, Translate, Review, Clean, Render** tool for Korean manhwa.

**What changed from v1:** (v2.1 added web cache-busting, local-model translation in Phase 1, aspect-ratio letterboxing for LaMa, and recorded the open-question decisions; v2.2 folds in the full **Recommended SFX Fonts by Situation** table, **3-Signal Automatic SFX Font Selection**, and matching test details under Section 8.3.) The phases are reordered so translation ships first (it only depends on the refactor, and flat speech bubbles already work); scope is cut into Must / Should / Later; packaging, security and licensing corrections are folded in; and every phase keeps its test gate, now aligned with the CI pipeline the repo already has.

## 1. Goals and Design Principles

- **Explicit, manual stages.** Scan, Translate, Clean/Inpaint and Render only run when the user asks. Nothing runs on open, scroll or settings save.
- **Ship value early.** Translation on flat bubbles comes before neural inpainting and SFX styling.
- **Hybrid cleaning.** Keep instant flat-fill for solid bubbles. Only non-flat bubbles and SFX go through neural inpainting.
- **Text-only translation by default.** Send structured OCR JSON (about 250-500 input tokens per page), not page images. Vision is opt-in per bubble.
- **Good defaults, few knobs.** Ship working defaults and tuck tuning controls under an "Advanced" section. Do not expose 25 new settings on day one.
- **ONNX-first and PyInstaller-friendly.** Neural models run through the same `onnxruntime` stack used for OCR. Network calls use `urllib.request`. `python glyphtoon.py` and the packaged app must both keep working.
- **Security parity.** Pin SHA-256 for every downloadable model. Mask API keys in `/api/settings` (env vars supported). Guard every new endpoint with `_is_local_request()`.
- **Test-gated delivery.** Every phase ends with automated tests that run in CI, plus a short manual check.

## 2. Pipeline

```
Open chapter (.cbz / folder)
   |
   v
[1 Scan]       OCR + bubble grouping (+ masks and style samples in later phases)
   |
   v
[2 Translate]  Korean OCR kept in orig_text; English written to text (text-only by default)
   |
   v
[3 Review]     Side-by-side KO/EN, per-bubble edits, overflow check
   |
   v
[4 Clean + Render]  Flat bubbles: solid fill. Non-flat/SFX: neural inpaint (Phase 2) or Floating
   |
   v
Export PNG / JPG / CBZ
```

## 3. Scope Tiers

| Tier | What is in it |
| :--- | :--- |
| **Must** | Modular refactor with cache-busting; Gemini and OpenAI-compatible (Ollama / LM Studio) text translation with glossary and rolling context; rate-limit pacing and resume; key masking; orig_text review and revert; Backup/Restore edits |
| **Should** | CTD pixel masks; one neural inpainter (LaMa) with crop cache; SFX style sampling (fill, outline, tilt); Floating (no-erase) SFX mode; per-bubble clean mode |
| **Later / optional** | MI-GAN and AOT-GAN; six-role SFX font map with 3-signal auto-classification; vision retry; multi-page micro-batching; ComfyUI/SD backend; manual mask brush; detector tuning sliders beyond two or three |

## 4. Roadmap Overview

| Phase | Name | Result you can use |
| :--- | :--- | :--- |
| 0 | Modular refactor | Same app, cleaner code, CI still green |
| 1 | Translation MVP | Open a Korean chapter, Scan, Translate (Gemini or a local model), Review, Render on flat bubbles |
| 2 | CTD masks + neural inpainting | Clean text off artwork (hair, faces, gradients) |
| 3 | SFX styling | Sampled colour/outline/tilt, Floating mode, optional six-role SFX font map |
| 4 | Polish and optional backends | Vision retry, micro-batching, mask brush, ComfyUI |

## 5. Phase 0: Modular Refactor (zero behaviour change)

Split the roughly 4,400-line `glyphtoon.py` into a flat package so each module stays around 300-600 lines and the front end gets real editor support.

```
GlyphToon/
  glyphtoon.py          # thin entry point (python glyphtoon.py)
  core/
    config.py           # paths, settings.json (masked keys), MODEL_SPECS + SHA-256 downloader
    ocr.py              # RapidOCR, CTD, YSGYolo, Manga-OCR, VLM, tiling, autocorrect, GPU routing
    inpaint.py          # flat fill, OpenCV, later ONNX inpainters + crop cache
    translate.py        # Gemini / OpenAI-compatible translation + SFX tagging (Phase 1)
    render.py           # seam stitching, dialogue layout, later SFX rendering
    server.py           # HTTP server, _is_local_request(), /api routes, static file serving
  web/
    index.html  style.css  app.js
  tests/                # pytest (already used in CI)
  scripts/smoke_test.py
```

**Implementation notes**
1. Extract one module at a time, running the test suite after each move.
2. **Static files:** serve `web/` from a **fixed whitelist** (`index.html`, `style.css`, `app.js`), never a generic "serve any path" handler. Resolve the folder via `sys._MEIPASS` when frozen.
3. **Packaging:** keep the current **folder (onedir) build**. One-file builds unpack hundreds of MB on every start and trigger more antivirus warnings. Add the data folder with the platform separator (`;` on Windows, `:` on macOS and Linux) or use a `.spec` file so one CI command works on all three.
4. **Cache-busting:** once `style.css` and `app.js` are separate files, a browser or the app window could run old JavaScript against new backend routes. Serve every `web/` file with `Cache-Control: no-store`, and also add `?v=APP_VERSION` to the `<link>` and `<script>` URLs in `index.html`. Either is enough on its own; both together are the safest.
5. Update `.github/workflows/build-test.yml` (`--add-data`, the compile check, and the lint paths) in the same change.

**Verification gate**
- `python -m py_compile glyphtoon.py core/*.py` and `node --check web/app.js` pass.
- Existing unit tests and `scripts/smoke_test.py` pass unchanged, on Windows, macOS and Linux in CI.
- A new test confirms the server refuses any path outside the whitelist (for example `/../glyphtoon.py`).
- A new test confirms every `web/` response carries `Cache-Control: no-store` and that `index.html` references its assets with the current `?v=` version.
- Manual: open a multi-page chapter; nothing auto-processes; scrolling works; Scan all, Process Page and Process All behave as before.

## 6. Phase 1: Translation MVP (Gemini, text-only)

### 6.1 Context per page

| Component | Purpose | Typical size |
| :--- | :--- | :--- |
| System instruction | Comic localisation tone, short bubble-length phrasing, strict JSON | ~190 tokens |
| Series glossary | Names, pronouns, honorific policy, recurring terms | 50-150 tokens |
| Rolling context | Last 5-8 translated KO/EN pairs from the previous page | 100-200 tokens |
| Current page | Numbered array of enabled bubbles (seam-stitched bubbles sent once) | 150-400 tokens |

### 6.2 Output contract

Use `responseMimeType: "application/json"` with a strict `responseSchema`. The `sfx_cat` field is optional in this phase and is used from Phase 3.

```json
{ "translations": [
  { "id": 1, "text": "WHOA... YOU REALLY DUG ALL THESE UP?", "sfx_cat": "dialogue" },
  { "id": 2, "text": "WHOOOSH!", "sfx_cat": "motion" }
] }
```

Missing or extra IDs are handled safely: a bubble the model skipped keeps its OCR text and is flagged for review.

### 6.3 Pacing, errors and resume

- **One request at a time.** Pages run strictly in order, which also keeps the rolling context correct.
- **`translate_rpm_limit`** (default 10): minimum spacing between requests; `0` disables pacing for local or paid endpoints. Check the provider's current free-tier limits before shipping the default.
- **429 / 503:** honour `Retry-After`, otherwise back off about 5s, 15s, 35s with jitter (max 3 retries). Show a live countdown and keep **Stop** responsive.
- **401 / 403 / exhausted daily quota:** stop the batch immediately with a clear message.
- **Resume:** a page stays marked `translated` once done, so **Translate All** continues from the next untranslated page, even after changing models.
- **Cancel and progress:** every long job reports progress and can be cancelled from the UI.

### 6.4 Settings (kept deliberately small)

| Key | Default | Notes |
| :--- | :--- | :--- |
| `translate_provider` | `gemini` | `gemini` (default) or `openai_compat`, selectable side by side in one dropdown |
| `translate_base_url` | `http://127.0.0.1:11434/v1` | Used by `openai_compat` (Ollama, LM Studio or any OpenAI-style server) |
| `translate_model` | configurable | Model names change often; never hard-code one in logic |
| `translate_api_key` | empty | Masked in `/api/settings`; env vars `GLYPHT_TRANSLATE_API_KEY` / `GEMINI_API_KEY` win when set |
| `translate_source_lang` / `translate_target_lang` | `ko` / `en` | |
| `translate_style` | `all_caps_comic` | `all_caps_comic`, `natural_comic`, `literal` |
| `translate_glossary` | empty | `Korean = English` lines |
| `translate_context_lines` | 6 | |
| `translate_rpm_limit` | 10 | |

**`openai_compat` is in Phase 1.** The app already talks to OpenAI-compatible endpoints for the vision OCR option, so translation reuses that same request helper (base URL, model, optional key, timeout) and adds only the translation prompt and JSON parsing. This gives local Ollama / LM Studio translation from day one and makes the privacy notice actionable: users who do not want page text sent to a cloud provider can switch to a local model right away. Local models may not honour a strict response schema, so ask for JSON in the prompt and validate and repair the reply (missing IDs keep their OCR text and are flagged).

### 6.5 Endpoints and UI

- `POST /api/translate/<pid>`: body `{ blocks, prev_context, glossary? }`; returns `{ translations, usage }`.
- `POST /api/translate/test`: returns `{ ok, model, latency_ms }` or `{ error }`.
- Both are behind `_is_local_request(mutating=True)`.
- **Settings > Translate** tab: provider, model, masked key with Clear and Test connection, style, glossary.
- Toolbar: **Translate Page** and **Translate All** (with Stop and a progress bar).
- Bubble cards: muted Korean `orig_text` above the English editor, **Revert to OCR**, and seam-stitched pairs kept in sync. `orig_text` is included in Backup/Restore edits.
- **Privacy notice:** state in the UI that page text is sent to the chosen provider, and that free tiers may use submitted content for training. Offer the local-model option for people who do not want that.

### 6.6 Verification gate (`tests/test_translate.py`, all offline)

- Mock `urllib.request.urlopen` and `time.sleep`. Run the same checks against a mocked OpenAI-style chat-completions reply (including a reply wrapped in prose or a code fence, which must still parse). Verify payload assembly (glossary, context count, seam de-duplication), strict JSON parsing, missing-ID fallback, RPM spacing, backoff and `Retry-After`, fail-fast on 401/403/quota, and resume skipping translated pages.
- Cross-site requests to both endpoints return 403; the key is never echoed; env vars take precedence.
- CI smoke test still passes on all three platforms.
- **Live check (manual, 1-3 real pages the user owns):** Test connection, Translate Page, Translate All with Stop mid-batch; `orig_text` keeps the Korean; seams stay synced; token usage shows in the toast.

## 7. Phase 2: CTD Masks and Neural Inpainting

### 7.1 Masks

1. **CTD segmentation mask (primary).** `comictextdetector.pt.onnx` is already downloaded by the app and outputs a text mask alongside boxes. Store a thresholded mask per block.
2. **Adaptive stroke fallback** for RapidOCR/YSGYolo: local contrast and connected components inside the box, ignoring border-touching background art.

### 7.2 Engines

| Engine | Role | Notes |
| :--- | :--- | :--- |
| Flat fill / OpenCV | Solid-colour bubbles | Instant, no download |
| **LaMa ONNX** | Default neural model for art-backed text and SFX | About 200 MB; fixed 512 px input; permissive licence |
| MI-GAN ONNX | Light alternative (Later) | Small; verify the ONNX source |
| AOT-GAN | Later, only if usable | **No official ONNX that I'm aware of; it may need converting. Verify before promising it.** |

**Before pinning any model:** confirm the download URL, licence, input size and SHA-256, and add it to `MODEL_SPECS` with the checksum. Reuse the existing `ocr_device` session factory and GPU-to-CPU fallback.

### 7.3 Crop-based method

1. Expand each routed block's box by `inpaint_crop_pad` (default 64 px).
2. Dilate its mask by `inpaint_mask_dilate` (default 5 px) to cover outlines, shadows and compression halos.
3. **Letterbox, don't stretch.** LaMa's ONNX export expects a fixed 512x512 input. For a wide or tall crop, scale it so its long side is 512, then pad the short side to a square (edge-reflect or the sampled background colour for the image, zeros for the mask) before inference. After inference, crop the padding off and scale back to the original size. Stretching to a square would warp lines and screentones.
4. Composite with a feathered alpha mask (default 3 px). Pixels outside the mask are untouched.
5. Cache the cleaned crop per `(page_id, block_id, mask_hash, inpaint_settings)` so text or font edits never re-run inpainting.
6. **Concurrency:** guard the shared ONNX sessions with a lock so scanning and inpainting cannot collide on the GPU.

### 7.4 Settings

Visible by default: **engine** (`auto_hybrid`, `opencv`, `lama_onnx`) and a per-bubble **clean mode** (`Auto`, `Flat`, `Neural`, `Floating`).
Under **Advanced**: `inpaint_mask_dilate`, `inpaint_feather`, `inpaint_crop_pad`, `inpaint_size`, `inpaint_strength`, `inpaint_flat_thresh`, `det_conf_thresh`, `det_mask_thresh`, `det_include_sfx`.

### 7.5 Verification gate (`tests/test_inpaint.py`, synthetic images only)

- `download_model()` accepts a correct checksum, and on a corrupted payload raises `ValueError` and deletes the `.part` file.
- CTD returns non-empty masks aligned to each box; a lower `det_mask_thresh` and a higher dilation monotonically increase masked pixels; the fallback produces valid masks.
- Output shape equals input shape; pixels outside the dilated + feathered mask are identical to the original.
- Letterboxing: a 1000x200 and a 200x1000 test crop keep their aspect ratio through the model (a straight test line stays straight, with no stretch), and the padding is removed exactly on the way back.
- Flat bubbles bypass the neural model; a text-only edit causes zero extra inference calls (cache hit); GPU-to-CPU fallback works.
- **Visual QA** on synthetic panels (text over gradients, hair-like textures). Do **not** commit real manhwa pages to the public repo.

## 8. Phase 3: SFX Styling

### 8.1 Style sampling (before inpainting)

| Property | How it is sampled | How it is rendered |
| :--- | :--- | :--- |
| Fill colour (and two-stop vertical gradient) | Median RGB inside the eroded stroke mask; compare top and bottom halves | Solid or gradient fill clipped to the text alpha |
| Outline | Ring between the dilated mask and eroded core; check contrast | Pillow `stroke_width` / `stroke_fill` |
| Rotation | `cv2.minAreaRect` on the mask contour; snap to 0 degrees within +/-4 | Render on a transparent canvas, rotate (bicubic), composite |
| Shadow / glow | Detect a halo outside the stroke ring, or apply a preset | Offset, blurred tinted copy behind the text |

### 8.2 Modes and presets

- **Auto-match** (sampled from the original), **Action Impact**, **Soft**, **Horror**, and **Floating**.
- **Floating** leaves the original Korean art untouched and places small outlined English beside it (above, below, left, right or custom offset).
- Per-SFX card controls: fill, outline colour and width, rotation, shadow toggle, opacity.

### 8.3 Font roles & automatic SFX font selection (optional, Later)

When moving beyond a single default SFX font, manhwa SFX falls cleanly into **six core mood roles**. Users map any `.ttf` / `.otf` in `fonts/` to each role in **Settings > Inpaint & SFX** via `sfx_font_map` (`default`, `impact`, `slash`, `motion`, `soft`, `mech`, `horror`), with any unassigned role falling back to `sfx_font_map.default` (and `sfx_auto_font` toggling automatic selection on/off).

#### Recommended SFX Fonts by Situation

| Role Key | Typical Sounds | Open-Licensed Picks (Safe to Bundle — SIL OFL) | Free-for-Indie Picks (User-Added Only) | Classic Pro Equivalents |
| :--- | :--- | :--- | :--- | :--- |
| `impact` | *BOOM, CRASH, SLAM, THUD, POW* | **Bangers** (Google Fonts) | **Badaboom BB**, **Palooka**, **Crash Landing** (Blambot) | **Biff Bam Boom** (Comicraft), **Fight to the Finish BB** |
| `slash` | *SHING, SLICE, CRACK, ZAP, SNAP* | — *(falls back to Bangers / default unless mapped)* | **Blam Blam** (Blambot), **SmackAttack BB**, **Action Man** | **Blambastic BB** |
| `motion` | *WHOOSH, SWISH, WIPE, WAFT, DASH* | **Permanent Marker**, **Dela Gothic One** (Google Fonts) | **Komika Axis** | **Brushzerker BB** |
| `soft` | *SMILE, PAT, BLUSH, TAP, SIGH, RUSTLE* | **Kalam**, **Patrick Hand** (Google Fonts) | **Komika Hands** | **Meanwhile**, **Might Makes Right BB** |
| `mech` | *CLANG, CLICK, BEEP, WHIRR, CLANK* | **Rampart One** (Google Fonts) | **Komika Display** | **Mech Effects One BB** |
| `horror` | *CREAK, DRIP, GROWL, SHIVER, SQUELCH* | **Creepster**, **Butcherman**, **Nosifer**, **Eater** (Google Fonts) | **Blowhole** (wet/splash, Blambot) | **Beelzebrush BB** |

**Licensing:** only bundle fonts with open licences (such as the SIL OFL Google Fonts column above). "Free for indie" fonts (for example Blambot's free-for-indie family) and commercial fonts must **not** be bundled in the public repo—link to them in the README and let users drop them into `fonts/` inside the app.

#### 3-Signal Automatic SFX Font Selection

Font selection runs with zero extra API calls by combining three signals in priority order:

1. **Translation LLM `sfx_cat` tag (Primary — ~3 extra tokens per SFX):** The Phase 1 translation schema already includes an optional `sfx_cat` enum (`dialogue | impact | slash | motion | soft | mech | horror`). Because the model reads the Korean onomatopoeia in scene context (*쾅* → `impact`, *휘익/스윽* → `motion`, *두근/살짝* → `soft`, *챙/찌릿* → `slash`, *덜컹/삐빅* → `mech`, *스르륵/섬뜩* → `horror`), mood classification happens in the same request.
2. **Offline Korean & English Keyword / Stem Dictionary (Fallback):** When re-typesetting English chapters or working offline without AI translation, match normalized stems (`BOOM/CRASH/SLAM/THUD` → `impact`, `WHOOSH/SWISH/WIPE/WAFT` → `motion`, `SHING/SLASH/ZAP/CRACK` → `slash`, `SMILE/TAP/PAT/SIGH` → `soft`, `CLICK/BEEP/CLANG` → `mech`, `CREAK/GROWL/DRIP/SHIVER` → `horror`, plus matching Hangul onomatopoeia stems).
3. **CTD Mask Visual Tie-Breakers:** For ambiguous words (such as *THUMP*, which can be a quiet heartbeat or a heavy door slam), inspect two cheap OpenCV measurements from the pre-inpaint SFX mask:
   - **Stroke weight & relative panel area:** Thick, high-fill strokes covering a large share of panel width bias toward `impact` / `motion`; thin, compact strokes bias toward `soft`.
   - **Contour jaggedness (perimeter-to-area ratio):** Rough, spiky contours bias toward `horror` / `slash`; smooth rounded strokes bias toward `soft`.

Every auto-selected font remains editable via a compact category/font dropdown on each SFX bubble card.

### 8.4 Verification gate (`tests/test_sfx.py`, synthetic fixtures)

- Sampler on known fills, a two-stop gradient, a 4 px outline and rotations of -15, +20 and 2 degrees: fill within +/-10 RGB, outline detected, tilt within +/-2 degrees, 2 degrees snapped to 0.
- Classification (when 8.3 is implemented): `BOOM` / *쾅* goes to `impact`, `WHOOSH` / *휘익* to `motion`, `SMILE` / *두근* to `soft`, `SLASH` / *챙* to `slash`, `CLICK` / *삐빅* to `mech`, `CREAK` / *스르륵* to `horror`; LLM `sfx_cat` overrides the offline dictionary; visual tie-breakers separate thick/large vs. thin/small masks on ambiguous tokens (`THUMP`); unassigned roles fall back cleanly to `sfx_font_map.default`.
- Rotated, outlined, shadowed text never crashes or clips at page edges; Floating mode leaves the original SFX pixels unchanged.
- Backup/Restore preserves `sfx_cat`, `sfx_style` and `clean_mode`.

## 9. Phase 4: Polish and Optional Backends

- **Vision retry:** send one padded crop of a single bubble (long side at most 512 px, never the full strip) when OCR is garbled; update only that bubble.
- **Multi-page micro-batching** (`translate_batch_max_bubbles`): bundle light pages to cut request counts.
- **Manual mask brush / eraser** with `POST /api/mask/<pid>/<bid>`, which invalidates the inpaint cache for that bubble.
- **ComfyUI / SD inpainting** for hero panels, with a clean user-facing error if the server is not running.
- **Verification:** crop-size bound test, Revert and full Backup/Restore round-trip, mocked OpenAI-style responses, ComfyUI-down resilience, and a full end-to-end chapter run (Open CBZ, Scan all, Translate all, Review, Process all, Export CBZ).

## 10. Cross-Cutting Rules

**Security**
- Every new mutating endpoint uses `_is_local_request(mutating=True)`.
- API keys are never returned to the page; blank saves keep the stored key; env vars take precedence.
- Static serving uses a fixed whitelist. Custom base URLs can only be changed by local same-origin requests.

**Testing and CI**
- Use **pytest** (it also runs `unittest` tests), in the existing `tests/` folder.
- Every phase must pass **Gate 1** (lint + unit tests) and the **packaged-app smoke test** on Windows, macOS and Linux before merging.
- Test fixtures are synthetic images generated in code. No copyrighted pages in the repository.

**Performance and reliability**
- A lock around shared ONNX sessions; cancel and progress for every long operation; downloads show progress and can be retried; bounded caches for inpainted crops.

**Licensing**
- Record the licence and source URL of each model and font in the README. Only bundle open-licensed assets.

## 11. Decisions Made

1. **Default translation provider:** Gemini, with OpenAI-compatible (Ollama / LM Studio) selectable beside it in the same dropdown. Both ship in Phase 1.
2. **Inpainting v1:** LaMa alone. It handles most art-backed SFX well, and adding MI-GAN later is one extra `MODEL_SPECS` entry.
3. **Six-role SFX font map:** stays in Later. Phase 3 ships sampled colour, outline and tilt, Floating mode and one default SFX font; Section 8.3 captures the full six-role font recommendations and 3-signal auto-selection design for when it is added.
4. **Real-page visual testing:** keep a local, gitignored `local_samples/` folder (add it to `.gitignore`) used by hand and outside CI. CI stays 100% synthetic.

## 12. Still Open

- Exact LaMa ONNX source, licence, input size and SHA-256 (to be verified before the Phase 2 download is added).
- Current Gemini model names and free-tier limits (to be rechecked just before Phase 1 ships).
