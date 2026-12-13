# GlyphToon

Change the font of text in comic, manhwa and webtoon pages. GlyphToon finds the speech-bubble text,
erases it and redraws it in any font you choose, with a live preview.

- Open loose images, whole folders, or `.cbz` files — with a picture of every page in the list
- Save pages as PNG/JPG/WebP, or bundle everything into a new `.cbz` (page order and `ComicInfo.xml` kept)
- Drop whole font-pack `.zip` files into the `fonts/` folder (or upload one with **+ Add font**) — the `.ttf`/`.otf` inside are unpacked automatically; press **↻** by Favourites to re-scan the folder
- Fix misread words and switch individual bubbles on or off
- Find & replace fixes the same misread on every page at once, and undo/redo (Ctrl+Z) takes back any change on the current page
- Star your favourite fonts to keep them at hand; the list opens scrolled to the font you're using
- Common comic-lettering misreads are repaired automatically (e.g. MUCH, THOUGHT, WITHOUT, ABOUT), even without the optional word-splitting helper
- Bubbles over artwork are cleaned with the LaMa neural inpainter (auto hybrid); flat-colour bubbles still clean fast with OpenCV
- Translate a page or a whole chapter while retypesetting (Gemini, or any OpenAI-compatible endpoint such as Ollama/LM Studio) — see **Translate Page / All** and Settings → Translate
- Sound effects are recognised and redrawn with their own style (impact, motion, soft, …)
- Copy a page's text with one click (**Copy page text**), compare flat-fill vs neural cleaning bubble by bubble, and press **?** for keyboard shortcuts
- **Pipeline buttons and modes**: the toolbar has the stages as separate buttons: **1 Detect** (find the text boxes, shown dashed on *Original + boxes*), **2 Scan** (read them), **3 Translate**, **4 Inpaint** (erase the old text; see it under *Cleaned*). A tick means that stage is done for the page. **Process Page / Process All** run every stage in order and letter the result; if translation fails, the page is still rendered with the original text. Switch between **Scanlation** (all stages) and **Font Changer** (keeps the original words; the Translate buttons disappear and are skipped). Your choice is remembered.
- **Mask brush**: if the cleaner missed a bit of lettering (or ate artwork), press **Mask** on a bubble card, **Paint** over what should be erased or **Erase** what should be kept. Undo/Reset return to the automatic mask exactly. Split (page-seam) bubbles and hand-drawn boxes are not brushable, and a forced Re-scan discards brush strokes.
- **PSD export**: choose *PSD (layers)* as the save format to get the untouched page (hidden), the cleaned page and the lettering as separate layers, ready for Photoshop/Krita/GIMP. Pages over 30,000 px per side can't be PSD (use PNG). PSD isn't used inside .cbz exports.
- **Translation presets**: Settings → Translate has a service preset (Gemini, OpenAI, Anthropic, OpenRouter, Groq, DeepSeek, Mistral, xAI, Together, Ollama, LM Studio, custom). It only fills the provider and base URL; your key stays yours.
- **Proofreading**: tick **OK** on each bubble as you check it (editing a bubble's text clears the tick). *Unreviewed only* hides the finished ones, **Next** / Alt+N jumps to the next unchecked bubble, and ticks are saved in *Backup edits*.
- **MCP server** (for AI agents): start GlyphToon (`python glyphtoon.py --no-browser`), then register `python scripts/glyphtoon_mcp.py` as a stdio MCP server. Tools: open an image, scan, translate, set text, save (png/jpg/webp/psd). It only talks to a GlyphToon on this computer.
- **Manga-tuned LaMa / other ONNX models**: put a compatible LaMa export at `models/lama_onnx/lama_manga.onnx` and it is used instead of the downloaded one (delete it to go back). Check any model with `python scripts/inspect_onnx.py model.onnx --image page.png` first; it prints the SHA-256 and the input/output shapes. To build the manga LaMa yourself: download `anime-manga-big-lama.pt` (link and pinned SHA-256 are in the script), then `pip install torch onnx onnxruntime` and `python scripts/convert_lama_manga.py anime-manga-big-lama.pt`. The script swaps LaMa's FFT layers for an equivalent matrix-multiply DFT (FFT cannot be exported to ONNX) and checks the result against the original before saving. Check the checkpoint's licence before sharing the ONNX.
- **Koharu layout detector (optional)**: Settings → Text detector → *Koharu layout*. It finds text blocks, SFX, bubbles and panels with an RF-DETR Seg 2XL model (Apache-2.0, trained on Manga109, i.e. Japanese manga; verify on your own pages). Build the ONNX once with `python scripts/convert_koharu_layout.py model.safetensors` (needs torch, rfdetr, ~6 GB RAM, checkpoint SHA-256 pinned in the script). On a 2-core CPU a 1080×4320 strip takes about 1.5 minutes, so it is meant for GPU or patient use. Only the *text* class feeds the OCR; the other classes are decoded but not yet used.
- **Stop** really stops translation: it wakes any retry wait and discards the answer that was in flight
- Runs locally on your computer; nothing is sent anywhere unless you enable an optional cloud translation provider or download an optional model

## Download

Get a ready-to-run app for Windows, macOS or Linux from the
[Releases](../../releases) page. No Python needed.

## Run from source

```bash
pip install -r requirements.txt        # add pywebview for a native window: pip install pywebview
python glyphtoon.py                    # --browser to force your web browser
```

Needs Python 3.10+. Optional AI models (better OCR recognizers, the LaMa
inpainter) are downloaded from inside the app when you ask for them; they are
not part of this repo. Your personal `settings.json` (which can hold API keys)
is likewise not in the repo — copy `settings.example.json` to
`settings.json` if you want to start from the defaults file, or just let the
app create it.

Saved files go to `output/` next to the script (or `~/GlyphToon/output` in the packaged app).
Your own `.ttf` / `.otf` fonts — loose files or whole `.zip` font packs — can be added in the app, or dropped in the `fonts/` folder.

To try it quickly, drop a chapter `.cbz` (or a folder of page images) onto the window:
GlyphToon scans the first page, shows the detected bubbles on the right, and lets you
retype them in any font. Use **Download .cbz** when you're happy with the result.

## Building releases

Push a tag like `v0.1.0`, or run the **GlyphToon QA + Build** workflow (it also runs on every push to main) by hand. GitHub Actions builds
the three apps with PyInstaller and attaches them to a Release.

## What's new in 1.4

- Fixed the Vision-LLM (VLM) text recognizer, which crashed on missing imports, and made neural-cleaning failures explain themselves in the log instead of failing silently
- Copy-page-text button, `?` shortcut for help, and double-click protection on every save/export button
- Cleaning several bubbles on a page now reliably cleans all of them, and the clean-up cache uses a fraction of the memory
- Packaged apps now bundle the web interface correctly, and release builds are versioned and smoke-tested again
- The codebase passes strict lint (`ruff check .`) and gained regression tests for the fixes above

## Roadmap

- Better handling of text over artwork and sound effects
- More OCR/recognizer choices without extra downloads
