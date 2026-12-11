# GlyphToon

Change the font of text in comic, manhwa and webtoon pages. GlyphToon finds the speech-bubble text,
erases it and redraws it in any font you choose, with a live preview.

- Open loose images, whole folders, or `.cbz` files
- Save pages as PNG/JPG, or bundle everything into a new `.cbz` (page order and `ComicInfo.xml` kept)
- Fix misread words and switch individual bubbles on or off
- Runs fully offline on your computer

## Download

Get a ready-to-run app for Windows, macOS or Linux from the
[Releases](../../releases) page. No Python needed.

## Run from source

```bash
pip install -r requirements.txt        # add pywebview for a native window: pip install pywebview
python glyphtoon.py                    # --browser to force your web browser
```

Saved files go to `output/` next to the script (or `~/GlyphToon/output` in the packaged app).
Your own `.ttf` / `.otf` fonts can be added in the app, or dropped in the `fonts/` folder.

## Building releases

Push a tag like `v0.1.0`, or run the **Build GlyphToon** workflow by hand. GitHub Actions builds
the three apps with PyInstaller and attaches them to a Release.

## Roadmap

- Korean to English translation while retypesetting
- Better handling of text over artwork and sound effects
