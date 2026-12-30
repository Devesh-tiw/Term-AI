# Accessibility Statement — Term-AI

Term-AI is a terminal application, and we want it to be usable by as many
people as possible, including users who rely on assistive technology.

## What we currently support

- **Screen-reader friendly output** — the TUI uses standard text output and
  Markdown widgets rather than graphical canvas drawing, so terminal
  screen readers can follow transcripts.
- **Full keyboard operation** — every feature is reachable without a mouse
  (documented keybindings: F5–F10, Ctrl+N/O/P/Y/L/H).
- **No flashing content** — the arc-reactor animation is slow (≥6 frames/s,
  subtle symbols) and can be disabled by resizing/hiding via config or by
  using the CLI mode (`ai-agent ask`), which is entirely static.
- **High-contrast theme** — the amber-on-black palette uses large luminance
  contrast; Textual themes can be switched for further needs.
- **Pure-text mode** — `ai-agent ask "question"` gives a plain-text answer
  with no TUI at all.

## Known limitations

- Voice input (Whisper STT) and voice output (TTS) require optional extras
  and a working microphone/audio setup.
- Screen-look (F10) is inherently visual; results depend on the OCR/vision
  model and are described in text.

## Reporting barriers

If something in Term-AI is hard or impossible for you to use, please open an
issue (use the bug template and mention accessibility) or email the
maintainer. Accessibility reports are treated as bugs, not feature requests.
