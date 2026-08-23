<div align="center">

# Term-AI

### Multi-Model AI Agent for the Terminal

**An installable, asynchronous terminal assistant with dynamic LLM routing, local agent tools, Markdown output, and end-to-end voice interaction.**

[![PyPI](https://img.shields.io/pypi/v/multi-model-term-ai?logo=pypi&logoColor=white)](https://pypi.org/project/multi-model-term-ai/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Textual](https://img.shields.io/badge/UI-Textual-7B42BC)
![LangChain](https://img.shields.io/badge/Orchestration-LangChain-1C3C3C)
![OpenRouter](https://img.shields.io/badge/Models-OpenRouter-6467F2)
![License](https://img.shields.io/badge/License-MIT-green)

[Demo](#demo) · [Features](#features) · [Architecture](#architecture) · [Installation](#installation) · [Agent tools](#agent-mode) · [Voice](#voice-mode)

</div>

---

## Overview

Term-AI brings a multi-model AI workspace directly into the terminal. It combines a responsive **Textual TUI**, **LangChain** orchestration, and **OpenRouter** model discovery in a real Python package that launches globally with one command:

```bash
ai-agent
```

The project goes beyond a single chat script. It includes live model discovery, resilient catalog caching, conversation memory, optional local tools, voice input/output, first-run credential setup, and automated PyPI publishing.

## Demo

<div align="center">

https://github.com/user-attachments/assets/963743da-e99f-45b9-a973-7f7fde73c385

<img src="asset/newupdated.png" alt="Term-AI terminal interface" width="850" />

</div>

## Features

### Terminal-native AI workspace

- Responsive mouse-and-keyboard Textual interface.
- Markdown-rendered answers with headings, lists, links, and code blocks.
- Session conversation history and one-key memory clearing.
- Expandable rich input panel for larger prompts and pasted content.
- Reply copying directly from the terminal UI.
- Async worker execution so network operations do not freeze the interface.

### Dynamic multi-model routing

- Fetches the current OpenRouter model catalog instead of hardcoding model names.
- Filters for free models that can produce text-chat output.
- Excludes image, video, music, Whisper, and TTS-only model families.
- Displays context-window and vision capability information.
- Sorts compatible models by context length.
- Uses a six-hour local catalog cache for faster startup and offline resilience.
- Falls back to OpenRouter's free router when live discovery and cache are unavailable.

### Optional local agent tools

Agent Mode adds explicit slash commands:

```text
/shell <command>
/read  <path>
/write <path> <content>
/fetch <url>
```

Shell execution uses asynchronous subprocesses, captures stdout/stderr, enforces a timeout, and presents a confirmation workflow before execution.

### Voice input and output

- Local speech-to-text with `faster-whisper`.
- Non-blocking microphone capture using `sounddevice`.
- CPU-friendly Whisper `tiny` model with `int8` inference.
- Neural text-to-speech through `edge-tts`.
- Cross-platform playback support.
- Independent controls for recording, TTS toggle, and immediate speech cancellation.

### Packaging and delivery

- Modern `pyproject.toml` package configuration.
- Console entry point: `ai-agent`.
- Core and optional voice dependency groups.
- PyPI distribution as `multi-model-term-ai`.
- GitHub Actions workflow for wheel/sdist builds and trusted PyPI publishing.
- Secure `.env` credential handling with a guided first-run API-key screen.

## Architecture

```mermaid
flowchart LR
    U[User] --> T[Textual TUI]
    T --> W[Async worker]
    W --> L[LangChain orchestration]
    L --> O[OpenRouter chat model]

    T --> M[Dynamic model selector]
    M --> C{Catalog source}
    C -->|Live| API[OpenRouter models API]
    C -->|Cached| CACHE[6-hour local cache]
    C -->|Unavailable| FALLBACK[Free-router fallback]

    T --> A{Agent Mode}
    A --> SH["/shell command"]
    A --> R["/read file"]
    A --> WR["/write file"]
    A --> F["/fetch URL"]

    T --> V{Voice Mode}
    V --> STT[faster-whisper STT]
    V --> TTS[edge-tts output]
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `ai_terminal/__main__.py` | Textual application, screens, conversation flow, tools, and voice engine |
| `ai_terminal/open_router.py` | Live model discovery, compatibility filtering, caching, and fallback routing |
| `pyproject.toml` | Package metadata, dependencies, optional extras, and CLI entry point |
| `.github/workflows/publish.yaml` | Build and trusted PyPI release automation |

## Engineering highlights

### Non-blocking UI architecture

LLM requests, speech transcription, TTS generation, web access, and subprocess operations are kept outside the main Textual event loop. The interface remains usable while longer operations run.

### Capability-aware model filtering

A free model is not automatically a chat model. Term-AI checks OpenRouter architecture metadata and applies an additional model-family filter to prevent incompatible image, audio, video, or music models from appearing in the chat selector.

```python
output_modalities = architecture.get("output_modalities")
if output_modalities:
    return "text" in output_modalities
```

### Resilient model discovery

```text
Live OpenRouter catalog
        ↓ unavailable
Fresh local cache
        ↓ unavailable
Emergency free-router fallback
```

This design avoids making application startup entirely dependent on one catalog request.

### Progressive enhancement

The core assistant works without voice packages. STT and TTS are optional extras, detected at runtime, so users can choose a lightweight text-only installation or the complete voice experience.

## Installation

### Install from PyPI

The recommended isolated installation uses `pipx`:

```bash
pipx install multi-model-term-ai
ai-agent
```

Standard pip installation is also supported:

```bash
pip install multi-model-term-ai
ai-agent
```

### Install with voice support

```bash
pipx install "multi-model-term-ai[voice]"
```

Or from source:

```bash
git clone https://github.com/Devesh-tiw/Term-AI.git
cd Term-AI
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[voice]"
ai-agent
```

> On Linux, microphone capture may require PortAudio and speech playback requires an available player such as `ffplay`, `mpg123`, or `aplay`.

Example for Ubuntu/Debian:

```bash
sudo apt install portaudio19-dev ffmpeg
```

## Configuration

Term-AI requires an OpenRouter API key. The first-run setup screen can save it locally, or configure it manually:

```bash
cp .env.example .env
```

```env
OPENROUTER_API_KEY=your_openrouter_api_key
```

Create a key at [openrouter.ai/keys](https://openrouter.ai/keys).

Never commit `.env`, API keys, or other credentials.

## Usage

Launch from any directory after installation:

```bash
ai-agent
```

### Keyboard controls

| Key | Action |
|---|---|
| `Ctrl+C` | Quit |
| `Ctrl+L` | Clear conversation memory |
| `Ctrl+P` | Toggle the rich input panel |
| `Ctrl+Y` | Copy the latest reply |
| `F5` | Start/stop voice recording |
| `F6` | Toggle TTS ON/OFF |
| `F7` | Toggle Agent Mode |
| `F8` | Stop current speech |

## Agent Mode

Enable Agent Mode with `F7`, then use explicit commands.

### Run a command

```text
/shell python --version
```

### Read a file

```text
/read pyproject.toml
```

### Write a file

```text
/write notes.txt Project notes from Term-AI
```

### Fetch a webpage

```text
/fetch https://example.com
```

> Agent tools operate on the local machine and are not a security sandbox. Review commands and paths carefully, especially when working in repositories containing credentials or sensitive files.

## Voice Mode

1. Press `F5` to begin recording.
2. Press `F5` again to stop and transcribe locally.
3. Review or submit the transcribed prompt.
4. Press `F6` to enable spoken AI replies.
5. Press `F8` to stop speech immediately.

The Whisper model is loaded lazily and can also be preloaded to reduce first-transcription latency.

## Model discovery and caching

The OpenRouter integration stores compatible free-model metadata at:

```text
~/.cache/ai-terminal-app/free_models_cache.json
```

The cache expires after six hours. Model entries are filtered using:

- Prompt and completion pricing.
- Output modality metadata.
- Fallback modality strings.
- Known non-chat family patterns.
- Valid model identifiers.

The cache contains public model metadata, never the API key.

## Project structure

```text
Term-AI/
├── ai_terminal/
│   ├── __init__.py
│   ├── __main__.py
│   └── open_router.py
├── asset/
│   └── newupdated.png
├── .github/
│   └── workflows/
│       └── publish.yaml
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Build and release

Build locally:

```bash
python -m pip install --upgrade build
python -m build
```

The release workflow:

1. Checks out the repository.
2. Builds source and wheel distributions on Python 3.12.
3. Uploads distribution artifacts.
4. Publishes to PyPI through GitHub's trusted-publishing/OIDC flow.

The workflow runs on a published GitHub release or manual dispatch.

## Current limitations

- Conversation memory is session-local and is not persisted after exit.
- OpenRouter response time and model availability depend on third-party services.
- The model selector currently focuses on free text-chat-capable models.
- TTS requires network access and an available local audio player.
- The Whisper model has an initial download/load cost.
- Agent tools are local utilities, not a sandboxed autonomous execution environment.
- Automated unit and integration coverage is still a roadmap item.

## Roadmap

- [ ] Token-by-token response streaming
- [ ] Persistent and selectable conversation sessions
- [ ] Sandboxed tool execution with workspace boundaries
- [ ] Tool permission profiles and audit history
- [ ] Configurable Whisper model and TTS voice selection
- [ ] Model search, favorites, and capability filters
- [ ] Automated unit, integration, and packaging tests
- [ ] Structured logging and performance telemetry
- [ ] Plugin interface for custom tools and providers

## Contributing

Contributions are welcome for bug fixes, accessibility, provider integrations, test coverage, packaging, and tool safety.

```bash
git clone https://github.com/Devesh-tiw/Term-AI.git
cd Term-AI
python3 -m venv venv
source venv/bin/activate
python -m pip install -e ".[voice]"
```

Create a focused branch, document the change, and open a pull request with reproduction or verification steps.

## Security

- Keep `.env` out of version control.
- Never paste API keys into prompts, screenshots, issues, or terminal recordings.
- Treat `/shell` and `/write` as privileged local operations.
- Review fetched content before using it in subsequent commands.
- Revoke and rotate a key immediately if it is exposed.

## License

The package metadata declares the MIT License. Add a root `LICENSE` file before the next release so repository and package metadata remain aligned.

---

<div align="center">

**Term-AI demonstrates production-style Python packaging, asynchronous UI engineering, resilient API integration, optional local inference, agent tooling, and automated delivery—inside a terminal-native experience.**

</div>
