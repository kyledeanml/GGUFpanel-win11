![GGUFpanel](ggufpanel.svg)

# GGUFpanel for Windows 11

A native **Windows 11** hardware-accelerated GGUF model inspector, parameter tuner, local LLM studio, and GGUF Text-to-Image workstation (ported from [GGUFpanel](https://github.com/kyledeanml/GGUFpanel)).

Styled with a sleek dark neon (`#0b0f19`) theme and native Windows 11 dark titlebar (`DwmSetWindowAttribute`), GGUFpanel enables instant model inspection, NVIDIA CUDA GPU layer offloading, real-time streaming chat (including thinking models like Qwen3), and local diffusion image generation.

## Features

- **Native Windows 11 PySide6 Desktop App (`ggufpanel_win.py`)**:
  - Dark neon `#0b0f19` theme with cyan highlights, native Windows 11 dark caption bar, SVG watermark, and multi-resolution `.ico` icon.
  - Standalone executable packaging via PyInstaller (`GGUFpanel.exe`), Start Menu & Desktop shortcuts, and `.gguf` file association (`install_win11.ps1`).
  - Drag-and-drop support for `.gguf` models and context files.
- **Instant GGUF Binary Parser (`gguf_parser.py`)**:
  - Inspects GGUF headers (v1, v2, v3) and multi-format checkpoints (`.safetensors`, `.pt`, `.bin`, `.onnx`) without loading full weights into memory.
  - Architecture detection (`llama`, `qwen3`, `qwen2`, `gemma3`, `phi3`, `mistral`, plus diffusion families `z-image-turbo`, `flux1-dev`, `qwen-image-2.1`, `sd3.5`, `sdxl`).
  - Exact parameter count, quantization format, context length, and transformer block counts.
- **Local LLM Streaming Studio (`llama-server.exe`)**:
  - Automatic NVIDIA GPU detection via PyTorch or `nvidia-smi` fallback (no PyTorch install required).
  - Interactive GPU layer offloading slider (`-ngl`), preset system role templates, context file attachments (`.pdf`, `.docx`, `.py`, `.csv`, `.xlsx`, `.json`, `.md`, images), and live **Stop** cancellation.
  - Supports reasoning/thinking models (`delta.reasoning_content` for Qwen3 / DeepSeek-R1) alongside standard chat completions.
- **GGUF Text-to-Image Studio (`sd-cli.exe` / `stable-diffusion.cpp`)**:
  - Auto-detects GGUF diffusion models and companion files (`--vae`, `--llm`, `--clip_l`, `--clip_g`, `--t5xxl`).
  - Built-in **⬇ T2I Models** setup & downloader, inline image preview, full-size viewer, Save As, and VRAM offload toggles.

## Quick Start (Windows 11)

### 1. Build & Install
Requires **Python 3.10+** on Windows 11:

```powershell
git clone https://github.com/kyledeanml/GGUFpanel-win11.git
cd GGUFpanel-win11
powershell -ExecutionPolicy Bypass -File .\build_win11.ps1
```

This installs Python dependencies (`PySide6-Essentials`, `pyinstaller`, `pillow`), builds `dist\GGUFpanel\GGUFpanel.exe`, installs to `%LOCALAPPDATA%\GGUFpanel`, creates Start Menu & Desktop shortcuts, and registers `.gguf` files to open with GGUFpanel.

### 2. Inference Binaries (CUDA / CPU)
Place the Windows release binaries into isolated subfolders so their `ggml` DLLs never conflict:
- **LLM (`llama.cpp`)**: `%LOCALAPPDATA%\GGUFpanel\bin\llama\llama-server.exe` (+ DLLs)
- **Image Gen (`stable-diffusion.cpp`)**: `%LOCALAPPDATA%\GGUFpanel\bin\sd\sd-cli.exe` (+ DLLs)

Or place them anywhere on your `PATH`.

### 3. Run from Source or Installed EXE
```powershell
# Run from source
python ggufpanel_win.py

# Or pass a model directly
python ggufpanel_win.py C:\Users\%USERNAME%\Documents\models\model.gguf

# Run unit & security tests
python -m unittest discover -v
```

### Linux Support
The original Linux Mint Cinnamon GTK3 entrypoint (`ggufpanel.py`, `install.sh`, `run.sh`) is preserved alongside the Windows 11 port.

## License

MIT License
