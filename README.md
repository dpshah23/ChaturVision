# ChaturVision

ChaturVision turns physical chess games into legal digital moves and PGN records. It combines computer vision, `python-chess`, Stockfish analysis, a camera-based desktop app, and a small Django dashboard/API.

> **Project status:** The computer-vision detectors are heuristic prototypes. Camera angle, lighting, board layout, and piece appearance affect detection. Check generated moves and PGNs against the physical game.

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Run the camera desktop app](#run-the-camera-desktop-app)
- [Run the live CV pipeline](#run-the-live-cv-pipeline)
- [Run the Django dashboard and API](#run-the-django-dashboard-and-api)
- [Configuration](#configuration)
- [Tests](#tests)
- [Build a Windows executable](#build-a-windows-executable)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Limitations and distribution](#limitations-and-distribution)

## Overview

There are three ways to use the project:

1. **Camera desktop app** — the legacy Tkinter/Pygame app in `Vision Board Anlaysis/`. It displays a digital board, detects moves from a phone camera feed, shows Stockfish evaluation, and writes a PGN.
2. **Live CV pipeline** — the reusable `chaturvision` Python pipeline. It reads a camera or video source, detects a board, validates candidate moves, and prints accepted moves and evaluations.
3. **Django dashboard/API** — a local web interface for uploading PGNs and viewing analysis metrics.

These are separate entry points and have different camera workflows. The desktop app uses four manually selected board corners; the reusable pipeline attempts to detect the board automatically.

## Features

- Perspective correction and board-square change detection.
- Move validation, including special-move handling in the reusable pipeline.
- PGN generation and Stockfish UCI evaluation.
- Desktop checkmate notice with the winner's player name.
- Desktop Stockfish evaluation bar.
- PGN result headers updated when a game ends.
- Django endpoints for PGN upload and analysis.

## Requirements

- Python 3.10 or newer (Python 3.12 is used for development).
- Windows is recommended for the desktop app and bundled executable.
- A webcam or reachable phone-camera stream.
- An AVX2-capable CPU for the bundled Windows Stockfish executable. A different compatible Stockfish binary can be selected for the reusable pipeline.

Python dependencies are listed in [`requirements.txt`](requirements.txt). The bundled Stockfish executable is in `Vision Board Anlaysis/stockfish/`.

## Installation

From the repository root, create a virtual environment and install the dependencies:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the Python launcher does not have Python 3.12 registered, use another installed Python 3.10+ version with `-m venv .venv`.

## Run the camera desktop app

From the repository root in PowerShell:

```powershell
Push-Location 'Vision Board Anlaysis'
..\.venv\Scripts\python.exe main.py
Pop-Location
```

1. Enter the White and Black player names.
2. Set up the physical board in the standard starting position, with White's back rank at the bottom of the digital board.
3. Click the playable board's corners in this order: **top-left, top-right, bottom-right, bottom-left**.
4. Keep the camera and pieces still while the app captures its baseline. Make legal moves and allow the board to settle after each move.

The app's current camera URL is `https://192.168.1.4:4343/video`. If the phone's address or port changes, update the `url` value in `Vision Board Anlaysis/main.py` before running or rebuilding. The phone and computer must be able to reach each other over the network.

Moves are recorded to a PGN in the app's working directory. When checkmate is detected, the board displays the winner's name and the PGN result is set to `1-0` or `0-1`.

## Run the live CV pipeline

From the repository root:

```powershell
& .\.venv\Scripts\python.exe -m chaturvision.run_live --source 0
```

Options:

| Option | Default | Description |
| --- | --- | --- |
| `--source` | `0` | Camera index or video file path. Examples: `1` or `.\recording.mp4`. |
| `--stockfish` | Bundled Windows engine path | Optional path to a Stockfish executable. |

Press **Q** in the OpenCV window to stop. Accepted moves and their evaluation are printed in the terminal.

## Run the Django dashboard and API

Start the development server from the repository root:

```powershell
& .\.venv\Scripts\python.exe backend\manage.py runserver 127.0.0.1:8000
```

Open the dashboard at <http://127.0.0.1:8000/api/>. The server uses SQLite and Django's development configuration.

### API endpoints

All PGN uploads use `multipart/form-data` with a file field named `pgn`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health/` | Returns a simple health status. |
| `POST` | `/api/upload-pgn/` | Parses a PGN and returns its main-line moves as UCI plus a move count. |
| `POST` | `/api/analyze-pgn/` | Analyzes the PGN and returns ACPL, move evaluations, move quality, and critical positions. |

Example requests from PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health/
curl.exe -F "pgn=@.\game.pgn" http://127.0.0.1:8000/api/upload-pgn/
curl.exe -F "pgn=@.\game.pgn" http://127.0.0.1:8000/api/analyze-pgn/
```

The upload handlers read PGNs in memory; they do not save uploaded files.

## Configuration

- **Legacy desktop camera:** camera URL is currently set in `Vision Board Anlaysis/main.py`.
- **Bundled Stockfish:** `Vision Board Anlaysis/stockfish/stockfish-windows-x86-64-avx2.exe`.
- **Reusable pipeline defaults:** board size, frame history, detector thresholds, and default Stockfish path are in `chaturvision/config/`.
- **Django:** development settings are in `backend/backend/settings.py`; the default database is SQLite.

## Tests

Run the complete test suite from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover move validation and reconstruction, camera geometry and stability, PGN results, and core pipeline behavior. They do not replace testing with the physical camera and board.

## Build a Windows executable

The following builds the legacy camera desktop app as a single-file Windows executable. From the repository root:

```powershell
& .\.venv\Scripts\python.exe -m pip install pyinstaller
& .\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onefile --windowed --name ChaturVision --collect-all pygame --add-data "Vision Board Anlaysis\pieces;pieces" --add-data "Vision Board Anlaysis\stockfish\stockfish-windows-x86-64-avx2.exe;stockfish" "Vision Board Anlaysis\main.py"
```

The output is `dist\ChaturVision.exe`. It includes Python dependencies, piece images, and Stockfish, so Python does not need to be installed on the target computer. The one-file build is large and extracts bundled files when it starts. The target CPU must support AVX2, and the configured phone-camera URL must be reachable.

For troubleshooting a packaged app, remove `--windowed` from the build command to keep a console window visible. Build on Windows for Windows; PyInstaller does not cross-compile executables for another operating system.

## Project structure

| Path | Contents |
| --- | --- |
| `chaturvision/` | Reusable vision, camera, chess rules, PGN, and analysis code. |
| `chaturvision/run_live.py` | CLI entry point for the reusable live pipeline. |
| `backend/` | Django project, dashboard template, and PGN API. |
| `Vision Board Anlaysis/main.py` | Legacy camera desktop app and PGN workflow. |
| `Vision Board Anlaysis/pieces/` | Piece images used by the desktop app. |
| `Vision Board Anlaysis/stockfish/` | Bundled Windows Stockfish executable and its license files. |
| `tests/` | Unit and integration-style tests. |
| `requirements.txt` | Python runtime dependencies. |

## Troubleshooting

### Camera feed is unavailable

- Confirm the phone-camera app is streaming and both devices are on a network that permits access between them.
- Check that the configured URL and port match the phone's current address.
- For the desktop app, run the source from PowerShell to see diagnostic output.

### Board tracking is lost or a move is rejected

- Recalibrate by right-clicking the camera preview, then select all four playable-board corners clockwise from the top-left.
- Keep the full board visible, minimize glare and shadows, and wait for the pieces and camera to settle before moving again.
- Confirm the physical position matches the digital board and that the move is legal.

### Stockfish does not start

- Confirm the bundled executable exists and that the computer's CPU supports AVX2.
- For the reusable pipeline, pass a compatible engine path with `--stockfish`.
- For a packaged executable, rebuild after changing the engine binary or its location.

## Limitations and distribution

Move detection relies on image changes and legal-move matching; it is not a trained piece-recognition model. Camera position, lighting, board colors, pieces, and hand occlusion can affect results. Review the PGN after a game.

The Django settings are intended for local development, not public production hosting. In particular, do not expose the development server directly to the internet; configure production security settings before deployment.

The executable bundles third-party Python packages and Stockfish. Review the relevant dependency and Stockfish license files before redistributing a built executable.
