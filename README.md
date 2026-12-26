# ChaturVision

**Turn a physical chess game into a digital game — and save it as PGN.**

ChaturVision is a camera-based chess digitization project that observes a physical chessboard, reconstructs candidate moves from visual changes, validates those moves against chess rules, and records the game in Portable Game Notation (PGN).

It combines **Python, OpenCV, NumPy, `python-chess`, Stockfish, Tkinter, Pygame, and Django**. The goal is to make digital chess recording possible with an ordinary physical chessboard and a camera, without requiring specialised electronic chess hardware.

> **Project status:** The computer-vision detectors are heuristic prototypes, not a trained piece-recognition model. Camera angle, lighting, board layout, piece appearance, glare, shadows, and hand occlusion can affect detection. Review generated moves and PGNs against the physical game. The desktop application and reusable pipeline have different camera workflows.

---

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Project components](#project-components)
- [Technology stack](#technology-stack)
- [Requirements](#requirements)
- [Installation](#installation)
- [Run the desktop application](#run-the-desktop-application)
- [Run the reusable live CV pipeline](#run-the-reusable-live-cv-pipeline)
- [Run the Django dashboard and API](#run-the-django-dashboard-and-api)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Testing](#testing)
- [Build a Windows executable](#build-a-windows-executable)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Release](#release)
- [License](#license)

## Highlights

- Camera-based physical chessboard tracking using a webcam or phone-camera stream.
- Perspective correction to map the board into a regular top-down representation.
- Frame-difference and board-square change detection to identify candidate moves.
- Move reconstruction using visual changes and chess-position constraints.
- Chess-rule handling, including castling and en passant in the reusable pipeline.
- PGN generation for storing games in a widely supported chess notation format.
- Stockfish UCI evaluation and chess analysis.
- Desktop interface with a digital board, player names, evaluation display, and checkmate notice.
- Desktop game controls for reviewing moves, resigning, and claiming threefold-repetition or 50-move draws; stalemate and other automatic endings are reported.
- Django dashboard and API for PGN upload, parsing, and analysis.
- Automated tests for core move, camera, and PGN behaviour.

## How it works

1. **Capture frames:** Read video from a webcam or a reachable phone-camera stream.
2. **Calibrate or locate the board:** The desktop application uses four manually selected board corners. The reusable pipeline attempts automatic board detection.
3. **Correct perspective:** Transform the selected board region into a regular grid for analysis.
4. **Compare board states:** Inspect changes between frames and board-square regions to find candidate source and destination squares.
5. **Reconstruct and validate:** Compare candidate changes with the current chess position and legal moves. `python-chess` provides chess rules and move handling.
6. **Update the digital game:** Apply an accepted move and append it to the current game record.
7. **Analyse and save:** Use Stockfish for engine evaluation and save the game as PGN.

**Piece recognition approach:** ChaturVision does not use a trained model to classify every chess piece. Its move detector relies on image changes and legal-move matching against the current game state.

## Project components

ChaturVision currently provides three separate entry points. They share the same overall goal but do not use identical camera workflows.

### 1. Camera desktop application

Location: `Vision Board Anlaysis/`

The Tkinter/Pygame desktop application:

- Displays a digital chessboard.
- Reads a phone-camera stream.
- Uses four manually selected board corners for perspective mapping.
- Detects likely moves from changes in the camera view.
- Displays Stockfish evaluation.
- Records games as PGN.
- Displays a checkmate notice with the winner's player name.
- Updates the PGN result header when a game ends.

### 2. Reusable live computer-vision pipeline

Location: `chaturvision/`

The reusable Python pipeline:

- Reads from a camera index or video file.
- Attempts to detect the board automatically.
- Processes frames and detects candidate board changes.
- Reconstructs and validates candidate moves.
- Handles special moves supported by the pipeline.
- Prints accepted moves and their evaluations in the terminal.

### 3. Django dashboard and API

Location: `backend/`

The local Django application provides:

- A dashboard for working with PGN files.
- PGN upload and parsing.
- Main-line move extraction.
- PGN analysis metrics, including ACPL, move evaluations, move quality, and critical positions.

The current Django configuration uses SQLite and development settings. It is intended for local use, not public production hosting.

## Technology stack

| Technology | Purpose |
|---|---|
| **Python 3.10+** | Primary language for the vision pipeline, desktop application, chess workflow, and backend integration. |
| **OpenCV** | Camera capture and image processing; board-region handling, perspective correction, and frame/square change detection. |
| **NumPy** | Numerical array and image operations used by the vision pipeline. |
| **`python-chess`** | Chess position representation, legal move generation and validation, move application, PGN handling, and UCI engine communication. |
| **Stockfish** | UCI chess engine used for position evaluation and chess analysis. |
| **Tkinter** | Desktop application windows and input controls. |
| **Pygame** | Desktop board interface and piece rendering. |
| **Django** | Local dashboard and HTTP API for PGN upload and analysis. |
| **SQLite** | Default database for the Django development configuration. |
| **PyInstaller** | Packaging the desktop application as a Windows executable. |
| **`unittest`** | Automated test execution. |

### Languages and formats

- **Python:** Main application and backend language.
- **HTML / Django templates:** Dashboard presentation.
- **PGN (Portable Game Notation):** Text format used to record chess games. PGN is a data format, not a programming language.
- **UCI (Universal Chess Interface):** Protocol used to communicate with Stockfish.

## Requirements

- Python **3.10 or newer**. Python 3.12 is used for development.
- Windows is recommended for the desktop application and bundled executable.
- A webcam or reachable phone-camera stream.
- A physical chessboard with a visible playable board area.
- An **AVX2-capable CPU** for the bundled Windows Stockfish executable.
- A compatible Stockfish binary can be supplied to the reusable pipeline if the bundled binary is unsuitable.

Python dependencies are listed in [`requirements.txt`](requirements.txt). The bundled Stockfish executable and its accompanying files are in `Vision Board Anlaysis/stockfish/`.

## Installation

Run from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If Python 3.12 is not registered with the Python launcher, use another installed Python 3.10+ version with `-m venv .venv`, then install the requirements using the virtual environment's Python executable.

## Run the desktop application

From the repository root in PowerShell:

```powershell
Push-Location 'Vision Board Anlaysis'
..\.venv\Scripts\python.exe main.py
Pop-Location
```

### Desktop setup

1. Enter the White and Black player names.
2. Set up the physical board in the standard starting position.
3. Ensure White's back rank is at the bottom of the digital board.
4. Click the four playable-board corners in this order: **top-left, top-right, bottom-right, bottom-left**.
5. Keep the camera and pieces still while the application captures its baseline.
6. Make legal moves and allow the board to settle after each move.

The desktop application's phone-camera URL is currently configured in `Vision Board Anlaysis/main.py`:

```text
https://192.168.1.4:4343/video
```

If the phone's address or port changes, update the `url` value in that file before running or rebuilding. The phone and computer must be able to communicate over the network.

Moves are recorded to a PGN file in the application's working directory. When checkmate is detected, the application displays the winner's name and updates the PGN result to `1-0` or `0-1`.

Use **Back** and **Forward** to review recorded positions without changing the live game. **Resign** ends the game for the side to move. **Claim draw** is available when threefold repetition or the 50-move rule can be claimed; stalemate and automatic draw endings are detected after a move. The board and PGN record show the game-ending reason.

## Run the reusable live CV pipeline

From the repository root:

```powershell
& .\.venv\Scripts\python.exe -m chaturvision.run_live --source 0
```

| Option | Default | Description |
|---|---:|---|
| `--source` | `0` | Camera index or video file path, for example `1` or `.
ecording.mp4`. |
| `--stockfish` | Bundled Windows engine path | Optional path to a compatible Stockfish executable. |

Press **Q** in the OpenCV window to stop. Accepted moves and their evaluations are printed in the terminal.

## Run the Django dashboard and API

Start the development server from the repository root:

```powershell
& .\.venv\Scripts\python.exe backend\manage.py runserver 127.0.0.1:8000
```

Open the dashboard at:

```text
http://127.0.0.1:8000/api/
```

The server uses SQLite and Django's development configuration. Do not expose this development server directly to the public internet.

## API reference

PGN upload endpoints accept `multipart/form-data` with a file field named `pgn`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health/` | Returns a simple health status. |
| `POST` | `/api/upload-pgn/` | Parses a PGN and returns its main-line moves as UCI plus a move count. |
| `POST` | `/api/analyze-pgn/` | Analyses the PGN and returns ACPL, move evaluations, move quality, and critical positions. |

Example PowerShell requests:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health/

curl.exe -F "pgn=@.\game.pgn" http://127.0.0.1:8000/api/upload-pgn/

curl.exe -F "pgn=@.\game.pgn" http://127.0.0.1:8000/api/analyze-pgn/
```

The current upload handlers read PGN files in memory; they do not persist uploaded files.

## Configuration

| Component | Configuration |
|---|---|
| Desktop camera stream | URL is set in `Vision Board Anlaysis/main.py`. |
| Bundled Stockfish | `Vision Board Anlaysis/stockfish/stockfish-windows-x86-64-avx2.exe`. |
| Reusable pipeline | Board size, frame history, detector thresholds, and default Stockfish path are in `chaturvision/config/`. |
| Django | Development settings are in `backend/backend/settings.py`; default database is SQLite. |

## Testing

Run the complete test suite from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover move validation and reconstruction, camera geometry and stability, PGN results, and core pipeline behaviour. Automated tests do not replace testing with the actual physical board and camera.

## Build a Windows executable

Install PyInstaller:

```powershell
& .\.venv\Scripts\python.exe -m pip install pyinstaller
```

Build the legacy camera desktop app as a single-file Windows executable:

```powershell
& .\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onefile --windowed --name ChaturVision --collect-all pygame --add-data "Vision Board Anlaysis\pieces;pieces" --add-data "Vision Board Anlaysis\stockfish\stockfish-windows-x86-64-avx2.exe;stockfish" "Vision Board Anlaysis\main.py"
```

Output:

```text
dist\ChaturVision.exe
```

The executable includes the Python application dependencies, piece images, and Stockfish. Python does not need to be installed on the target computer. The one-file build is large and extracts bundled files at startup.

- Build on Windows for Windows; PyInstaller does not cross-compile executables for another operating system.
- The target CPU must support AVX2 for the bundled Stockfish binary.
- The configured phone-camera URL must be reachable.
- For troubleshooting, remove `--windowed` to keep a console window visible.
- Review third-party licence terms before redistributing a packaged build.

## Project structure

```text
ChaturVision/
├── chaturvision/
│   ├── config/
│   └── run_live.py
├── backend/
│   ├── manage.py
│   └── backend/
├── Vision Board Anlaysis/
│   ├── main.py
│   ├── pieces/
│   └── stockfish/
├── tests/
├── requirements.txt
├── README.md
├── LICENSE
└── CHANGELOG.md
```

| Path | Contents |
|---|---|
| `chaturvision/` | Reusable vision, camera, chess rules, PGN, and analysis code. |
| `chaturvision/run_live.py` | CLI entry point for the reusable live pipeline. |
| `chaturvision/config/` | Pipeline configuration, including board and detector settings. |
| `backend/` | Django project, dashboard template, and PGN API. |
| `Vision Board Anlaysis/main.py` | Desktop application and PGN workflow. |
| `Vision Board Anlaysis/pieces/` | Piece images used by the desktop application. |
| `Vision Board Anlaysis/stockfish/` | Bundled Windows Stockfish executable and associated licence files. |
| `tests/` | Unit and integration-style tests. |
| `requirements.txt` | Python runtime dependencies. |

## Troubleshooting

### Camera feed is unavailable

- Confirm that the phone-camera application is streaming.
- Confirm that both devices are on a network that permits communication.
- Check that the configured URL and port match the phone's current address.
- Run the desktop application from PowerShell to inspect diagnostic output.

### Board tracking is lost or a move is rejected

- Recalibrate by right-clicking the camera preview, then select all four playable-board corners clockwise from the top-left.
- Keep the full board visible.
- Minimize glare and hard shadows.
- Wait for the camera and pieces to settle before moving again.
- Confirm that the physical position matches the digital board and that the move is legal.

### Stockfish does not start

- Confirm that the bundled executable exists.
- Confirm that the computer's CPU supports AVX2.
- For the reusable pipeline, provide a compatible engine path with `--stockfish`.
- Rebuild the packaged executable after changing the engine binary or its location.

## Known limitations

- Detection is heuristic and is not based on a trained piece-recognition model.
- Camera angle, perspective, lighting, glare, shadows, board colours, piece appearance, and hand occlusion can affect detection.
- The desktop application requires manual selection of the four board corners.
- The reusable pipeline's automatic board detection may behave differently from the desktop application's manually calibrated workflow.
- A detected visual change is a candidate move, not proof of the player's physical action. Review the generated PGN after a game.
- The Django configuration is for local development and is not production-hardened.

## Release

The current release is **ChaturVision v1.0.1**.

See [`CHANGELOG.md`](CHANGELOG.md) for release notes. Version 1.0.2 adds desktop move-history navigation, resignation and draw-claim controls, and clearer game-ending reasons, including stalemate.

## License

ChaturVision is released under the **MIT License**. See [`LICENSE`](LICENSE) for the full text.

The MIT License applies to the ChaturVision project code authored by the copyright holder. Third-party dependencies, Stockfish, bundled assets, and other included components remain subject to their respective licences. Review those licences before redistributing a packaged build.
