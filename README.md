# ChaturVision

ChaturVision is a deterministic, CV-first chessboard capture system that converts real-board gameplay into validated moves, PGN, and Stockfish analysis.

## What is implemented

- OpenCV board detection and perspective warping
- 8x8 grid mapping and square feature extraction
- Temporal change detection with frame buffering
- Legal move reconciliation with python-chess
- PGN generation and FEN tracking
- Stockfish evaluation via UCI wrapper
- Django API for PGN upload and analysis replay

## Quick start

1. Install Python dependencies.
2. Ensure a Stockfish binary is available at `Vision Board Anlaysis/stockfish/stockfish-windows-x86-64-avx2.exe` or set a custom path in code.
3. Run the live pipeline or start the Django backend.

## Project layout

- `chaturvision/` - reusable CV, chess, and analysis modules
- `backend/` - Django API shell for upload and replay workflows
- `Vision Board Anlaysis/` - legacy prototype and bundled assets
# ChaturVision: Real-Board Chess Recognition and Analysis System
