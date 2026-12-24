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

## Live move-detection setup

The live pipeline assumes a fixed camera, a standard starting position, and White's back rank along the bottom edge after the board is rectified. Keep the whole board visible and wait for the pieces and camera to settle after each move. It waits for five consecutive stable frames by default, compares against the last accepted position, and accepts a move only when the changed squares exactly match a legal move, including castling and en passant.

This is a computer-vision heuristic, not a trained piece-recognition model. Camera footage, lighting, piece appearance, and board-detection quality vary; verify it with your own setup before relying on its PGN as a complete record.

## Quick start

1. Install Python dependencies.
2. Ensure a Stockfish binary is available at `Vision Board Anlaysis/stockfish/stockfish-windows-x86-64-avx2.exe` or set a custom path in code.
3. Run the live pipeline or start the Django backend.

## Project layout

- `chaturvision/` - reusable CV, chess, and analysis modules
- `backend/` - Django API shell for upload and replay workflows
- `Vision Board Anlaysis/` - legacy prototype and bundled assets
# ChaturVision: Real-Board Chess Recognition and Analysis System
