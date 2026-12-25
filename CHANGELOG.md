# Changelog

All notable changes to ChaturVision are documented in this file.

## [1.0.0] - 2026-12-25

### Added
- Camera-based desktop application for physical chessboard tracking.
- Perspective correction and board-square change detection.
- Reusable live computer-vision pipeline with camera-index and video-file input.
- Chess move reconstruction and legal-move handling in the reusable pipeline.
- Special-move handling, including castling and en passant, in the reusable pipeline.
- PGN generation and game-result header updates.
- Stockfish UCI evaluation and desktop evaluation display.
- Desktop checkmate notification with the winner's player name.
- Django dashboard and API for PGN upload and analysis.
- Automated tests for move validation/reconstruction, camera geometry/stability, PGN results, and core pipeline behaviour.
- Documentation for installation, usage, configuration, testing, packaging, and known limitations.

### Notes
- Computer-vision detectors are heuristic prototypes and are sensitive to camera and environmental conditions.
- The Django configuration is intended for local development, not production deployment.
- Third-party components retain their own licence terms.
