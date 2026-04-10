from __future__ import annotations

from io import StringIO

import chess
import chess.pgn
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from chaturvision.analysis.game_analyzer import GameAnalyzer
from chaturvision.config.constants import DEFAULT_STOCKFISH_PATH
from chaturvision.engine.stockfish_engine import StockfishEngine


@require_http_methods(["GET"])
def dashboard(request):
    return render(request, "chaturvision_api/dashboard.html")


@require_http_methods(["GET"])
def health(request):
    return JsonResponse({"status": "ok"})


@csrf_exempt
@require_http_methods(["POST"])
def upload_pgn(request):
    uploaded = request.FILES.get("pgn")
    if uploaded is None:
        return JsonResponse({"error": "missing_pgn_file"}, status=400)

    content = uploaded.read().decode("utf-8", errors="ignore")
    game = chess.pgn.read_game(StringIO(content))
    if game is None:
        return JsonResponse({"error": "invalid_pgn"}, status=400)

    moves = list(game.mainline_moves())
    return JsonResponse({"moves": [move.uci() for move in moves], "move_count": len(moves)})


@csrf_exempt
@require_http_methods(["POST"])
def analyze_pgn(request):
    uploaded = request.FILES.get("pgn")
    if uploaded is None:
        return JsonResponse({"error": "missing_pgn_file"}, status=400)

    content = uploaded.read().decode("utf-8", errors="ignore")
    game = chess.pgn.read_game(StringIO(content))
    if game is None:
        return JsonResponse({"error": "invalid_pgn"}, status=400)

    engine = StockfishEngine(DEFAULT_STOCKFISH_PATH)
    analyzer = GameAnalyzer(engine)
    report = analyzer.analyze(game)
    return JsonResponse(
        {
            "acpl": report.acpl,
            "move_count": len(report.moves),
            "critical_positions": report.critical_positions,
            "moves": [
                {
                    "move": item.move,
                    "eval_before": item.eval_before,
                    "eval_after": item.eval_after,
                    "centipawn_loss": item.centipawn_loss,
                    "quality": item.quality,
                }
                for item in report.moves
            ],
        }
    )

