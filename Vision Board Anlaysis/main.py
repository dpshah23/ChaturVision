import tkinter as tk
from tkinter import messagebox
import chess
import chess.pgn
import chess.engine
import uuid
import cv2
import pygame
from PIL import Image, ImageTk
import datetime
import os
import numpy as np
import threading
import time
from pathlib import Path
import sys

CAMERA_VIEW_SIZE = 600
FRAME_ANALYSIS_INTERVAL = 2
MAX_EXTRA_CHANGED_SQUARES = 2
MAX_DETECTED_CHANGED_SQUARES = 8
SQUARE_CHANGE_THRESHOLD = 12.0
MIN_MOVE_SQUARE_STRENGTH = SQUARE_CHANGE_THRESHOLD * 1.5
MIN_EXTRA_SQUARE_STRENGTH_MARGIN = SQUARE_CHANGE_THRESHOLD * 0.5
MIN_STABLE_FRAME_SAMPLES = 4
REQUIRED_STABLE_FRAME_SAMPLES = 6
STOCKFISH_ANALYSIS_TIME = 0.4

cap = None  
board = chess.Board()  
piece_images = {} 
screen = None
filename = None
last_move_changed_squares = set()
white_player_name = "White"
black_player_name = "Black"
board_lock = threading.Lock()
game_over_reason = None


def resource_path(*parts):
    bundle_root = Path(
        getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)
    )
    return bundle_root.joinpath(*parts)


def camera_view_geometry(frame_shape, view_size=CAMERA_VIEW_SIZE):
    frame_height, frame_width = frame_shape[:2]
    scale = min(view_size / frame_width, view_size / frame_height)
    view_width = max(1, int(round(frame_width * scale)))
    view_height = max(1, int(round(frame_height * scale)))
    offset_x = (view_size - view_width) // 2
    offset_y = (view_size - view_height) // 2
    return view_width, view_height, offset_x, offset_y


def map_camera_view_to_frame(x, y, frame_shape, view_size=CAMERA_VIEW_SIZE):
    frame_height, frame_width = frame_shape[:2]
    view_width, view_height, offset_x, offset_y = camera_view_geometry(
        frame_shape,
        view_size,
    )

    if not (offset_x <= x < offset_x + view_width and offset_y <= y < offset_y + view_height):
        return None

    frame_x = (x - offset_x) * frame_width / view_width
    frame_y = (y - offset_y) * frame_height / view_height
    return frame_x, frame_y


def fit_camera_frame(frame, view_size=CAMERA_VIEW_SIZE):
    view_width, view_height, offset_x, offset_y = camera_view_geometry(
        frame.shape,
        view_size,
    )

    view = np.zeros((view_size, view_size, 3), dtype=frame.dtype)
    resized = cv2.resize(frame, (view_width, view_height))
    view[offset_y : offset_y + view_height, offset_x : offset_x + view_width] = resized
    return view


def estimate_frame_stabilization(anchor, current, board_points):
    mask = np.zeros(anchor.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(board_points).astype(np.int32), 255)
    anchor_points = cv2.goodFeaturesToTrack(
        anchor,
        maxCorners=600,
        qualityLevel=0.01,
        minDistance=8,
        mask=mask,
        blockSize=7,
    )
    if anchor_points is None or len(anchor_points) < 8:
        return None

    current_points, status, _ = cv2.calcOpticalFlowPyrLK(
        anchor,
        current,
        anchor_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        ),
    )
    if current_points is None or status is None:
        return None

    tracked = status.reshape(-1) == 1
    current_points = current_points[tracked].reshape(-1, 2)
    anchor_points = anchor_points[tracked].reshape(-1, 2)
    if len(current_points) < 8:
        return None

    stabilization, inliers = cv2.findHomography(
        current_points,
        anchor_points,
        cv2.RANSAC,
        4.0,
    )
    if stabilization is None or inliers is None:
        return None
    inlier_count = int(np.count_nonzero(inliers))
    if inlier_count < 8 or inlier_count / len(current_points) < 0.35:
        return None
    if not np.isfinite(stabilization).all():
        return None

    return stabilization


def changed_index_to_square(index):
    return chess.square(index % 8, 7 - index // 8)


def square_to_changed_index(square):
    return (7 - chess.square_rank(square)) * 8 + chess.square_file(square)


def checkmate_winner_name(position, white_name, black_name):
    if not position.is_checkmate():
        return None

    white_won = position.turn == chess.BLACK
    player_name = white_name if white_won else black_name
    fallback_name = "White" if white_won else "Black"
    return player_name.strip() or fallback_name


def side_to_move_name(position):
    return "White" if position.turn == chess.WHITE else "Black"


def outcome_message(outcome, white_name, black_name):
    if outcome.termination == chess.Termination.CHECKMATE:
        winner = white_name if outcome.winner == chess.WHITE else black_name
        fallback = "White" if outcome.winner == chess.WHITE else "Black"
        return f"Checkmate! {winner.strip() or fallback} wins."

    messages = {
        chess.Termination.STALEMATE: "Stalemate - draw.",
        chess.Termination.INSUFFICIENT_MATERIAL: "Draw - insufficient material.",
        chess.Termination.SEVENTYFIVE_MOVES: "Draw - 75-move rule.",
        chess.Termination.FIVEFOLD_REPETITION: "Draw - fivefold repetition.",
    }
    return messages.get(
        outcome.termination,
        f"Game over - {outcome.termination.name.replace('_', ' ').lower()}.",
    )


def claimable_draw_reason(position):
    if position.can_claim_threefold_repetition():
        return "Threefold repetition"
    if position.can_claim_fifty_moves():
        return "50-move rule"
    return None


def process_move(changed_indices, square_scores=None, stale_changed_squares=None):
    global game_over_reason, last_move_changed_squares

    changed_squares = {
        changed_index_to_square(index) for index in changed_indices
    }
    if len(changed_squares) > MAX_DETECTED_CHANGED_SQUARES:
        return None
    stale_changed_squares = stale_changed_squares or set()

    with board_lock:
        if game_over_reason is not None or board.is_game_over():
            return None

        scored_moves = []
        for move in board.legal_moves:
            next_board = board.copy(stack=False)
            next_board.push(move)
            expected_changes = {
                square
                for square in chess.SQUARES
                if board.piece_at(square) != next_board.piece_at(square)
            }
            if expected_changes.issubset(changed_squares):
                extra_squares = changed_squares - expected_changes
                unexplained_extra_squares = extra_squares - stale_changed_squares
                extra_changes = len(unexplained_extra_squares)
                if square_scores is None:
                    if extra_changes > MAX_EXTRA_CHANGED_SQUARES:
                        continue
                    confidence = -extra_changes
                else:
                    expected_strength = min(
                        square_scores.get(square_to_changed_index(square), 0.0)
                        for square in expected_changes
                    )
                    if expected_strength < MIN_MOVE_SQUARE_STRENGTH:
                        continue

                    if not extra_changes:
                        confidence = expected_strength
                    else:
                        extra_strength = max(
                            square_scores.get(index, 0.0)
                            for index in changed_indices
                            if changed_index_to_square(index) in unexplained_extra_squares
                        )
                        if (
                            expected_strength - extra_strength
                            < MIN_EXTRA_SQUARE_STRENGTH_MARGIN
                        ):
                            continue
                        confidence = expected_strength - extra_strength

                scored_moves.append((confidence, move))

        if not scored_moves:
            return None

        best_score = max(score for score, _ in scored_moves)
        matching_moves = [
            move for score, move in scored_moves if score == best_score
        ]
        if len(matching_moves) == 1:
            move = matching_moves[0]
        elif all(
            candidate.from_square == matching_moves[0].from_square
            and candidate.to_square == matching_moves[0].to_square
            for candidate in matching_moves
        ):
            move = next(
                (candidate for candidate in matching_moves if candidate.promotion == chess.QUEEN),
                matching_moves[0],
            )
        else:
            return None

        previous_position = board.copy(stack=False)
        board.push(move)
        last_move_changed_squares = {
            square
            for square in chess.SQUARES
            if board.piece_at(square) != previous_position.piece_at(square)
        }
        outcome = board.outcome()
        result = outcome.result() if outcome else "*"
        termination = None
        if outcome:
            game_over_reason = outcome_message(
                outcome,
                white_player_name,
                black_player_name,
            )
            termination = outcome.termination.name.replace("_", " ").lower()
        update_pgn(move.uci(), result, termination)

    return move.uci()


def format_changed_squares(changed_indices):
    return ", ".join(
        chess.square_name(changed_index_to_square(index))
        for index in changed_indices
    )


def format_changed_square_scores(changed_indices, square_scores):
    return ", ".join(
        f"{chess.square_name(changed_index_to_square(index))}="
        f"{square_scores.get(index, 0.0):.1f}"
        for index in changed_indices
    )


def should_analyze_frame(sequence, last_sequence):
    return sequence - last_sequence >= FRAME_ANALYSIS_INTERVAL


def frames_are_stable(previous, current, threshold=5.0):
    difference = cv2.absdiff(previous, current)
    return sum(cv2.mean(difference)[:3]) / 3 < threshold


def update_stable_sample_count(previous, current, stable_count):
    if previous is None or not frames_are_stable(previous, current):
        return 1
    return stable_count + 1


def should_attempt_move_detection(stable_count, changed_square_count):
    return stable_count >= MIN_STABLE_FRAME_SAMPLES and (
        2 <= changed_square_count <= MAX_DETECTED_CHANGED_SQUARES
        or stable_count >= REQUIRED_STABLE_FRAME_SAMPLES
    )


def get_square_change_scores(reference, current):
    reference = cv2.GaussianBlur(reference, (5, 5), 0)
    current = cv2.GaussianBlur(current, (5, 5), 0)
    square_size = reference.shape[0] // 8
    interior_margin = max(12, square_size // 6)
    edge_margin = max(20, square_size // 4)
    scores = {}

    for row in range(8):
        for col in range(8):
            margin = (
                edge_margin
                if row in (0, 7) or col in (0, 7)
                else interior_margin
            )
            x1 = col * square_size + margin
            y1 = row * square_size + margin
            x2 = (col + 1) * square_size - margin
            y2 = (row + 1) * square_size - margin
            difference = cv2.absdiff(reference[y1:y2, x1:x2], current[y1:y2, x1:x2])
            scores[row * 8 + col] = sum(cv2.mean(difference)[:3]) / 3

    return scores


def find_changed_squares(reference, current, threshold=SQUARE_CHANGE_THRESHOLD):
    scores = get_square_change_scores(reference, current)
    return [index for index, score in scores.items() if score >= threshold]


def load_all_pieces():
    pieces = {
        "P": "white-pawn.png", "N": "white-knight.png", "B": "white-bishop.png",
        "R": "white-rook.png", "Q": "white-queen.png", "K": "white-king.png",
        "p": "black-pawn.png", "n": "black-knight.png", "b": "black-bishop.png",
        "r": "black-rook.png", "q": "black-queen.png", "k": "black-king.png"
    }
    
    for piece, filename in pieces.items():
        path = resource_path("pieces", filename)
        if path.is_file():
            image = pygame.image.load(str(path))
            piece_images[piece] = pygame.transform.scale(image, (75, 75))  # Resize for board
        else:
            print(f"Image not found: {path}")

def update_pgn(move, result, termination=None):
    global filename

    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as pgn_file:
            game = chess.pgn.read_game(pgn_file)
    else:
        game = None

    if game is None:
        game = chess.pgn.Game()
        game.headers["Event"] = "Chess Board Analysis"
        game.headers["White"] = white_player_name
        game.headers["Black"] = black_player_name
        game.headers["Date"] = str(datetime.date.today())

    game.headers["Result"] = result
    if termination:
        game.headers["Termination"] = termination
    node = game.end()
    node = node.add_variation(chess.Move.from_uci(move))

    with open(filename, "w", encoding="utf-8") as pgn_file:
        pgn_file.write(str(game))

    print(f"PGN updated with move: {move}")


def finish_pgn(result, termination):
    global filename

    if filename is None or not os.path.exists(filename):
        raise FileNotFoundError("The current game's PGN file is unavailable.")

    with open(filename, "r", encoding="utf-8") as pgn_file:
        game = chess.pgn.read_game(pgn_file)
    if game is None:
        raise ValueError("The current game's PGN could not be read.")

    game.headers["Result"] = result
    game.headers["Termination"] = termination
    with open(filename, "w", encoding="utf-8") as pgn_file:
        pgn_file.write(str(game))


def undo_last_move():
    global game_over_reason, last_move_changed_squares

    with board_lock:
        if not board.move_stack:
            return None
        if filename is None or not os.path.exists(filename):
            raise FileNotFoundError("The current game's PGN file is unavailable.")

        with open(filename, "r", encoding="utf-8") as pgn_file:
            game = chess.pgn.read_game(pgn_file)
        if game is None:
            raise ValueError("The current game's PGN could not be read.")

        node = game.end()
        move = board.peek()
        if node.parent is None or node.move != move:
            raise ValueError("The board and PGN do not agree on the last move.")

        node.parent.remove_variation(node)
        previous_position = board.copy(stack=True)
        previous_position.pop()
        outcome = previous_position.outcome()
        game.headers["Result"] = outcome.result() if outcome else "*"
        game.headers.pop("Termination", None)
        game_over_reason = None
        if outcome:
            game_over_reason = outcome_message(
                outcome,
                white_player_name,
                black_player_name,
            )
            game.headers["Termination"] = (
                outcome.termination.name.replace("_", " ").lower()
            )

        with open(filename, "w", encoding="utf-8") as pgn_file:
            pgn_file.write(str(game))

        board.pop()
        if board.move_stack:
            current_position = board.copy(stack=False)
            before_last_move = board.copy(stack=True)
            before_last_move.pop()
            last_move_changed_squares = {
                square
                for square in chess.SQUARES
                if before_last_move.piece_at(square)
                != current_position.piece_at(square)
            }
        else:
            last_move_changed_squares = set()

    return move.uci()


def save_pgn_and_open_new_window():
    global cap
    global filename
    global white_player_name, black_player_name
    white_player_name = entry_white.get().strip() or "White"
    black_player_name = entry_black.get().strip() or "Black"
    game_id = str(uuid.uuid4())[:8]

    game = chess.pgn.Game()
    game.headers["Event"] = "Chess Board Analysis"
    game.headers["White"] = white_player_name
    game.headers["Black"] = black_player_name
    game.headers["GameID"] = game_id
    game.headers["Date"] = str(datetime.date.today())
    game.headers["Result"] = "*"
    
    filename = f"game_{game_id} {white_player_name} Vs {black_player_name} on {datetime.date.today()}.pgn"
    with open(filename, "w", encoding="utf-8") as pgn_file:
        pgn_file.write(str(game))

    print(f"PGN file saved as {filename}")

    root.destroy()
    open_fullscreen_window()


def open_fullscreen_window():
    global cap, screen

    new_window = tk.Tk()
    new_window.attributes('-fullscreen', True)
    new_window.title("Chess Board & Camera")

    pygame_frame = tk.Frame(new_window, width=700, height=600, bg="black")
    pygame_frame.pack(side="left", fill="both", expand=True)

    pygame.init()
    screen = pygame.Surface((700, 600))
    checkmate_title_font = pygame.font.Font(None, 48)
    checkmate_winner_font = pygame.font.Font(None, 34)
    evaluation_title_font = pygame.font.Font(None, 22)
    evaluation_font = pygame.font.Font(None, 28)

    camera_panel = tk.Frame(new_window)
    camera_panel.pack(side="right", fill="both", expand=True)
    camera_status = tk.Label(
        camera_panel,
        text="Click corners TL, TR, BR, BL. Preview freezes on the first click; angled views and small camera shifts are corrected.",
        anchor="w",
    )
    camera_status.pack(side="top", fill="x")
    control_panel = tk.Frame(camera_panel)
    control_panel.pack(side="top", fill="x")
    camera_label = tk.Label(camera_panel, anchor="nw")
    camera_label.pack(side="top", fill="both", expand=True)

    url = "https://192.168.1.4:4343/video"
    cap = cv2.VideoCapture()
    stop_event = threading.Event()
    frame_lock = threading.Lock()
    frame_state = {
        "frame": None,
        "sequence": 0,
        "received_at": 0.0,
        "error": "Connecting to DroidCam...",
        "message": "Click corners TL, TR, BR, BL. Preview freezes on the first click; angled views and small camera shifts are corrected.",
        "calibration_points": [],
        "calibration_frame": None,
        "homography": None,
        "calibration_version": 0,
    }
    stockfish_path = resource_path(
        "stockfish",
        "stockfish-windows-x86-64-avx2.exe",
    )
    evaluation_lock = threading.Lock()
    evaluation_request_lock = threading.Lock()
    evaluation_requested = threading.Event()
    evaluation_state = {
        "value": 0,
        "display": "Starting",
        "error": None,
    }
    latest_fen = board.fen()
    view_ply = {"value": len(board.move_stack)}
    evaluation_requested.set()

    def request_evaluation(position):
        nonlocal latest_fen
        with evaluation_request_lock:
            latest_fen = position.fen()
        with evaluation_lock:
            evaluation_state["display"] = "Analyzing"
        evaluation_requested.set()

    def undo_move_from_ui():
        try:
            undone_move = undo_last_move()
        except (OSError, ValueError) as exc:
            with frame_lock:
                frame_state["message"] = f"Undo failed: {exc}"
            return

        if undone_move is None:
            with frame_lock:
                frame_state["message"] = "There are no moves to undo."
            return

        with board_lock:
            position = board.copy(stack=False)
            view_ply["value"] = min(view_ply["value"], len(board.move_stack))
        request_evaluation(position)
        with frame_lock:
            frame_state["message"] = (
                f"Undid {undone_move}. {side_to_move_name(position)} to move. "
                "Camera stays calibrated; "
                "make or finish the intended move."
            )

    def navigate_history(offset):
        with board_lock:
            move_count = len(board.move_stack)
            new_ply = max(0, min(move_count, view_ply["value"] + offset))
            view_ply["value"] = new_ply
            position = board.copy(stack=True)
            while len(position.move_stack) > new_ply:
                position.pop()

        with frame_lock:
            frame_state["message"] = (
                f"Showing move {new_ply} of {move_count}. "
                f"{side_to_move_name(position)} to move."
            )

    def resign_game_from_ui():
        global game_over_reason

        with board_lock:
            resigning_side = side_to_move_name(board)
        if not messagebox.askyesno(
            "Resign game",
            f"Confirm that the current player ({resigning_side}) resigns?",
            parent=new_window,
        ):
            return

        with board_lock:
            if game_over_reason is not None or board.is_game_over():
                reason = game_over_reason or outcome_message(
                    board.outcome(),
                    white_player_name,
                    black_player_name,
                )
                game_over_reason = reason
            else:
                resigning_color = board.turn
                resigning_side = side_to_move_name(board)
                winner_color = not resigning_color
                resigning_name = (
                    white_player_name
                    if resigning_color == chess.WHITE
                    else black_player_name
                ).strip() or resigning_side
                winner_name = (
                    white_player_name
                    if winner_color == chess.WHITE
                    else black_player_name
                ).strip() or ("White" if winner_color == chess.WHITE else "Black")
                reason = f"{resigning_name} resigns. {winner_name} wins."
                try:
                    finish_pgn(
                        "0-1" if resigning_color == chess.WHITE else "1-0",
                        "resignation",
                    )
                except (OSError, ValueError) as exc:
                    reason = f"Resignation failed: {exc}"
                else:
                    game_over_reason = reason

        with frame_lock:
            frame_state["message"] = reason

    def claim_draw_from_ui():
        global game_over_reason

        with board_lock:
            if game_over_reason is not None:
                reason = game_over_reason
            elif board.is_game_over():
                reason = outcome_message(
                    board.outcome(),
                    white_player_name,
                    black_player_name,
                )
                game_over_reason = reason
            else:
                draw_reason = claimable_draw_reason(board)
                if draw_reason is None:
                    reason = (
                        "Draw unavailable: threefold repetition or the "
                        "50-move rule cannot currently be claimed."
                    )
                else:
                    reason = f"{draw_reason} claimed - draw."
                    try:
                        finish_pgn("1/2-1/2", draw_reason.lower())
                    except (OSError, ValueError) as exc:
                        reason = f"Draw claim failed: {exc}"
                    else:
                        game_over_reason = reason

        with frame_lock:
            frame_state["message"] = reason

    back_button = tk.Button(
        control_panel,
        text="Back",
        command=lambda: navigate_history(-1),
    )
    back_button.pack(side="left", padx=3, pady=4)
    forward_button = tk.Button(
        control_panel,
        text="Forward",
        command=lambda: navigate_history(1),
    )
    forward_button.pack(side="left", padx=3, pady=4)
    undo_button = tk.Button(
        control_panel,
        text="Undo last detected move",
        command=undo_move_from_ui,
    )
    undo_button.pack(side="left", padx=3, pady=4)
    resign_button = tk.Button(
        control_panel,
        text="Resign",
        command=resign_game_from_ui,
    )
    resign_button.pack(side="left", padx=3, pady=4)
    draw_button = tk.Button(
        control_panel,
        text="Claim draw",
        command=claim_draw_from_ui,
    )
    draw_button.pack(side="left", padx=3, pady=4)

    def stockfish_worker():
        try:
            engine = chess.engine.SimpleEngine.popen_uci(
                str(stockfish_path),
                timeout=5.0,
            )
        except (OSError, chess.engine.EngineError) as exc:
            with evaluation_lock:
                evaluation_state["display"] = "Unavailable"
                evaluation_state["error"] = str(exc)
            return

        try:
            while not stop_event.is_set():
                if not evaluation_requested.wait(0.1):
                    continue
                if stop_event.is_set():
                    break
                evaluation_requested.clear()
                with evaluation_request_lock:
                    position = chess.Board(latest_fen)

                if position.is_checkmate():
                    score = 1000 if position.turn == chess.BLACK else -1000
                    mate = 0
                elif position.is_game_over():
                    score = 0
                    mate = None
                else:
                    info = engine.analyse(
                        position,
                        chess.engine.Limit(time=STOCKFISH_ANALYSIS_TIME),
                    )
                    white_score = info["score"].pov(chess.WHITE)
                    score = white_score.score(mate_score=1000)
                    mate = white_score.mate()

                if mate is None:
                    display = f"{score / 100:+.1f}"
                else:
                    display = f"{'+' if score > 0 else '-'}M{abs(mate)}"
                with evaluation_lock:
                    evaluation_state["value"] = score
                    evaluation_state["display"] = display
                    evaluation_state["error"] = None
        except (OSError, chess.engine.EngineError) as exc:
            with evaluation_lock:
                evaluation_state["display"] = "Engine error"
                evaluation_state["error"] = str(exc)
        finally:
            try:
                engine.quit()
            except chess.engine.EngineError as exc:
                with evaluation_lock:
                    evaluation_state["display"] = "Engine error"
                    evaluation_state["error"] = str(exc)

    def capture_frames():
        while not stop_event.is_set():
            if not cap.isOpened():
                open_error = None
                try:
                    opened = cap.open(url, cv2.CAP_FFMPEG)
                    if opened:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except cv2.error as exc:
                    opened = False
                    detail = str(exc).splitlines()
                    open_error = (
                        f"OpenCV could not open DroidCam: {detail[0]}"
                        if detail
                        else "OpenCV could not open DroidCam"
                    )

                if not opened:
                    with frame_lock:
                        frame_state["error"] = open_error or "DroidCam feed unavailable"
                    if stop_event.wait(0.5):
                        break
                    continue

            try:
                ret, frame = cap.read()
            except cv2.error as exc:
                ret, frame = False, None
                detail = str(exc).splitlines()
                with frame_lock:
                    frame_state["error"] = (
                        f"OpenCV could not read DroidCam: {detail[0]}"
                        if detail
                        else "OpenCV could not read DroidCam"
                    )

            if not ret:
                with frame_lock:
                    if frame_state["error"] is None:
                        frame_state["error"] = "DroidCam feed unavailable"
                cap.release()
                if stop_event.wait(0.5):
                    break
                continue

            with frame_lock:
                frame_state["frame"] = frame
                frame_state["sequence"] += 1
                frame_state["received_at"] = time.monotonic()
                frame_state["error"] = None

    def process_frames():
        last_sequence = 0
        calibration_version = -1
        reference = None
        baseline_candidate = None
        baseline_stable_count = 0
        candidate_frame = None
        candidate_stable_count = 0
        anchor_gray = None
        board_points = None

        while not stop_event.is_set():
            with board_lock:
                game_over = board.is_game_over() or game_over_reason is not None
            if game_over:
                stop_event.wait(0.2)
                continue

            with frame_lock:
                frame = frame_state["frame"]
                sequence = frame_state["sequence"]
                homography = frame_state["homography"]
                calibration_frame = frame_state["calibration_frame"]
                calibration_points = list(frame_state["calibration_points"])
                current_version = frame_state["calibration_version"]
                if (
                    frame is None
                    or homography is None
                    or not should_analyze_frame(sequence, last_sequence)
                ):
                    frame = None
                else:
                    frame = frame.copy()
                    if calibration_frame is not None:
                        calibration_frame = calibration_frame.copy()

            if frame is None:
                stop_event.wait(0.02)
                continue

            last_sequence = sequence
            if current_version != calibration_version:
                calibration_version = current_version
                reference = None
                baseline_candidate = None
                baseline_stable_count = 0
                candidate_frame = None
                candidate_stable_count = 0
                if calibration_frame is None:
                    anchor_gray = None
                    board_points = None
                else:
                    anchor_gray = cv2.cvtColor(calibration_frame, cv2.COLOR_BGR2GRAY)
                    board_points = np.asarray(calibration_points, dtype=np.float32)

            if anchor_gray is None or board_points is None:
                continue

            current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            stabilization = estimate_frame_stabilization(
                anchor_gray,
                current_gray,
                board_points,
            )
            if stabilization is None:
                candidate_frame = None
                candidate_stable_count = 0
                with frame_lock:
                    frame_state["message"] = "Board tracking lost. Steady the phone and recalibrate."
                continue

            with frame_lock:
                if frame_state["message"].startswith("Board tracking lost."):
                    frame_state["message"] = "Board tracking restored."

            warped = cv2.warpPerspective(
                frame,
                homography @ stabilization,
                (CAMERA_VIEW_SIZE, CAMERA_VIEW_SIZE),
            )

            if reference is None:
                baseline_stable_count = update_stable_sample_count(
                    baseline_candidate,
                    warped,
                    baseline_stable_count,
                )
                baseline_candidate = warped

                if baseline_stable_count >= MIN_STABLE_FRAME_SAMPLES:
                    reference = warped.copy()
                    with frame_lock:
                        with board_lock:
                            side_to_move = side_to_move_name(board)
                        frame_state["message"] = (
                            f"Baseline captured. {side_to_move} to move."
                        )
                continue

            if candidate_frame is None:
                candidate_frame = warped
                candidate_stable_count = 1
                continue

            candidate_stable_count = update_stable_sample_count(
                candidate_frame,
                warped,
                candidate_stable_count,
            )
            candidate_frame = warped

            if candidate_stable_count < MIN_STABLE_FRAME_SAMPLES:
                continue

            changed_indices = find_changed_squares(reference, candidate_frame)
            if not should_attempt_move_detection(
                candidate_stable_count,
                len(changed_indices),
            ):
                continue

            if (
                len(changed_indices) < 2
                or len(changed_indices) > MAX_DETECTED_CHANGED_SQUARES
            ):
                if candidate_stable_count < REQUIRED_STABLE_FRAME_SAMPLES:
                    continue
                candidate_frame = None
                candidate_stable_count = 0
                continue

            square_scores = get_square_change_scores(reference, candidate_frame)
            with board_lock:
                was_viewing_latest = view_ply["value"] == len(board.move_stack)
            move = process_move(
                changed_indices,
                square_scores,
                last_move_changed_squares,
            )

            if move is None and candidate_stable_count < REQUIRED_STABLE_FRAME_SAMPLES:
                continue

            if move:
                reference = candidate_frame.copy()
                with board_lock:
                    position = board.copy(stack=False)
                    if was_viewing_latest:
                        view_ply["value"] = len(board.move_stack)
                outcome = position.outcome()
                if outcome:
                    message = outcome_message(
                        outcome,
                        white_player_name,
                        black_player_name,
                    )
                else:
                    message = (
                        f"Recorded {move} in the PGN. "
                        f"{side_to_move_name(position)} to move."
                    )
                request_evaluation(position)
            else:
                with board_lock:
                    completed_reason = game_over_reason
                square_names = format_changed_squares(changed_indices)
                square_scores = get_square_change_scores(
                    reference,
                    candidate_frame,
                )
                score_details = format_changed_square_scores(
                    changed_indices,
                    square_scores,
                )
                with board_lock:
                    side_to_move = side_to_move_name(board)
                if completed_reason:
                    message = completed_reason
                else:
                    message = (
                        f"{side_to_move} to move. Move rejected: "
                        f"{len(changed_indices)} changed squares "
                        f"({square_names}) stayed stable for {candidate_stable_count} frames; "
                        f"no legal move matched (scores: {score_details})."
                    )
            with frame_lock:
                frame_state["message"] = message
            candidate_frame = None
            candidate_stable_count = 0

    def calibrate_board(event):
        with frame_lock:
            frame = frame_state["frame"]
            if frame is None or frame_state["homography"] is not None:
                return

            if frame_state["calibration_frame"] is None:
                frame_state["calibration_frame"] = frame.copy()
            frame = frame_state["calibration_frame"]
            display_x = event.x
            display_y = event.y
            frame_point = map_camera_view_to_frame(display_x, display_y, frame.shape)
            if frame_point is None:
                frame_state["message"] = "Click inside the camera image, not the black bars."
                return
            frame_state["calibration_points"].append(
                frame_point
            )
            point_count = len(frame_state["calibration_points"])

            if point_count == 4:
                source = np.asarray(frame_state["calibration_points"], dtype=np.float32)
                if not cv2.isContourConvex(source.reshape((-1, 1, 2))) or cv2.contourArea(source) < 10000:
                    frame_state["calibration_points"].clear()
                    frame_state["message"] = "Corners must go clockwise around the full playable board. Click all four again."
                    return

                last = 599.0
                destination = np.asarray(
                    [[0, 0], [last, 0], [last, last], [0, last]],
                    dtype=np.float32,
                )
                frame_state["homography"] = cv2.getPerspectiveTransform(source, destination)
                frame_state["calibration_version"] += 1
                frame_state["message"] = "Board calibrated. Keep the pieces still while the baseline is captured."
            else:
                frame_state["message"] = f"Corner {point_count}/4 set. Continue clockwise."

    def reset_calibration(event=None):
        with frame_lock:
            frame_state["calibration_points"].clear()
            frame_state["calibration_frame"] = None
            frame_state["homography"] = None
            frame_state["calibration_version"] += 1
            frame_state["message"] = "Calibration reset. Click the playable corners clockwise from top-left."

    camera_label.bind("<Button-1>", calibrate_board)
    camera_label.bind("<Button-3>", reset_calibration)

    def update_camera():
        with frame_lock:
            frame = frame_state["frame"]
            received_at = frame_state["received_at"]
            error = frame_state["error"]
            message = frame_state["message"]
            homography = frame_state["homography"]
            calibration_frame = frame_state["calibration_frame"]
            points = (
                list(frame_state["calibration_points"])
                if homography is None
                else []
            )
            if calibration_frame is not None and homography is None:
                frame = calibration_frame.copy()
            elif frame is not None:
                frame = frame.copy()

        with evaluation_lock:
            engine_error = evaluation_state["error"]
        if engine_error:
            message = f"{message} | Stockfish error: {engine_error}"
        camera_status.configure(text=message)
        if frame is None or time.monotonic() - received_at > 2.0:
            camera_label.configure(image="", text=error or "DroidCam feed stalled")
        else:
            view = fit_camera_frame(frame)
            frame_height, frame_width = frame.shape[:2]
            view_width, view_height, offset_x, offset_y = camera_view_geometry(
                frame.shape
            )
            display_points = []
            for index, (x, y) in enumerate(points):
                point = (
                    offset_x + int(x * view_width / frame_width),
                    offset_y + int(y * view_height / frame_height),
                )
                display_points.append(point)
                cv2.circle(view, point, 7, (0, 0, 255), -1)
                cv2.putText(
                    view,
                    ("TL", "TR", "BR", "BL")[index],
                    (point[0] + 8, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )
                if index:
                    cv2.line(view, display_points[index - 1], point, (0, 0, 255), 2)
            if len(points) == 4:
                cv2.line(view, display_points[-1], display_points[0], (0, 0, 255), 2)
            view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(view)
            imgtk = ImageTk.PhotoImage(image=img)
            camera_label.imgtk = imgtk
            camera_label.configure(image=imgtk, text="")
        camera_label.after(33, update_camera)

    def draw_board():
        screen.fill((24, 24, 24))
        colors = [pygame.Color("white"), pygame.Color("gray")]
        for row in range(8):
            for col in range(8):
                color = colors[(row + col) % 2]
                pygame.draw.rect(screen, color, pygame.Rect(col * 75, row * 75, 75, 75))

        with board_lock:
            board_snapshot = board.copy(stack=True)
            move_count = len(board.move_stack)
            viewed_ply = max(0, min(move_count, view_ply["value"]))
            view_ply["value"] = viewed_ply
            while len(board_snapshot.move_stack) > viewed_ply:
                board_snapshot.pop()
            terminal_reason = game_over_reason if viewed_ply == move_count else None

        for square in chess.SQUARES:
            piece = board_snapshot.piece_at(square)
            if piece:
                piece_symbol = piece.symbol()
                if piece_symbol in piece_images:
                    row, col = divmod(square, 8)
                    screen.blit(piece_images[piece_symbol], (col * 75, (7 - row) * 75))

        if terminal_reason:
            overlay = pygame.Surface((600, 112), pygame.SRCALPHA)
            overlay.fill((18, 20, 25, 225))
            screen.blit(overlay, (0, 244))
            title = checkmate_title_font.render(
                "GAME OVER",
                True,
                pygame.Color(255, 210, 80),
            )
            winner = checkmate_winner_font.render(
                terminal_reason,
                True,
                pygame.Color("white"),
            )
            screen.blit(title, title.get_rect(center=(300, 280)))
            screen.blit(winner, winner.get_rect(center=(300, 326)))

        with evaluation_lock:
            evaluation = dict(evaluation_state)
        bar_x = 638
        bar_y = 32
        bar_width = 34
        bar_height = 520
        score = max(-600, min(600, evaluation["value"]))
        white_height = round(bar_height * (0.5 + score / 1200))
        pygame.draw.rect(
            screen,
            pygame.Color(80, 80, 80),
            pygame.Rect(bar_x - 2, bar_y - 2, bar_width + 4, bar_height + 4),
        )
        pygame.draw.rect(
            screen,
            pygame.Color("white"),
            pygame.Rect(bar_x, bar_y, bar_width, white_height),
        )
        pygame.draw.rect(
            screen,
            pygame.Color("black"),
            pygame.Rect(
                bar_x,
                bar_y + white_height,
                bar_width,
                bar_height - white_height,
            ),
        )
        title = evaluation_title_font.render("STOCKFISH", True, pygame.Color("white"))
        score_text = evaluation_font.render(
            evaluation["display"],
            True,
            pygame.Color("white"),
        )
        screen.blit(title, title.get_rect(center=(650, 10)))
        screen.blit(score_text, score_text.get_rect(center=(650, 574)))

        board_surface = pygame.image.tostring(screen, "RGB")
        img = Image.frombytes("RGB", (700, 600), board_surface)
        imgtk = ImageTk.PhotoImage(img)
        pygame_label.imgtk = imgtk
        pygame_label.configure(image=imgtk)
        new_window.after(100, draw_board)

    pygame_label = tk.Label(pygame_frame)
    pygame_label.pack()

    load_all_pieces()  # Load PNG chess pieces
    evaluation_thread = threading.Thread(target=stockfish_worker, daemon=True)
    capture_thread = threading.Thread(target=capture_frames, daemon=True)
    processing_thread = threading.Thread(target=process_frames, daemon=True)
    evaluation_thread.start()
    capture_thread.start()
    processing_thread.start()
    update_camera()
    draw_board()

    def close_app():
        stop_event.set()
        evaluation_requested.set()
        cap.release()
        capture_thread.join(timeout=1.0)
        processing_thread.join(timeout=1.0)
        evaluation_thread.join(timeout=2.0)
        new_window.destroy()

    tk.Button(new_window, text="Exit", command=close_app, fg="white", bg="red").pack()
    new_window.protocol("WM_DELETE_WINDOW", close_app)

    new_window.mainloop()


def main():
    global root, entry_white, entry_black

    root = tk.Tk()
    root.title("Chess Board Analysis")
    root.geometry("500x500")
    root.configure(bg="white")

    tk.Label(root, text="Welcome to Chess Board Analysis", bg="white", fg="black").pack()

    tk.Label(root, text="Enter White Player Name:", bg="white", fg="black").pack()
    entry_white = tk.Entry(root)
    entry_white.pack()

    tk.Label(root, text="Enter Black Player Name:", bg="white", fg="black").pack()
    entry_black = tk.Entry(root)
    entry_black.pack()

    tk.Button(root, text="Submit", bg="white", fg="black", command=save_pgn_and_open_new_window).pack()

    root.mainloop()


if __name__ == "__main__":
    main()
