import tkinter as tk
from tkinter import messagebox
import chess
import chess.engine

# Set up Stockfish path
STOCKFISH_PATH = r"e:\stockfish\stockfish-windows-x86-64-avx2.exe"

# Initialize Stockfish engine
engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

# Initialize board
board = chess.Board()

# Tkinter window
root = tk.Tk()
root.title("Chess with Stockfish")

# Canvas for board
canvas = tk.Canvas(root, width=400, height=400)
canvas.pack()

# Move evaluation label
eval_label = tk.Label(root, text="Your move will be evaluated!", font=("Arial", 14))
eval_label.pack()

# Track user selection
selected_square = None

# Load piece symbols
piece_unicode = {
    "r": "♜", "n": "♞", "b": "♝", "q": "♛", "k": "♚", "p": "♟",
    "R": "♖", "N": "♘", "B": "♗", "Q": "♕", "K": "♔", "P": "♙"
}

def draw_board():
    """ Draws the chess board and pieces """
    canvas.delete("all")

    # Draw squares
    for row in range(8):
        for col in range(8):
            color = "#DDB88C" if (row + col) % 2 == 0 else "#A66D4F"
            x1, y1 = col * 50, row * 50
            x2, y2 = x1 + 50, y1 + 50
            canvas.create_rectangle(x1, y1, x2, y2, fill=color)

    # Draw pieces
    for square, piece in board.piece_map().items():
        row, col = divmod(square, 8)
        x, y = col * 50 + 25, (7 - row) * 50 + 25  # Flip row for Tkinter coordinates
        if piece.symbol() in piece_unicode:
            canvas.create_text(x, y, text=piece_unicode[piece.symbol()], font=("Arial", 24))

def evaluate_move(move):
    """ Evaluates the user's move using Stockfish """
    board.push(move)

    # Get best move from Stockfish
    info = engine.analyse(board, chess.engine.Limit(depth=15))
    best_move = info["pv"][0]  # Principal variation (best move)
    score = info["score"].relative.score() if info["score"].relative else 0  # Score in centipawns

    board.pop()  # Undo move

    # Compare user's move with best move
    if move == best_move:
        return "Brilliant Move! 🎯", "green"
    elif score > 50:
        return "Good Move! 👍", "blue"
    elif score < -100:
        return "Blunder! 😨", "red"
    return "Best Move! 🔥", "black"

def on_click(event):
    """ Handles piece movement and evaluation """
    global selected_square

    col = event.x // 50
    row = event.y // 50
    square = chess.square(col, 7 - row)  # Convert to chess board format

    if selected_square is None:
        if board.piece_at(square):  # Select a piece
            selected_square = square
    else:
        move = chess.Move(selected_square, square)
        if move in board.legal_moves:
            message, color = evaluate_move(move)
            eval_label.config(text=message, fg=color)  # Update evaluation display
            board.push(move)
            draw_board()
            selected_square = None
            root.after(500, stockfish_move)  # Let Stockfish move
        else:
            selected_square = None  # Reset selection

def stockfish_move():
    """ Stockfish makes its move """
    if not board.is_game_over():
        result = engine.play(board, chess.engine.Limit(time=1))
        board.push(result.move)
        draw_board()

    if board.is_game_over():
        messagebox.showinfo("Game Over", f"Result: {board.result()}")

# Bind click event
canvas.bind("<Button-1>", on_click)

# Draw initial board
draw_board()

# Start Tkinter loop
root.mainloop()

# Close Stockfish engine
engine.quit()
