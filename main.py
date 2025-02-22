import tkinter as tk
import chess
import chess.pgn
import uuid
import cv2
import pygame
from PIL import Image, ImageTk
import datetime
import os

cap = None  
board = chess.Board()  
piece_images = {}  # Dictionary to store loaded piece images

# Load all piece images from the "pieces" folder
def load_all_pieces():
    pieces = {
        "P": "white-pawn.png", "N": "white-knight.png", "B": "white-bishop.png",
        "R": "white-rook.png", "Q": "white-queen.png", "K": "white-king.png",
        "p": "black-pawn.png", "n": "black-knight.png", "b": "black-bishop.png",
        "r": "black-rook.png", "q": "black-queen.png", "k": "black-king.png"
    }
    
    for piece, filename in pieces.items():
        path = os.path.join("pieces", filename)  # Load from "pieces" folder
        if os.path.exists(path):
            image = pygame.image.load(path)
            piece_images[piece] = pygame.transform.scale(image, (75, 75))  # Resize for board
        else:
            print(f"Image not found: {path}")

def save_pgn_and_open_new_window():
    global cap

    white_player = entry_white.get()
    black_player = entry_black.get()
    game_id = str(uuid.uuid4())[:8]

    game = chess.pgn.Game()
    game.headers["Event"] = "Chess Board Analysis"
    game.headers["White"] = white_player
    game.headers["Black"] = black_player
    game.headers["GameID"] = game_id
    game.headers["Date"] = str(datetime.date.today())
    
    filename = f"game_{game_id} {white_player} Vs {black_player} on {datetime.date.today()}.pgn"
    with open(filename, "w") as pgn_file:
        pgn_file.write(str(game))

    print(f"PGN file saved as {filename}")

    root.destroy()
    open_fullscreen_window()

def open_fullscreen_window():
    global cap

    new_window = tk.Tk()
    new_window.attributes('-fullscreen', True)
    new_window.title("Chess Board & Camera")

    pygame_frame = tk.Frame(new_window, width=600, height=600, bg="black")
    pygame_frame.pack(side="left", fill="both", expand=True)

    pygame.init()
    screen = pygame.Surface((600, 600))

    camera_label = tk.Label(new_window)
    camera_label.pack(side="right", fill="both", expand=True)

    url = "http://192.168.1.2:8080/video"  # Change this URL if needed
    cap = cv2.VideoCapture(url)

    def update_camera():
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            img = img.resize((600, 600), Image.LANCZOS)
            imgtk = ImageTk.PhotoImage(image=img)
            camera_label.imgtk = imgtk
            camera_label.configure(image=imgtk)
        camera_label.after(10, update_camera)

    def draw_board():
        colors = [pygame.Color("white"), pygame.Color("gray")]
        for row in range(8):
            for col in range(8):
                color = colors[(row + col) % 2]
                pygame.draw.rect(screen, color, pygame.Rect(col * 75, row * 75, 75, 75))

        # Draw pieces on the board
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                piece_symbol = piece.symbol()
                if piece_symbol in piece_images:
                    row, col = divmod(square, 8)
                    screen.blit(piece_images[piece_symbol], (col * 75, (7 - row) * 75))

        board_surface = pygame.image.tostring(screen, "RGB")
        img = Image.frombytes("RGB", (600, 600), board_surface)
        imgtk = ImageTk.PhotoImage(img)
        pygame_label.imgtk = imgtk
        pygame_label.configure(image=imgtk)
        new_window.after(100, draw_board)

    pygame_label = tk.Label(pygame_frame)
    pygame_label.pack()

    load_all_pieces()  # Load PNG chess pieces
    update_camera()
    draw_board()

    def close_app():
        cap.release()
        new_window.destroy()

    tk.Button(new_window, text="Exit", command=close_app, fg="white", bg="red").pack()

    new_window.mainloop()

# Initial Tkinter Window
root = tk.Tk()
root.title("Chess Board Analysis")
root.geometry("500x500")
root.configure(bg='white')

tk.Label(root, text="Welcome to Chess Board Analysis", bg='white', fg='black').pack()

tk.Label(root, text="Enter White Player Name:", bg='white', fg='black').pack()
entry_white = tk.Entry(root)
entry_white.pack()

tk.Label(root, text="Enter Black Player Name:", bg='white', fg='black').pack()
entry_black = tk.Entry(root)
entry_black.pack()

tk.Button(root, text="Submit", bg='white', fg='black', command=save_pgn_and_open_new_window).pack()

root.mainloop()
