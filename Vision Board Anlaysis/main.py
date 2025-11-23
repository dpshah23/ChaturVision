import tkinter as tk
import chess
import chess.pgn
import uuid
import cv2
import pygame
from PIL import Image, ImageTk
import datetime
import os
import numpy as np

cap = None  
board = chess.Board()  
piece_images = {} 
prev_frame = None

def process_move(changes, squares):
  
    global board

    detected_squares = []

    for cnt in changes:
        x, y, w, h = cv2.boundingRect(cnt)  
        
        for square, (sq_x, sq_y) in squares.items():
            if abs(sq_x - x) < 20 and abs(sq_y - y) < 20:  
                detected_squares.append(chess.square(square[0], square[1]))

    if len(detected_squares) == 2:  
        start_square, end_square = detected_squares

        move = chess.Move.from_uci(f"{chess.square_name(start_square)}{chess.square_name(end_square)}")

        if move in board.legal_moves:
            board.push(move)
            update_pgn(move.uci())  
            update_digital_board()
            return move.uci()
        else:
            print("Invalid move detected.")
            return None

    return None


def detect_board(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)

    contours,_=cv2.findContours(edges,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4:  
            return approx
        
    return None

def detect_changes(frame):
    global prev_frame
    if prev_frame is None:
        prev_frame = frame.copy()
        return None
    
    diff = cv2.absdiff(prev_frame, frame)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    prev_frame = frame.copy()
    return contours

def get_square_coordinates(board_transform, size=600):
    square_size = size // 8
    squares = {}
    for row in range(8):
        for col in range(8):
            x, y = col * square_size, row * square_size
            coord = np.array([[x, y]], dtype='float32')
            transformed_coord = cv2.perspectiveTransform(coord[None, :, :], board_transform)[0][0]
            squares[(col, 7 - row)] = transformed_coord
    return squares

def get_board_transform(corners, size=600):
    pts1 = np.float32(corners)
    pts2 = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    return cv2.getPerspectiveTransform(pts1, pts2)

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

def update_pgn(move):
    global board
    global filename
    white_player="blank"
    black_player="blank"
    game_id="blank"

    if os.path.exists(filename):
        with open(filename, "r") as pgn_file:
            game = chess.pgn.read_game(pgn_file)
    else:
        game = chess.pgn.Game()
        game.headers["Event"] = "Chess Board Analysis"
        game.headers["White"] = white_player
        game.headers["Black"] = black_player
        game.headers["GameID"] = game_id
        game.headers["Date"] = str(datetime.date.today())


    node = game.end()
    node = node.add_variation(chess.Move.from_uci(move))

    with open(filename, "w") as pgn_file:
        pgn_file.write(str(game))

    print(f"PGN updated with move: {move}")

def save_pgn_and_open_new_window():
    global cap
    global filename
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


def update_digital_board():
    screen.fill((0, 0, 0))
    colors = [pygame.Color("white"), pygame.Color("gray")]
    for row in range(8):
        for col in range(8):
            color = colors[(row + col) % 2]
            pygame.draw.rect(screen, color, pygame.Rect(col * 75, row * 75, 75, 75))
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            piece_symbol = piece.symbol()
            if piece_symbol in piece_images:
                row, col = divmod(square, 8)
                screen.blit(piece_images[piece_symbol], (col * 75, (7 - row) * 75))
    pygame.display.flip()

def open_fullscreen_window():
    global cap,screen

    new_window = tk.Tk()
    new_window.attributes('-fullscreen', True)
    new_window.title("Chess Board & Camera")

    pygame_frame = tk.Frame(new_window, width=600, height=600, bg="black")
    pygame_frame.pack(side="left", fill="both", expand=True)

    pygame.init()
    screen = pygame.Surface((600, 600))

    camera_label = tk.Label(new_window)
    camera_label.pack(side="right", fill="both", expand=True)

    url = "http://192.168.1.3:8080/video"  # Change this URL if needed
    cap = cv2.VideoCapture(url)

    def update_camera():
        ret, frame = cap.read()
        if ret:
            board_contour = detect_board(frame)

            if board_contour is not None:
                board_transform = get_board_transform(board_contour)
                squares = get_square_coordinates(board_transform)
                print("Board Squares Coordinates:", squares)

                changes = detect_changes(frame)
                if changes:
                    print("Detected Movement at:", changes)
                    move = process_move(changes, squares)
                    if move:
                        board.push(chess.Move.from_uci(move))
                        update_pgn(move)
                        update_digital_board()
    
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
