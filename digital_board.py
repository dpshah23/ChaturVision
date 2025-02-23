import os
import chess
import chess.pgn
import pygame
import tkinter as tk
from tkinter import filedialog
from stockfish import Stockfish

class DigitalBoard:
    def __init__(self, screen):
        self.screen = screen
        self.board = chess.Board()
        self.square_size = 75
        self.piece_images = {}
        self.load_images()
        self.stockfish = Stockfish("./stockfish/stockfish-windows-x86-64-avx2.exe")  # Update path
        self.evaluation = {'type': 'cp', 'value': 0}
        self.best_move = None
        self.last_move = None
        self.moves = []
        self.move_index = -1
        self.pgn_loaded = False
        self.move_type = ""
    
    def load_images(self):
        piece_mapping = {
            'p': "black-pawn", 'r': "black-rook", 'n': "black-knight",
            'b': "black-bishop", 'q': "black-queen", 'k': "black-king",
            'P': "white-pawn", 'R': "white-rook", 'N': "white-knight",
            'B': "white-bishop", 'Q': "white-queen", 'K': "white-king"
        }
        for symbol, filename in piece_mapping.items():
            image_path = os.path.join("pieces", f"{filename}.png")
            if os.path.exists(image_path):
                image = pygame.image.load(image_path)
                self.piece_images[symbol] = pygame.transform.scale(image, (self.square_size, self.square_size))
    
    def load_pgn(self):
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(filetypes=[("PGN Files", "*.pgn")])
        if file_path:
            with open(file_path) as f:
                game = chess.pgn.read_game(f)
                self.board = game.board()
                self.moves = list(game.mainline_moves())
                self.move_index = -1
                self.pgn_loaded = True
        self.update_stockfish()
    
    def update_stockfish(self):
        self.stockfish.set_fen_position(self.board.fen())
        self.evaluation = self.stockfish.get_evaluation()
        best_move = self.stockfish.get_best_move()
        if best_move:
            self.best_move = (chess.parse_square(best_move[:2]), chess.parse_square(best_move[2:]))
    
    def classify_move(self, move):
        self.stockfish.set_fen_position(self.board.fen())
        eval_before = self.stockfish.get_evaluation()['value']
        self.board.push(move)
        self.stockfish.set_fen_position(self.board.fen())
        eval_after = self.stockfish.get_evaluation()['value']
        self.board.pop()

        eval_diff = eval_before - eval_after
        if eval_diff <= -300:
            return "Brilliant"
        elif eval_diff <= -150:
            return "Great Move"
        elif eval_diff <= -100:
            return "Excellent"
        elif eval_diff <= -50:
            return "Good Move"
        elif eval_diff >= 50 and eval_diff < 100:
            return "Inaccuracy"
        elif eval_diff >= 100 and eval_diff < 200:
            return "Mistake"
        elif eval_diff >= 200:
            return "Blunder"
        else:
            return "Book Move"
    
    def draw_board(self):
        colors = [pygame.Color("white"), pygame.Color("gray")]
        for row in range(8):
            for col in range(8):
                color = colors[(row + col) % 2]
                pygame.draw.rect(self.screen, color, pygame.Rect(col * self.square_size, row * self.square_size, self.square_size, self.square_size))
        
        if self.best_move and self.pgn_loaded:
            start_x = (self.best_move[0] % 8) * self.square_size + 37
            start_y = (7 - self.best_move[0] // 8) * self.square_size + 37
            end_x = (self.best_move[1] % 8) * self.square_size + 37
            end_y = (7 - self.best_move[1] // 8) * self.square_size + 37
            pygame.draw.line(self.screen, pygame.Color("blue"), (start_x, start_y), (end_x, end_y), 5)
            pygame.draw.circle(self.screen, pygame.Color("blue"), (end_x, end_y), 8)
        
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece:
                piece_symbol = piece.symbol()
                if piece_symbol in self.piece_images:
                    row, col = divmod(square, 8)
                    self.screen.blit(self.piece_images[piece_symbol], (col * self.square_size, (7 - row) * self.square_size))
        
        self.draw_eval_bar()
        self.draw_controls()
        self.display_move_type()
    
    def draw_eval_bar(self):
        bar_x = 650
        bar_y = 0
        bar_width = 40
        bar_height = 600
        eval_value = self.evaluation['value'] if self.evaluation['type'] == 'cp' else 1000
        eval_value = max(min(eval_value, 1000), -1000)
        eval_position = (1 - ((eval_value + 1000) / 2000)) * bar_height
        pygame.draw.rect(self.screen, pygame.Color("white"), pygame.Rect(bar_x, bar_y, bar_width, eval_position))
        pygame.draw.rect(self.screen, pygame.Color("black"), pygame.Rect(bar_x, bar_y + eval_position, bar_width, bar_height - eval_position))
    
    def draw_controls(self):
        font = pygame.font.Font(None, 30)
        text = font.render("Press 'U' to upload PGN | Use arrow keys to navigate", True, pygame.Color("white"))
        self.screen.blit(text, (10, 620))
    
    def display_move_type(self):
        font = pygame.font.Font(None, 30)
        text = font.render(f"Move Type: {self.move_type}", True, pygame.Color("yellow"))
        self.screen.blit(text, (500, 10))
    
    def handle_key(self, key):
        if key == pygame.K_u:
            self.load_pgn()
        elif key == pygame.K_LEFT and self.pgn_loaded:
            if self.move_index >= 0:
                self.board.pop()
                self.move_index -= 1
        elif key == pygame.K_RIGHT and self.pgn_loaded:
            if self.move_index < len(self.moves) - 1:
                self.move_index += 1
                move = self.moves[self.move_index]
                self.move_type = self.classify_move(move)
                self.board.push(move)
        self.update_stockfish()

pygame.init()
screen = pygame.display.set_mode((700, 650))
pygame.display.set_caption("Digital Chess Board")
chess_board = DigitalBoard(screen)

running = True
while running:
    screen.fill((0, 0, 0))
    chess_board.draw_board()
    pygame.display.flip()
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            chess_board.handle_key(event.key)
pygame.quit()
