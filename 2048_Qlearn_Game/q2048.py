import pygame
import random
import time
import math
pygame.init()
class Tile:
    def __init__(self, value):
        self.BLOCK_SIZE = 100
        self.w = self.BLOCK_SIZE
        self.h = self.BLOCK_SIZE
        self.value = value

    def getvalue(self):
        return self.value

class Game:
    def __init__(self, w=4, h=4):
        pygame.font.init()
        self.display = pygame.display.set_mode((400, 400))
        self.GameMatrix = [[0 for _ in range(w)] for _ in range(h)]
        self.MatrixMask = [[100, 80, 60, 40],
                            [10,  20, 30, 35],
                            [8,   6,  4,  2],
                            [1,   1,  1,  1]]
        self.displayW = w
        self.displayH = h
        self.score = 0
        self.step_score = 0
        self.clock = pygame.time.Clock()
    def spawn_tile(self):
        empty_cells = []
        for r in range(self.displayH):
            for c in range(self.displayW):
                if self.GameMatrix[r][c] == 0:
                    empty_cells.append((r, c))
        if empty_cells:
            r, c = random.choice(empty_cells)
            self.GameMatrix[r][c] = Tile(2)
    def reset(self):
        self.GameMatrix = [[0 for _ in range(self.displayW)] for _ in range(self.displayH)]
        rcol = random.randint(0,self.displayW-1)
        rrow = random.randint(0,self.displayH-1)
        self.GameMatrix[rrow][rcol] = Tile(2)
        self.score = 0
    def play_step(self, action_idx):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        directions = ["LEFT", "RIGHT", "TOP", "BOTTOM"]
        action = directions[action_idx]
        old_matrix = [row[:] for row in self.GameMatrix]
        old_score = self.score

        self.action(action)
        moved = (old_matrix != self.GameMatrix)
        gameover = self.check_game_over()

        if gameover:
            self._update_ui()
            return -100, True, self.score

        if not moved:
            return -5, False, self.score

        # Считаем reward
        merge_reward = math.log2(self.score - old_score + 1) * 10 if self.score > old_score else 0
        empty_cells = sum(row.count(0) for row in self.GameMatrix)
        max_tile = max(t.getvalue() for row in self.GameMatrix for t in row if t != 0)
        corner = self.GameMatrix[0][0]
        corner_bonus = 10 if (corner != 0 and corner.getvalue() == max_tile) else 0
        reward = merge_reward + empty_cells * 2.0 + corner_bonus

        self.spawn_tile()
        #self._update_ui()
        return reward, False, self.score

    def game_over(self, score):
        self.reset()
        return score
    def get_state(self):
        state = []
        for r in range(self.displayH):
            for c in range(self.displayW):
                tile = self.GameMatrix[r][c]
                if tile == 0:
                    state.append(0)
                else:
                    val = tile.getvalue()
                    state.append(int(math.log2(val)))
        return state
    def check_game_over(self):
        for r in range(self.displayH):
            for c in range(self.displayW):
                if self.GameMatrix[r][c] == 0:
                    return False

        for r in range(self.displayH):
            for c in range(self.displayW - 1):
                if self.GameMatrix[r][c].getvalue() == self.GameMatrix[r][c+1].getvalue():
                    return False

        for r in range(self.displayH - 1):
            for c in range(self.displayW):
                if self.GameMatrix[r][c].getvalue() == self.GameMatrix[r+1][c].getvalue():
                    return False

        return True
    def action(self, dir):
        if dir == "LEFT":

            for i in range(self.displayH):
                old_row =  self.GameMatrix[i][:]

                row = [tile for tile in self.GameMatrix[i] if tile != 0]

                for j in range(len(row) - 1):
                    if row[j] != 0 and row[j+1] != 0:
                        if row[j].getvalue() == row[j+1].getvalue():
                            row[j] = Tile(row[j].getvalue() * 2)
                            self.score += row[j].getvalue()
                            row[j+1] = 0

                row = [tile for tile in row if tile != 0]

                while len(row) < self.displayW:
                    row.append(0)
                self.GameMatrix[i] = row

        elif dir == "RIGHT":
            for i in range(self.displayH):
                old_row =  self.GameMatrix[i][:]
                row = [tile for tile in self.GameMatrix[i] if tile != 0]

                for j in range(len(row) -1, 0, -1):
                    if row[j] != 0 and row[j-1] != 0:
                        if row[j].getvalue() == row[j-1].getvalue():
                            row[j] = Tile(row[j].getvalue() * 2)
                            self.score += row[j].getvalue()
                            row[j-1] = 0

                row = [tile for tile in row if tile != 0]

                while len(row) < self.displayW:
                    row.insert(0, 0)
                self.GameMatrix[i] = row

        elif dir == "BOTTOM":
            for i in range(self.displayW):
                column = []
                old_column = []
                for x in range(self.displayH):
                    tile = self.GameMatrix[x][i]
                    old_column.append(tile)
                    if tile != 0:
                        column.append(tile)
                # 2. Сливаем одинаковые плитки
                for j in range(len(column)-1, 0, -1):
                    if column[j] != 0 and column[j-1] != 0:
                        if column[j].getvalue() == column[j-1].getvalue():
                            column[j] = Tile(column[j].getvalue() * 2)
                            self.score += column[j].getvalue()
                            column[j-1] = 0

                # 3. Убираем нули после слияния
                column = [tile for tile in column if tile != 0]

                # 4. Заполняем столбец обратно в матрицу
                for x in range(self.displayH):
                    if x < len(column):
                        self.GameMatrix[self.displayH - 1 - x][i] = column[len(column) - 1 - x]
                    else:
                        self.GameMatrix[self.displayH - 1 - x][i] = 0
        elif dir == "TOP":
            for i in range(self.displayW):
                # 1. Собираем все плитки из столбца в список
                column = []
                old_column = []
                for x in range(self.displayH):
                    tile = self.GameMatrix[x][i]
                    old_column.append(tile)
                    if tile != 0:
                        column.append(tile)

                # 2. Сливаем одинаковые плитки
                for j in range(len(column) - 1):
                    if column[j] != 0 and column[j+1] != 0:
                        if column[j].getvalue() == column[j+1].getvalue():
                            column[j] = Tile(column[j].getvalue() * 2)
                            self.score += column[j].getvalue()
                            column[j+1] = 0

                # 3. Убираем нули после слияния
                column = [tile for tile in column if tile != 0]

                # 4. Заполняем столбец обратно в матрицу
                for x in range(self.displayH):
                    if x < len(column):
                        self.GameMatrix[x][i] = column[x]
                    else:
                        self.GameMatrix[x][i] = 0
                if old_column != column:
                        moved = True
    def _update_ui(self):
        self.display.fill((187, 173, 160))
        for row in range(self.displayH):
                for col in range(self.displayW):
                    x = col * 100
                    y = row * 100

                    pygame.draw.rect(self.display, (205, 193, 180), (x + 5, y + 5, 90, 90))

                    tile = self.GameMatrix[row][col]
                    if tile != 0:
                        # Рисуем фон плитки
                        pygame.draw.rect(self.display, (238, 228, 218), (x + 5, y + 5, 90, 90))

                        # Рендерим текст (значение плитки)
                        font = pygame.font.SysFont('Arial', 40, bold=True)
                        text = font.render(str(tile.getvalue()), True, (119, 110, 101))

                        # Центрируем текст внутри квадрата
                        text_rect = text.get_rect(center=(x + 50, y + 50))
                        self.display.blit(text, text_rect)
        font_score = pygame.font.SysFont('Arial', 25, bold=True)
        score_text = font_score.render(f"Score: {self.score}", True, (255, 255, 255))
        self.display.blit(score_text, (10, 10))
        pygame.display.update()
        #self.clock.tick(3)


