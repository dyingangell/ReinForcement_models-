import pygame
import random
import numpy as np
from enum import Enum
from collections import namedtuple

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

Point = namedtuple('Point', 'x, y')

# Константы
BLOCK_SIZE = 20
SPEED = 20
SNAKE_NUM = 1000
class Snake:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.reset()

    def reset(self):
        x = self.w/2
        y = self.h/2

        self.head = Point(x, y)
        self.body = [self.head,
                     Point(self.head.x - BLOCK_SIZE, self.head.y),
                     Point(self.head.x - (2 * BLOCK_SIZE), self.head.y)]
        self.direction = Direction.RIGHT
        self.score = 0
        self.food = None
        self.frame_iteration = 0
        self.alive = True
        self._place_food()

    def _place_food(self):
        x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.body:
            self._place_food()

    def move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]
        else:
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]

        self.direction = new_dir

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT: x += BLOCK_SIZE
        elif self.direction == Direction.LEFT: x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN: y += BLOCK_SIZE
        elif self.direction == Direction.UP: y -= BLOCK_SIZE

        self.head = Point(x, y)
class SnakeGameAI:
    def __init__(self, w=640, h=640, num_snakes=1):
        self.w = w
        self.h = h
        self.num_snakes = num_snakes
        self.display = pygame.display.set_mode((self.w, self.h))

        pygame.display.set_caption('Multi-Snake AI Training')
        self.clock = pygame.time.Clock()

        self.snakes = [Snake(self.w, self.h) for _ in range(self.num_snakes)]

    def reset_snake(self, snake_idx):
        self.snakes[snake_idx].reset()
    def is_collision(self, snake, pt=None):
        if pt is None:
            pt = snake.head
        # Границы
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        # Свой хвост
        if pt in snake.body[1:]:
            return True
        return False

    def play_step(self, actions):
        """
        actions: список действий для каждой живой змеи
        """
        results = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        for i, snake in enumerate(self.snakes):
            if not snake.alive:
                results.append((0, True, snake.score))
                continue

            snake.frame_iteration += 1

            snake.move(actions[i])
            snake.body.insert(0, snake.head)

            # 2. Проверяем состояние
            reward = 0
            game_over = False

            if self.is_collision(snake) or snake.frame_iteration > 100 * len(snake.body):
                game_over = True
                reward = -10
                snake.alive = False

            # Еда
            elif snake.head == snake.food:
                snake.score += 1
                reward = 10
                snake._place_food()
            else:
                snake.body.pop()

            results.append((reward, game_over, snake.score))

        self._update_ui()
        self.clock.tick(SPEED)

        return results

    def _update_ui(self):
        self.display.fill((0, 0, 0))
        for snake in self.snakes:
            if not snake.alive: continue

            for pt in snake.body:
                pygame.draw.rect(self.display, (0, 200, 0), pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))

            pygame.draw.rect(self.display, (200, 0, 0), pygame.Rect(snake.food.x, snake.food.y, BLOCK_SIZE, BLOCK_SIZE))

        pygame.display.flip()