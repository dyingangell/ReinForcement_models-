import torch
import random
import numpy as np
from collections import deque
from snake import SnakeGameAI, Direction, Point # Импортируем твою игру
from AiSnake import Linear_QNet, QTrainer # Импортируем нейросеть
from snakeGrafic import plot
MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.0001

class Agent:
    def __init__(self, load_model=True):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.9
        self.memory = deque(maxlen=MAX_MEMORY)

        self.model = Linear_QNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
        self.load_model = load_model
        if self.load_model:
            found = self.model.load()
            if found:
                self.model.train()
                self.n_games = 350
                # self.n_games = 80

    def get_state(self, game, snake):
        """Вычисляет 11 параметров состояния для конкретной змеи"""
        head = snake.head

        # Точки вокруг головы для проверки опасностей (шаг 20)
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)

        dir_l = snake.direction == Direction.LEFT
        dir_r = snake.direction == Direction.RIGHT
        dir_u = snake.direction == Direction.UP
        dir_d = snake.direction == Direction.DOWN

        state = [
            (dir_r and game.is_collision(snake, point_r)) or
            (dir_l and game.is_collision(snake, point_l)) or
            (dir_u and game.is_collision(snake, point_u)) or
            (dir_d and game.is_collision(snake, point_d)),

            (dir_u and game.is_collision(snake, point_r)) or
            (dir_d and game.is_collision(snake, point_l)) or
            (dir_l and game.is_collision(snake, point_u)) or
            (dir_r and game.is_collision(snake, point_d)),

            (dir_d and game.is_collision(snake, point_r)) or
            (dir_u and game.is_collision(snake, point_l)) or
            (dir_r and game.is_collision(snake, point_u)) or
            (dir_l and game.is_collision(snake, point_d)),

            dir_l, dir_r, dir_u, dir_d,

            snake.food.x < snake.head.x,  # Еда левее
            snake.food.x > snake.head.x,  # Еда правее
            snake.food.y < snake.head.y,  # Еда выше (в pygame 0 вверху)
            snake.food.y > snake.head.y   # Еда ниже
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        """Обучение на большой выборке из памяти (Experience Replay)"""
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        """Обучение на каждом конкретном шаге"""
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.epsilon = 0

        final_move = [0, 0, 0]
        if random.randint(0, 1000) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1
        return final_move


def train():
    plot_scores = []
    total_score = 0
    record = 0
    agent = Agent(load_model=True)
    game = SnakeGameAI()
    plot_mean_scores = []

    while True:
        states = [agent.get_state(game, s) for s in game.snakes]

        # Получаем действия для всех
        actions = [agent.get_action(state) for state in states]
        # Делаем общий шаг в игре
        results = game.play_step(actions)

        next_states = [agent.get_state(game,s) for s in game.snakes]
        for i in range(1):

            agent.train_short_memory(states[i], actions[i], results[i][0], next_states[i], results[i][1])

            agent.remember(states[i], actions[i], results[i][0], next_states[i], results[i][1])

            if results[i][1]:
                score = game.snakes[i].score
                game.snakes[i].reset()
                agent.n_games += 1
                agent.train_long_memory()

                if score > record:
                    record = score
                    print(f"snake {i} make a record! - {record}")
                    agent.model.save()

if __name__ == '__main__':
    train()