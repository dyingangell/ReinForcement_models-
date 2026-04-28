import torch
import random
import numpy as np
from collections import deque
from q2048 import Game
from q2048Model import Linear_QNet, QTrainer # Импортируем нейросеть
from snakeGrafic import plot
MAX_MEMORY = 200_000
BATCH_SIZE = 2000
LR = 0.0005

class Agent:
    def __init__(self, load_model=True):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = 0.95
        self.memory = deque(maxlen=MAX_MEMORY)

        self.model = Linear_QNet(16, 512, 4)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
        self.load_model = load_model
        if self.load_model:
            found = self.model.load()
            if found:
                self.model.train()
                self.n_games = 100000000


    def get_state(self, game):
        """Вычисляет 16 параметров состояния"""
        state = game.get_state()
        return np.array(state, dtype=int) / 11.0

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
        # Установи минимальный порог случайности (например, 5%)
        # Даже если модель супер-умная, 1 раз из 20 она должна сделать случайный ход
        self.epsilon = max(0.05, 1.0 - self.n_games / 2000)

        final_move = [0, 0, 0,0]
        if random.random() < self.epsilon:
            move = random.randint(0, 3)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1
        return final_move


def train():
    total_score = 0
    record = 0
    agent = Agent(load_model=False)
    game = Game()
    game.reset()
    plot_mean_scores = []
    games_played = 0
    while True:
        # 1. Получаем текущее состояние
        state_old = agent.get_state(game)

        # 2. Получаем вектор действия [1, 0, 0, 0]
        final_move = agent.get_action(state_old)

        # 3. Превращаем вектор в индекс (0, 1, 2 или 3) для play_step
        action_idx = np.argmax(final_move)

        # 4. Делаем ход
        reward, done, score = game.play_step(action_idx)

        # 5. Получаем новое состояние
        state_new = agent.get_state(game)

        # 6. Обучаем короткую память
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # 7. Запоминаем
        agent.remember(state_old, final_move, reward, state_new, done)
        if done:
            score = game.score
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()
            games_played += 1
            total_score += score
            if games_played % 5 == 0:
                print(f"игры сыграно {games_played}, mean: {total_score / games_played}")
            if score > record:
                record = score
                print(f"new record! - {record}")
                agent.model.save()
def test():

    agent = Agent(load_model=False)
    agent.model.eval()

    game = Game()
    test_games = 10
    total_score = 0
    games_played = 0
    for i in range(test_games):
        game.reset()
        done = False
        print(f"--- Тестовая игра №{i+1} ---")
        stuck_counter = 0
        prev_matrix = None
        while not done:
            state = agent.get_state(game)
            state_tensor = torch.tensor(state, dtype=torch.float)

            with torch.no_grad():
                prediction = agent.model(state_tensor)
                actions_by_priority = torch.argsort(prediction, descending=True).squeeze().tolist()

            move_made = False
            for action_idx in actions_by_priority:
                old_matrix = [row[:] for row in game.GameMatrix]
                reward, done, score = game.play_step(action_idx)

                if old_matrix != game.GameMatrix:
                    move_made = True
                    stuck_counter = 0
                    break

            if not move_made:
                stuck_counter += 1
                if stuck_counter > 5:
                    print("полностью застрял")
                    done = True

        print(f"Результат игры {i+1}: {score} ")

        total_score += score

    print(f"\nСредний результат за {test_games} игр: {total_score / test_games}")

if __name__ == '__main__':
    #train()
    test()
