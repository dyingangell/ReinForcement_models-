import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import numpy as np
class Linear_QNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size,  output_size)

    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x

    def save(self, file_name='model.pth'):
        """
        Вспомогательная функция для сохранения весов модели.
        """
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)
    def load(self, file_name='model.pth'):
        model_folder_path = './model'
        file_name = os.path.join(model_folder_path, file_name)

        if os.path.exists(file_name):
            # Загружаем веса. weights_only=True — стандарт безопасности сейчас
            self.load_state_dict(torch.load(file_name, weights_only=True))

            # Включаем режим обучения для дообучения
            self.train()

            print(f"Модель {file_name} успешно загружена. Режим дообучения включен.")
            return True
        else:
            print(f"Файл {file_name} не найден. Начинаем с нуля.")
            return False


class QTrainer:
    def __init__(self, model, lr, gamma):
        """
        model: Наша нейросеть (Linear_QNet)
        lr: Learning Rate (скорость обучения, например, 0.001)
        gamma: Коэффициент дисконтирования (насколько важны будущие награды, например, 0.9)
        """
        self.lr = lr
        self.gamma = gamma
        self.model = model
        # Оптимизатор Adam — стандартный выбор, он автоматически подстраивает скорость обучения
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        # Функция потерь: Среднеквадратичная ошибка (Mean Squared Error)
        # Мы минимизируем разницу между предсказанным Q и целевым Q
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        """
        Один шаг обучения на пачке данных (mini-batch).
        """
        # 1. Преобразуем данные в тензоры PyTorch (PyTorch работает только с ними)
        state = torch.tensor(np.array(state), dtype=torch.float)
        next_state = torch.tensor(np.array(next_state), dtype=torch.float)
        action = torch.tensor(np.array(action), dtype=torch.long)
        reward = torch.tensor(np.array(reward), dtype=torch.float)
        # handle done tuple
        # (batch_size, 1)

        if len(state.shape) == 1:
            # Если это один пример (не пачка), добавляем размерность батча (1, ...)
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        # 2. Предсказанные Q-значения для текущего состояния
        pred = self.model(state) # Выход: [Q_straight, Q_right, Q_left]

        # 3. Вычисляем Целевые (Target) Q-значения по формуле Беллмана:
        # Q_new = reward + gamma * max(next_predicted_Q_value)
        # Но только если игра не закончилась (if not done)

        target = pred.clone() # Копируем, чтобы менять только значения для выбранного действия
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:
                # Если игра продолжается, добавляем дисконтированную ценность следующего лучшего шага
                Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx]))

            # Обновляем Q-значение только для того действия, которое мы реально совершили
            # action[idx] — это zero-hot vector, например [0, 1, 0] (поворот направо)
            # torch.argmax находит индекс (1)
            target[idx][torch.argmax(action[idx]).item()] = Q_new

        # 4. Обучение:
        self.optimizer.zero_grad() # Обнуляем градиенты с прошлого шага
        loss = self.criterion(target, pred) # Считаем ошибку (MSE)
        loss.backward() # Обратное распространение ошибки (вычисляем градиенты)
        self.optimizer.step() # Обновляем веса модели