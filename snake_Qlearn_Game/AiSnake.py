import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import numpy as np
class Linear_QNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        """
        input_size: Количество параметров состояния (в нашем случае 11)
        hidden_size: Количество нейронов в скрытом слое (например, 256)
        output_size: Количество возможных действий (3: прямо, вправо, влево)
        """
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        Описывает, как данные проходят через сеть (прямой проход).
        """
        x = F.relu(self.linear1(x))
        x = self.linear2(x)
        return x

    def save(self, file_name='modelSnake.pth'):
        """
        Вспомогательная функция для сохранения весов модели.
        """
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)
        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)
    def load(self, file_name='modelSnake.pth'):
        model_folder_path = './model'
        file_name = os.path.join(model_folder_path, file_name)

        if os.path.exists(file_name):
            self.load_state_dict(torch.load(file_name, weights_only=True))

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
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        """
        Один шаг обучения на пачке данных (mini-batch).
        """
        state = torch.tensor(np.array(state), dtype=torch.float)
        next_state = torch.tensor(np.array(next_state), dtype=torch.float)
        action = torch.tensor(np.array(action), dtype=torch.long)
        reward = torch.tensor(np.array(reward), dtype=torch.float)


        if len(state.shape) == 1:

            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )


        pred = self.model(state)


        target = pred.clone()
        for idx in range(len(done)):
            Q_new = reward[idx]
            if not done[idx]:

                Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx]))

            target[idx][torch.argmax(action[idx]).item()] = Q_new

        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()
        self.optimizer.step()