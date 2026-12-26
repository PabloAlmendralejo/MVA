import sys

import numpy as np
import torch
import torch.nn.functional as F

from fewshot_common import accuracy, load_split, normalise
from fewshot_encoder import CNNBNDilated


def rotate(x):
    angle = 2 * np.pi * torch.rand(len(x), 1)
    i = x[:, 0]
    q = x[:, 1]
    new_i = i * torch.cos(angle) - q * torch.sin(angle)
    new_q = i * torch.sin(angle) + q * torch.cos(angle)
    return torch.stack([new_i, new_q], dim=1)


def evaluate(model, x, y):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), 500):
            outputs.append(model(x[start:start + 500]))
    outputs = torch.cat(outputs)
    loss = F.nll_loss(outputs, y).item()
    y_pred = outputs.argmax(dim=1)
    return loss, accuracy(y.numpy(), y_pred.numpy())


def train(use_normalisation, output_file, n_epochs=15, batch_size=128):
    x_train, y_train, snr_train = load_split('train')
    x_valid, y_valid, snr_valid = load_split('validation')
    if use_normalisation:
        x_train = normalise(x_train)
        x_valid = normalise(x_valid)
    x_train = torch.from_numpy(x_train)
    y_train = torch.from_numpy(y_train)
    x_valid = torch.from_numpy(x_valid)
    y_valid = torch.from_numpy(y_valid)

    torch.manual_seed(0)
    model = CNNBNDilated()
    n_batches = len(x_train) // batch_size
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=6e-3, total_steps=n_epochs * n_batches)

    best_loss = float('inf')
    for epoch in range(n_epochs):
        model.train()
        order = torch.randperm(len(x_train))
        for b in range(n_batches):
            chosen = order[b * batch_size:(b + 1) * batch_size]
            x_batch = rotate(x_train[chosen])
            loss = F.nll_loss(model(x_batch), y_train[chosen])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        valid_loss, valid_accuracy = evaluate(model, x_valid, y_valid)
        print(f'epoch {epoch + 1}: validation loss {valid_loss:.4f}, validation accuracy {valid_accuracy:.3f}')
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), output_file)


if __name__ == '__main__':
    if sys.argv[1] == 'unit_power':
        train(True, 'models/encoder_unit_power.pt')
    elif sys.argv[1] == 'raw':
        train(False, 'models/encoder_raw.pt')
    else:
        print('Use: python train_encoder.py unit_power   or   python train_encoder.py raw')
