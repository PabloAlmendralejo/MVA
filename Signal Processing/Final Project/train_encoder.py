import sys

import numpy as np
import torch
import torch.nn.functional as F

from encoders import CNNBNDilated, Filters8, Filters16, PaperEncoder
from fewshot_common import BASE_CLASSES, accuracy, load_split, normalise, to_complex

SHOTS = 5

BASIC = {
    'basic': {'normalised': True},
    'basic_raw': {'normalised': False},
}

WITH_NOISE = {
    'basic_noise': {'network': CNNBNDilated, 'epochs': 10, 'steps': 117, 'balanced': False, 'batch_size': 128},
    'paper': {'network': PaperEncoder, 'epochs': 6, 'steps': 125, 'balanced': True, 'batch_size': 120},
    'filters8': {'network': Filters8, 'epochs': 30, 'steps': 117, 'balanced': False, 'batch_size': 128},
    'filters16': {'network': Filters16, 'epochs': 6, 'steps': 119, 'balanced': True, 'batch_size': 126},
    'filters16_episodes': {'network': Filters16, 'epochs': 6, 'steps': 119, 'balanced': True, 'batch_size': 126}
}


def rotate(x):
    angle = 2 * np.pi * torch.rand(len(x), 1)
    i = x[:, 0]
    q = x[:, 1]
    new_i = i * torch.cos(angle) - q * torch.sin(angle)
    new_q = i * torch.sin(angle) + q * torch.cos(angle)
    return torch.stack([new_i, new_q], dim=1)


def make_optimizer(model, total_steps):
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=6e-3, total_steps=total_steps)
    return optimizer, scheduler


def update(loss, optimizer, scheduler):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()


def evaluate(model, x, y):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), 500):
            outputs.append(model(x[start:start + 500]))
    outputs = torch.cat(outputs)
    loss = F.nll_loss(outputs, y).item()
    return loss, accuracy(y.numpy(), outputs.argmax(dim=1).numpy())


def load_tensors(name, normalised):
    x, y, snr = load_split(name)
    if normalised:
        x = normalise(x)
    return torch.from_numpy(x), torch.from_numpy(y)


def train_basic(normalised, seed, output_file, epochs=15, batch_size=128):
    x_train, y_train = load_tensors('train', normalised)
    x_valid, y_valid = load_tensors('validation', normalised)
    torch.manual_seed(seed)
    model = CNNBNDilated()
    steps = len(x_train) // batch_size
    optimizer, scheduler = make_optimizer(model, epochs * steps)
    best_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(x_train))
        for step in range(steps):
            chosen = order[step * batch_size:(step + 1) * batch_size]
            loss = F.nll_loss(model(rotate(x_train[chosen])), y_train[chosen])
            update(loss, optimizer, scheduler)
        valid_loss, valid_accuracy = evaluate(model, x_valid, y_valid)
        print(f'epoch {epoch + 1}: validation loss {valid_loss:.4f}, validation accuracy {valid_accuracy:.3f}', flush=True)
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), output_file)


def measure_noise(x):
    spectrum = np.abs(np.fft.fft(to_complex(x), axis=1)) ** 2 / x.shape[2]
    empty_band = np.abs(np.fft.fftfreq(x.shape[2])) > 0.42
    return spectrum[:, empty_band].mean(axis=1)


def load_clean_signals():
    x, y, snr = load_split('train')
    selected = snr >= 10
    x = x[selected]
    noise_power = torch.from_numpy(measure_noise(x)).float()
    snr = torch.from_numpy(snr[selected]).float()
    return x, y[selected], snr, noise_power


def choose_signals(y, batch_size, balanced, rng):
    if not balanced:
        return rng.integers(len(y), size=batch_size)
    chosen = []
    for c in BASE_CLASSES:
        positions = np.where(y == c)[0]
        chosen.append(rng.choice(positions, batch_size // len(BASE_CLASSES), replace=False))
    return np.concatenate(chosen)


def add_random_noise(x, snr, noise_power):
    target_snr = 4 + 20 * torch.rand(len(x))
    added = noise_power * (10 ** ((snr - target_snr) / 10) - 1)
    added = added.clamp(min=0)
    noisy = x + torch.randn(x.shape) * torch.sqrt(added / 2).reshape(-1, 1, 1)
    return torch.from_numpy(normalise(noisy.numpy()))


def classification_step(model, x, y):
    return model(x), y


def episode_step(model, x, y):
    n_classes = len(BASE_CLASSES)
    embeddings = model.embed(x).reshape(n_classes, len(x) // n_classes, -1)
    prototypes = embeddings[:, :SHOTS].mean(dim=1)
    queries = embeddings[:, SHOTS:]
    n_queries = queries.shape[1]
    queries = queries.reshape(n_classes * n_queries, -1)
    distances = ((queries.unsqueeze(1) - prototypes.unsqueeze(0)) ** 2).sum(dim=2)
    return -distances, torch.arange(n_classes).repeat_interleave(n_queries)


def train_with_noise(name, seed, output_file):
    recipe = WITH_NOISE[name]
    x, y, snr, noise_power = load_clean_signals()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = recipe['network']()
    optimizer, scheduler = make_optimizer(model, recipe['epochs'] * recipe['steps'])
    training_step = classification_step
    if name == 'paper' or name == 'filters16_episodes':
        training_step = episode_step
    for epoch in range(recipe['epochs']):
        correct = 0
        for step in range(recipe['steps']):
            chosen = choose_signals(y, recipe['batch_size'], recipe['balanced'], rng)
            x_batch = add_random_noise(torch.from_numpy(x[chosen]), snr[chosen], noise_power[chosen])
            scores, labels = training_step(model, rotate(x_batch), torch.from_numpy(y[chosen]))
            update(F.cross_entropy(scores, labels), optimizer, scheduler)
            correct += (scores.argmax(dim=1) == labels).float().mean().item()
        print(f'epoch {epoch + 1}: training accuracy {correct / recipe["steps"]:.3f}', flush=True)
    torch.save(model.state_dict(), output_file)


def train(name, seed):
    output_file = 'models/new_' + name + '_seed' + str(seed) + '.pt'
    print('training', name, 'with seed', seed, flush=True)
    if name in BASIC:
        train_basic(BASIC[name]['normalised'], seed, output_file)
    else:
        train_with_noise(name, seed, output_file)
    print('weights saved in', output_file, flush=True)


if __name__ == '__main__':
    names = list(BASIC) + list(WITH_NOISE)
    if len(sys.argv) < 2 or sys.argv[1] not in names + ['all']:
        print('Use: python train_encoder.py NAME SEED')
        print('NAME:', ', '.join(names), 'or all')
        sys.exit()
    seed = 0
    if len(sys.argv) > 2:
        seed = int(sys.argv[2])
    if sys.argv[1] != 'all':
        names = [sys.argv[1]]
    for name in names:
        train(name, seed)
