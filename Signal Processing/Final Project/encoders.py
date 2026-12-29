import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(c_in, c_out, kernel_size, stride=1, dilation=1):
    padding = dilation * (kernel_size - 1) // 2
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
    )


class CNNBNDilated(nn.Module):
    def __init__(self, n_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(2, 16, 7, stride=2),
            conv_bn(16, 32, 5, stride=2),
            conv_bn(32, 64, 5, stride=2),
            conv_bn(64, 64, 5, stride=2),
            conv_bn(64, 64, 5, dilation=2),
            conv_bn(64, 64, 5, dilation=4),
        )
        self.classifier = nn.Linear(128, n_classes)

    def embed(self, x):
        h = self.features(x)
        return torch.cat([h.mean(dim=2), h.std(dim=2)], dim=1)

    def forward(self, x):
        return torch.log_softmax(self.classifier(self.embed(x)), dim=1)


class PaperEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            *self.block(2), *self.block(64), *self.block(64), *self.block(64))

    def block(self, c_in):
        return [nn.Conv1d(c_in, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4)]

    def embed(self, x):
        return self.features(x).flatten(1)


def mean_size(z):
    mean = z.mean(dim=2)
    return torch.sqrt(mean.real ** 2 + mean.imag ** 2 + 1e-8)


class MomentEncoder(nn.Module):
    def __init__(self, n_filters, filter_length, n_moments, padding=0):
        super().__init__()
        self.filters = nn.Conv1d(2, n_filters, filter_length, bias=False)
        self.norm = nn.BatchNorm1d(n_filters * n_moments)
        self.classifier = nn.Linear(n_filters * n_moments, 6)
        self.padding = padding

    def apply_filters(self, x):
        z = torch.complex(x[:, 0], x[:, 1]).unsqueeze(1)
        weights = torch.complex(self.filters.weight[:, 0], -self.filters.weight[:, 1]).unsqueeze(1)
        z = F.conv1d(z, weights, padding=self.padding)
        power = (z.real ** 2 + z.imag ** 2).mean(dim=2, keepdim=True)
        return z / torch.sqrt(power + 1e-6)

    def embed(self, x):
        z = self.apply_filters(x)
        return self.norm(torch.cat(self.moments(z), dim=1))

    def forward(self, x):
        return self.classifier(self.embed(x))


class Filters16(MomentEncoder):
    def __init__(self):
        super().__init__(n_filters=16, filter_length=7, n_moments=8)

    def moments(self, z):
        p = z.real ** 2 + z.imag ** 2
        m20 = (z ** 2).mean(dim=2, keepdim=True)
        m40 = (z ** 4).mean(dim=2, keepdim=True)
        m41 = (z ** 2 * p).mean(dim=2, keepdim=True)
        m42 = (p ** 2).mean(dim=2, keepdim=True)
        m60 = (z ** 6).mean(dim=2, keepdim=True)
        m61 = (z ** 4 * p).mean(dim=2, keepdim=True)
        m62 = (z ** 2 * p ** 2).mean(dim=2, keepdim=True)
        m63 = (p ** 3).mean(dim=2, keepdim=True)
        a = m20.real ** 2 + m20.imag ** 2

        c40 = m40 - 3 * m20 ** 2
        c41 = m41 - 3 * m20
        c42 = m42 - a - 2
        c60 = m60 - 15 * m20 * m40 + 30 * m20 ** 3
        c61 = m61 - 5 * m40 - 10 * m20 * m41 + 30 * m20 ** 2
        c62 = m62 - 6 * m20 * m42 - 8 * m41 - m20.conj() * m40 + 6 * m20 * a + 24 * m20
        c63 = m63 - 9 * m42 - 6 * (m20.conj() * m41).real + 18 * a + 12
        return [mean_size(m20), mean_size(c40), mean_size(c41), c42.squeeze(2),
                mean_size(c60), mean_size(c61), mean_size(c62), c63.squeeze(2)]


class Filters8(MomentEncoder):
    def __init__(self):
        super().__init__(n_filters=8, filter_length=15, n_moments=7, padding=7)

    def moments(self, z):
        p = z.real ** 2 + z.imag ** 2
        size = torch.sqrt(p + 1e-6)
        phase4 = z ** 4 / (p ** 2 + 1e-3)
        return [mean_size(z ** 2), mean_size(z ** 4), mean_size(phase4 * size), mean_size(phase4 ** 2 * size),
                size.mean(dim=2), torch.log((p ** 2).mean(dim=2)), torch.log((p ** 3).mean(dim=2))]


def load_encoder(name='encoder_unit_power'):
    model = CNNBNDilated()
    weights = torch.load('models/' + name + '.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model


def load_good_encoder(name, seed=0):
    if name == '16 filters':
        model = Filters16()
        file = 'models/filters16_seed' + str(seed) + '.pt'
    else:
        model = Filters8()
        file = 'models/filters8_seed' + str(seed) + '.pt'
    model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    model.eval()
    return model


def encode(x, model=None, batch_size=256):
    if model is None:
        model = load_encoder()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size])
            embeddings.append(model.embed(batch).numpy())
    return np.concatenate(embeddings).astype(np.float64)


def predict(x, model, batch_size=500):
    predictions = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size])
            predictions.append(model(batch).argmax(dim=1).numpy())
    return np.concatenate(predictions)


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k=7, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k, padding=dilation * (k - 1) // 2, dilation=dilation)
        self.norm = nn.BatchNorm1d(c_out)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.norm(self.conv(x)))


class BigCNN(nn.Module):
    def __init__(self, channels=(32, 48, 64, 96), k=7, dropout=0.2):
        super().__init__()
        layers, c_in = [], 2
        for i, c in enumerate(channels):
            layers += [ConvBlock(c_in, c, k), ConvBlock(c, c, k, dilation=2 ** i), nn.MaxPool1d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(2 * c_in, 6))

    def embed(self, x):
        h = self.features(x)
        return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)

    def forward(self, x):
        return torch.log_softmax(self.head(self.embed(x)), dim=1)


class JointEncoder(nn.Module):
    def __init__(self, big, filters, spread_big, spread_filters):
        super().__init__()
        self.big = big
        self.filters = filters
        self.spread_big = spread_big
        self.spread_filters = spread_filters

    def embed(self, x):
        return torch.cat([self.big.embed(x) / self.spread_big, self.filters.embed(x) / self.spread_filters], dim=1)


def load_big_cnn(file='models/new_big_cnn_seed0.pt'):
    model = BigCNN()
    model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    model.eval()
    return model


def spread_within_classes(embeddings, y):
    deviations = embeddings.copy()
    for c in np.unique(y):
        deviations[y == c] -= embeddings[y == c].mean(axis=0)
    return float(np.sqrt(np.sum(deviations ** 2, axis=1).mean()))


def load_joint_encoder(x_known, y_known, seed=0):
    big = load_big_cnn()
    filters = load_good_encoder('16 filters', seed)
    spread_big = spread_within_classes(encode(x_known, big), y_known)
    spread_filters = spread_within_classes(encode(x_known, filters), y_known)
    return JointEncoder(big, filters, spread_big, spread_filters).eval()
