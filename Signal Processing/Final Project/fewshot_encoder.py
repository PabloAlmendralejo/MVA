import numpy as np
import torch
import torch.nn as nn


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


def load_encoder(name='encoder_unit_power'):
    model = CNNBNDilated()
    weights = torch.load('models/' + name + '.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(weights)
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
