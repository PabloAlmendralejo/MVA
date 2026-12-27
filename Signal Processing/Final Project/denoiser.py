import torch
import torch.nn as nn

from fewshot_common import normalise


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(2, 32, 15, padding=7)
        self.conv1 = nn.Conv1d(32, 32, 9, padding=4)
        self.conv2 = nn.Conv1d(32, 32, 9, padding=8, dilation=2)
        self.conv3 = nn.Conv1d(32, 32, 9, padding=16, dilation=4)
        self.conv4 = nn.Conv1d(32, 32, 9, padding=4)
        self.last = nn.Conv1d(32, 2, 15, padding=7)

    def forward(self, x):
        h = torch.relu(self.first(x))
        h = h + torch.relu(self.conv1(h))
        h = h + torch.relu(self.conv2(h))
        h = h + torch.relu(self.conv3(h))
        h = h + torch.relu(self.conv4(h))
        return x + self.last(h)


def load_denoiser():
    model = Denoiser()
    model.load_state_dict(torch.load('models/denoiser.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model


def network_clean(x, model):
    x = torch.from_numpy(normalise(x))
    cleaned = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            cleaned.append(model(x[i:i + 128]))
    return torch.cat(cleaned).numpy()
