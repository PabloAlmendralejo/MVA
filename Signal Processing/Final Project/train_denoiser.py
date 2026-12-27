import numpy as np
import torch

from denoiser import Denoiser
from fewshot_common import load_split, normalise, to_complex

EPOCHS = 40
BATCH = 32
LENGTH = 512

torch.manual_seed(0)
rng = np.random.default_rng(0)

x, y, snr = load_split('validation')
x = normalise(x[snr >= 20])
snr = snr[snr >= 20]
spectrum = np.abs(np.fft.fft(to_complex(x), axis=1)) ** 2 / x.shape[2]
empty_band = np.abs(np.fft.fftfreq(x.shape[2])) > 0.42
noise_power = spectrum[:, empty_band].mean(axis=1)


def make_batch(chosen):
    z = to_complex(x[chosen])
    start = rng.integers(0, x.shape[2] - LENGTH + 1)
    z = z[:, start:start + LENGTH]
    angle = 2 * np.pi * rng.random((len(chosen), 1))
    clean = z * np.exp(1j * angle)
    target_snr = 12 * rng.random(len(chosen))
    added = noise_power[chosen] * (10 ** ((snr[chosen] - target_snr) / 10) - 1)
    noise = rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape)
    noisy = clean + noise * np.sqrt(added / 2).reshape(-1, 1)
    scale = 1 / np.sqrt(1 + added).reshape(-1, 1)
    return to_tensor(noisy * scale), to_tensor(clean * scale)


def to_tensor(z):
    return torch.from_numpy(np.stack([z.real, z.imag], axis=1).astype(np.float32))


model = Denoiser()
steps = len(x) // BATCH
optimizer = torch.optim.Adam(model.parameters())
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=EPOCHS * steps)
for epoch in range(EPOCHS):
    order = rng.permutation(len(x))
    total = 0
    for i in range(steps):
        noisy, clean = make_batch(order[i * BATCH:(i + 1) * BATCH])
        loss = ((model(noisy) - clean) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item()
    print(f'epoch {epoch + 1}: mean squared error {total / steps:.4f}', flush=True)

torch.save(model.state_dict(), 'models/denoiser.pt')
