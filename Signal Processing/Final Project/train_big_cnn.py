import os
import sys
import time

import torch
import torch.nn.functional as F

from encoders import BigCNN
from fewshot_common import accuracy, load_split, normalise
from train_encoder import make_optimizer, rotate, update

EPOCHS = 15
BATCH_SIZE = 128
CHECKPOINT = 'models/new_big_cnn_checkpoint.pt'
OUTPUT = 'models/new_big_cnn_seed0.pt'


def load_tensors(name):
    x, y, snr = load_split(name)
    return torch.from_numpy(normalise(x)), torch.from_numpy(y)


def evaluate(model, x, y, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), 250):
            outputs.append(model(x[start:start + 250].to(device)).cpu())
    outputs = torch.cat(outputs)
    return F.nll_loss(outputs, y).item(), accuracy(y.numpy(), outputs.argmax(dim=1).numpy())


def main(max_steps):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device, flush=True)
    x_train, y_train = load_tensors('train')
    x_valid, y_valid = load_tensors('validation')
    torch.manual_seed(0)
    model = BigCNN().to(device)
    steps = len(x_train) // BATCH_SIZE
    optimizer, scheduler = make_optimizer(model, EPOCHS * steps)
    first_epoch = 0
    best_loss = float('inf')
    if os.path.exists(CHECKPOINT):
        saved = torch.load(CHECKPOINT, map_location=device, weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        first_epoch = saved['epoch']
        best_loss = saved['best_loss']
        print('continuing after epoch', first_epoch, flush=True)
    for epoch in range(first_epoch, EPOCHS):
        start_time = time.time()
        torch.manual_seed(epoch)
        model.train()
        order = torch.randperm(len(x_train))
        for step in range(steps):
            chosen = order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
            x_batch = rotate(x_train[chosen]).to(device)
            loss = F.nll_loss(model(x_batch), y_train[chosen].to(device))
            update(loss, optimizer, scheduler)
            if step in (9, 49):
                per_step = (time.time() - start_time) / (step + 1)
                print(f'   step {step + 1}/{steps}: {per_step:.2f} s per step, about {per_step * steps / 60:.1f} min per epoch', flush=True)
            if step + 1 == max_steps:
                return
        valid_loss, valid_accuracy = evaluate(model, x_valid, y_valid, device)
        print(f'epoch {epoch + 1}/{EPOCHS}: validation loss {valid_loss:.4f}, validation accuracy {valid_accuracy:.3f}, {time.time() - start_time:.0f} s', flush=True)
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), OUTPUT)
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'epoch': epoch + 1, 'best_loss': best_loss}, CHECKPOINT + '.tmp')
        os.replace(CHECKPOINT + '.tmp', CHECKPOINT)
    print('finished, weights saved in', OUTPUT, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
