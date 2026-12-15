"""LSTM autoencoder on the raw last 5 minutes. Needs torch (pip install torch)."""

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

STATIC = ["temp_now", "temp_age_s", "trip_elapsed_min"]


class LSTMAutoencoder(nn.Module):
    """Encodes the sequence to a small code that must both rebuild the input and predict the change."""

    def __init__(self, n_signals: int, n_static: int, code: int = 8, hidden: int = 32):
        super().__init__()
        self.encoder, self.to_code = nn.LSTM(n_signals, hidden, batch_first=True), nn.Linear(hidden, code)
        self.decoder, self.to_signals = nn.LSTM(code, hidden, batch_first=True), nn.Linear(hidden, n_signals)
        self.head = nn.Sequential(nn.Linear(code + n_static, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        code = self.to_code(self.encoder(seq)[1][0][-1])
        rebuilt = self.to_signals(self.decoder(code.unsqueeze(1).expand(-1, seq.shape[1], -1))[0])
        return self.head(torch.cat([code, static], dim=1)).squeeze(1), rebuilt


def fit_predict(seq, table, held_out, recon_weight=0.2, epochs=60, patience=8, seed=0) -> np.ndarray:
    """Train on the training trips, stop early on a trip-grouped validation set, predict the held-out rows."""
    torch.manual_seed(seed)
    rows = np.flatnonzero(~held_out)
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(rows, groups=table.trip_id.iloc[rows]))
    fit, val = rows[a], rows[b]
    static, y = table[STATIC].to_numpy("float32"), table.change.to_numpy("float32", copy=True)

    def scale(x, axis):          # statistics from the fitting rows only, missing values become the mean
        return torch.from_numpy(np.nan_to_num((x - np.nanmean(x[fit], axis)) / np.nanstd(x[fit], axis)).astype("float32"))

    xs, xf, t = scale(seq, (0, 1)), scale(static, 0), torch.from_numpy(y)
    model = LSTMAutoencoder(seq.shape[2], static.shape[1])
    opt, rng = torch.optim.Adam(model.parameters(), lr=1e-3), np.random.default_rng(seed)
    best, best_epoch, state = np.inf, 0, None
    for epoch in range(epochs):
        model.train()
        for batch in torch.from_numpy(rng.permutation(fit)).split(128):
            pred, rebuilt = model(xs[batch], xf[batch])
            loss = nn.functional.l1_loss(pred, t[batch]) + recon_weight * nn.functional.mse_loss(rebuilt, xs[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            error = (model(xs[val], xf[val])[0] - t[val]).abs().mean().item()
        if error < best:
            best, best_epoch, state = error, epoch, {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    ask = np.flatnonzero(held_out)
    with torch.no_grad():
        return model(xs[ask], xf[ask])[0].numpy()
