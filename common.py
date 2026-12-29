"""Settings and helper functions shared by all files."""
import librosa
import numpy as np
import torch

SR = 16000            # samples per second
LENGTH = SR * 3       # every clip is 3 seconds
LABELS = ["me", "other", "clone", "replay", "noise"]


def load_audio(path, trim=True):
    x, _ = librosa.load(path, sr=SR, mono=True)
    if trim:  # cut silence at the start and end
        x, _ = librosa.effects.trim(x, top_db=30)
    return x


def fix_length(x):
    return np.pad(x[:LENGTH], (0, max(0, LENGTH - len(x)))).astype(np.float32)


def log_mel(x):
    """Turn sound into a picture: time x frequency."""
    mel = librosa.feature.melspectrogram(y=x, sr=SR, n_mels=64, n_fft=512, hop_length=160)
    db = librosa.power_to_db(mel)
    db = (db - db.mean()) / (db.std() + 1e-6)
    return torch.tensor(db, dtype=torch.float32)[None]  # 1 x 64 x time


class SmallCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        layers, channels = [], 1
        for out in (16, 32, 64):
            layers += [torch.nn.Conv2d(channels, out, 3, padding=1),
                       torch.nn.BatchNorm2d(out), torch.nn.ReLU(), torch.nn.MaxPool2d(2)]
            channels = out
        self.features = torch.nn.Sequential(*layers)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3))).squeeze(1)


def load_ecapa():
    """Pretrained speaker model (downloads the first time)."""
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", savedir="pretrained",
        local_strategy=LocalStrategy.COPY)


def embed(model, x):
    with torch.no_grad():
        e = model.encode_batch(torch.tensor(x)[None])[0, 0]
    return torch.nn.functional.normalize(e, dim=0)
