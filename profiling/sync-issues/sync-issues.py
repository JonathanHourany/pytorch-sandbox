"""
Forcing the Host and Device to synchronize when they otherwise wouldn't have to can be
a real source of inefficiency as processes on both devices must halt and wait for data
to be put on the bus and transmitted. Often, the cause of these syncs can be very
subtle and unintuitive. The easiest place to spot this is calling `.item()` on a tensor
that is in the GPU, but what is often missed is that using a Python object to slice an
object also forces a Host->Device transmission.

@author: Jonathan Hourany
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import typer
from rich.traceback import install
from torch.profiler import ProfilerActivity, profile, schedule
from torch.utils.data import DataLoader, TensorDataset

install(show_locals=True)


class PositionEmbedding(nn.Module):
    def __init__(
        self, max_seq_len: int = 1000, d_model: int = 512, optimized: bool = True
    ):
        """
        Creates a Positional Embedding layer with dimensions (max_seq_length, embed_dim).
        When called, adds the sin(x) for even indices and cos(x) for odd indices, where
        x = pos * exp(-log(10000) * 2i/d_model)

        If `optimized` is False, a Python list will be used to slice the position
        embeddings. Though we wouldn't do this normally, it can be used to show case
        how using Python objects on torch tensors that are in the GPU can cause slow
        downs.
        """
        super().__init__()

        self.optimized = optimized
        pos_encoder = torch.zeros((max_seq_len, d_model))

        idx = torch.arange(0, max_seq_len).unsqueeze(1)
        div_term = torch.exp(
            -torch.log(torch.tensor(10000.0))
            * torch.arange(0, d_model, 2, dtype=torch.float)
            / d_model
        )
        pos_encoder[:, 0::2] = torch.sin(idx * div_term)
        pos_encoder[:, 1::2] = torch.cos(idx * div_term)
        pos_encoder = pos_encoder.unsqueeze(0)

        self.register_buffer("pos_encoder", pos_encoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        if self.optimized:
            x = x + self.pos_encoder[:, : x.size(1), :]
        else:
            x = x + self.pos_encoder[:, range(x.size(1)), :]

        return x


class ToyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = 256,
        num_classes: int = 1,
        d_model: int = 128,
        nhead: int = 4,
        dim_feedforward: int = 2048,
        optimized: bool = True,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pe = PositionEmbedding(
            max_seq_len=256, d_model=d_model, optimized=optimized
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer, num_layers=2
        )
        self.logits = nn.Sequential(
            nn.Linear(d_model, 1),
            # nn.ReLU(),
            # nn.Linear(vocab_size, 1),
        )

    def forward(self, x):
        embeds = self.embedding(x)
        pos_embeds = self.pe(embeds)
        encoder = self.transformer(pos_embeds)
        pooled = encoder.mean(dim=1)

        return self.logits(pooled)


def main(batch_size: int = 96, optimized: bool = True):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_details = f"optimized-mode-{optimized}-batch-size-{batch_size}"
    file_path = Path(f"profiler-output/{run_details}")
    file_path.mkdir(parents=True)

    X = torch.randint(0, 256, (10_000, 256))
    y = torch.randint(low=0, high=2, size=(10_000, 1), dtype=torch.float32)

    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)

    model = ToyTransformer(vocab_size=256, optimized=optimized)
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters())

    prof_schedule = schedule(wait=1, warmup=2, active=3, repeat=1)

    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        schedule=prof_schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for epoch in range(3):
            epoch_loss = 0.0
            for X_train, y_train in dataloader:
                X_train = X_train.to(device)
                y_train = y_train.to(device)

                logits = model(X_train)

                loss = criterion(logits.view(-1, logits.shape[1]), y_train)
                loss.backward()

                optimizer.step()
                optimizer.zero_grad()

                epoch_loss += loss

                prof.step()

            print(
                f"Epoch #{epoch} | Avg Epoch Loss: {epoch_loss.item() / len(dataloader.dataset)}"
            )

        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

        prof.export_chrome_trace(str(file_path / f"trace-{run_details}.json"))
        prof.export_memory_timeline(str(file_path / f"memory-{run_details}.html"))


if __name__ == "__main__":
    typer.run(main)
