import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.profiler import profile, schedule, ProfilerActivity

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data pipeline
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)

train_dataset = datasets.MNIST(
    root="../mnist-data", train=True, transform=transform, download=True
)
train_loader = DataLoader(
    train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True
)


# Model
class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 14 * 14, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


model = SmallNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
prof_schedule = schedule(wait=1, warmup=2, active=3, repeat=1)

# Training
num_epochs = 3

with profile(
    activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
    schedule=prof_schedule,
    with_modules=True,
    with_stack=True,
    record_shapes=True,
    profile_memory=True,
) as prof:
    for epoch in range(num_epochs):
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += (loss.item() - running_loss) / (i + 1)

            if (i + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {running_loss:.4f}"
                )

            prof.step()
    
    prof.export_chrome_trace("exercise-2-set-to-none-trace.json")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    
