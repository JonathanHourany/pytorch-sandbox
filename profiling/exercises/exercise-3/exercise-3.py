import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.profiler import profile, schedule, ProfilerActivity

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset and loader
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)

train_dataset = datasets.MNIST(
    root="../mnist-data", train=True, transform=transform, download=True
)
train_loader = DataLoader(
    train_dataset, batch_size=256, shuffle=True, num_workers=4, pin_memory=True
)


# Model with hidden inefficiency
class InefficientNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.5)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 14 * 14, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))  # <-- inefficiency relates to this section
        x = self.pool(x)
        x = self.dropout(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


model = InefficientNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
prof_schedule = schedule(wait=2, warmup=3, active=3, repeat=1)

# Training loop
num_epochs = 2

with profile(
    activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
    schedule=prof_schedule,
    with_modules=True,
    with_stack=True,
    with_flops=True,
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

    prof.export_chrome_trace("exercise-3-trace.json")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
