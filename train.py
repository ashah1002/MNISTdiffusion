import torch
import deepinv
from torchvision import datasets, transforms
from tqdm import tqdm
import time

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 32
image_size = 32

transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize((0.0,), (1.0,)),
])

train_loader = torch.utils.data.DataLoader(
    datasets.MNIST(root='./data', train=True, download=True, transform=transform),
    batch_size=batch_size,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

lr = 1e-4
epochs = 30

model = deepinv.models.DiffUNet(in_channels=1, out_channels=1, pretrained=None).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
mse = deepinv.loss.MSE()

beta_start = 1e-4
beta_end = 0.02
timesteps = 100

betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

print(f"Training on {device} for {epochs} epochs...")

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0
    start_time = time.time()

    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", ncols=100)
    for imgs, _ in pbar:
        imgs = imgs.to(device)
        noise = torch.randn_like(imgs)
        t = torch.randint(0, timesteps, (imgs.size(0),), device=device)

        # forward diffusion
        noised_imgs = (
            sqrt_alphas_cumprod[t, None, None, None] * imgs
            + sqrt_one_minus_alphas_cumprod[t, None, None, None] * noise
        )

        optimizer.zero_grad()
        estimated_noise = model(noised_imgs, t, type_t="timestep")
        loss = mse(estimated_noise, noise).mean()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = epoch_loss / len(train_loader)
    elapsed = time.time() - start_time
    print(f"Epoch [{epoch+1}/{epochs}] | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

torch.save(model.state_dict(), "trained_diffusion_model.pth")
print("Model saved to trained_diffusion_model.pth")