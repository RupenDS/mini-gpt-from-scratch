
import torch
import torch.nn as nn
import torch.optim as optim

# Reproducibility
torch.manual_seed(42)

# Simple synthetic dataset
x = torch.randn(100, 10)
y = 2 * x[:, 0] - 3 * x[:, 1] + 0.5

# Simple neural network
model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

# Loss function
loss_function = nn.MSELoss()

# Adam optimizer
optimizer = optim.AdamW(model.parameters(), lr=0.01)

# Training
for step in range(501):

    # Forward pass
    predictions = model(x).squeeze(-1)

    # Calculate loss
    loss = loss_function(predictions, y)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step:3d} | Loss: {loss.item():.6f}")

print("\nOptimization experiment successful!")
