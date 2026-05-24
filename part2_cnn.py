import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# =====================================================================
# 1 & 2 & 3. Calculs manuels et Implémentations Simples (Corrélation, Pooling)
# =====================================================================
def manual_cross_correlation_2d(X, K):
    """Corrélation croisée 2D manuelle sans padding, stride=1."""
    h, w = X.shape
    kh, kw = K.shape
    out_h, out_w = h - kh + 1, w - kw + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            Y[i, j] = (X[i:i+kh, j:j+kw] * K).sum()
    return Y

def manual_max_pooling_2d(X, pool_size=2):
    """Max pooling manuel, stride=pool_size."""
    h, w = X.shape
    out_h, out_w = h // pool_size, w // pool_size
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            Y[i, j] = X[i*pool_size:(i+1)*pool_size, j*pool_size:(j+1)*pool_size].max()
    return Y

def verify_manual_implementations():
    print("\n--- Vérification des Implémentations Manuelles ---")
    X = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    K = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    
    Y_manual = manual_cross_correlation_2d(X, K)
    
    # PyTorch attend (batch, channels, height, width)
    X_pt = X.view(1, 1, 3, 3)
    K_pt = K.view(1, 1, 2, 2)
    Y_pt = F.conv2d(X_pt, K_pt).squeeze()
    
    print("Corrélation croisée manuelle :\n", Y_manual)
    print("Conv2d PyTorch :\n", Y_pt)
    assert torch.allclose(Y_manual, Y_pt), "Différence détectée dans la convolution!"
    
    X_pool = torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], 
                           [8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]])
    print("Max Pool manuel :\n", manual_max_pooling_2d(X_pool))
    print("MaxPool2d PyTorch :\n", F.max_pool2d(X_pool.view(1,1,4,4), kernel_size=2).squeeze())

# =====================================================================
# 4 & 5. Préparation Dataset (Fashion-MNIST) et CNN Type LeNet
# =====================================================================
def get_fashion_mnist_dataloaders(batch_size=64):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_set = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

class LeNetVariant(nn.Module):
    def __init__(self, use_1x1=False, pool_type='max'):
        super(LeNetVariant, self).__init__()
        # Entrée: 1x28x28
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2) # 6x28x28
        self.pool1 = nn.MaxPool2d(2, 2) if pool_type == 'max' else nn.AvgPool2d(2, 2)   # 6x14x14
        
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5) # 16x10x10
        self.pool2 = nn.MaxPool2d(2, 2) if pool_type == 'max' else nn.AvgPool2d(2, 2)   # 16x5x5
        
        self.use_1x1 = use_1x1
        if self.use_1x1:
            self.conv1x1 = nn.Conv2d(16, 16, kernel_size=1)
            
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        if self.use_1x1:
            x = F.relu(self.conv1x1(x))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def extract_features(self, x):
        """Utilisé pour la visualisation des feature maps."""
        out = F.relu(self.conv1(x))
        return out

class SimpleMLPForImages(nn.Module):
    def __init__(self):
        super(SimpleMLPForImages, self).__init__()
        self.fc1 = nn.Linear(28*28, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 10)
        
    def forward(self, x):
        x = x.view(-1, 28*28)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# =====================================================================
# 6 & 8. Entraînement et Comparaison (MLP vs CNN)
# =====================================================================
def train_and_eval(model, train_loader, test_loader, epochs=3, device='cpu', name="Model"):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f"\n--- Entraînement de {name} ---")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f}")
        
    # Evaluation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    acc = 100 * correct / total
    print(f"Précision de {name} sur le set de test : {acc:.2f}%")
    return model

# =====================================================================
# 7. Visualisation des Feature Maps
# =====================================================================
def visualize_feature_maps(model, test_loader, device):
    import os
    model.eval()
    dataiter = iter(test_loader)
    images, _ = next(dataiter)
    img = images[0].unsqueeze(0).to(device) # Prendre 1 image
    
    with torch.no_grad():
        feature_maps = model.extract_features(img).squeeze(0).cpu()
        
    fig, axes = plt.subplots(1, 6, figsize=(15, 3))
    for i in range(6):
        axes[i].imshow(feature_maps[i].numpy(), cmap='viridis')
        axes[i].axis('off')
        axes[i].set_title(f'Filtre {i+1}')
    plt.suptitle("Cartes de caractéristiques (Conv1)")
    os.makedirs('figures', exist_ok=True)
    plt.savefig(os.path.join('figures', 'feature_maps.png'))
    print("Visualisation des feature maps sauvegardée dans 'figures/feature_maps.png'.")

if __name__ == "__main__":
    verify_manual_implementations()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_fashion_mnist_dataloaders()
    
    # Entraînement CNN standard (LeNet)
    cnn_model = LeNetVariant(use_1x1=False, pool_type='max')
    cnn_model = train_and_eval(cnn_model, train_loader, test_loader, epochs=3, device=device, name="CNN (LeNet)")
    
    visualize_feature_maps(cnn_model, test_loader, device)
    
    # Entraînement MLP pour comparaison
    mlp_model = SimpleMLPForImages()
    train_and_eval(mlp_model, train_loader, test_loader, epochs=3, device=device, name="MLP Simple")
