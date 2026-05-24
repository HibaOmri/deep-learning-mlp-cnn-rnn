import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import copy
import os

# =====================================================================
# 1. & 2. Préparation des données réelles (Breast Cancer)
# =====================================================================
def prepare_data():
    """Charge, nettoie, normalise et sépare les données en Train/Val/Test."""
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    # Séparation : 70% Train, 15% Validation, 15% Test
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp)
    
    # Normalisation (StandardScaler) : très important pour le MLP
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Conversion en tenseurs PyTorch
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    return (X_train_t, y_train_t), (X_val_t, y_val_t), (X_test_t, y_test_t), X.shape[1]

# =====================================================================
# 3. Implémentation de deux versions d'un MLP
# =====================================================================

# Version 1 : nn.Sequential (Idéal pour les architectures linéaires simples)
def create_mlp_sequential(input_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
        nn.Sigmoid()
    )

# Version 2 : Classe personnalisée (Idéal pour des architectures complexes, skip-connections...)
class MLPCustom(nn.Module):
    def __init__(self, input_dim):
        super(MLPCustom, self).__init__()
        self.fc1 = nn.Linear(input_dim, 32)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(32, 16)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Propagation avant (Forward pass)
        out = self.relu1(self.fc1(x))
        out = self.relu2(self.fc2(out))
        out = self.sigmoid(self.fc3(out))
        return out

# =====================================================================
# 4 & 5. Inspection des paramètres et Stratégies d'initialisation
# =====================================================================

def init_weights_gaussian(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.01)
        nn.init.zeros_(m.bias)

def init_weights_constant(m):
    if isinstance(m, nn.Linear):
        nn.init.constant_(m.weight, 0.1)
        nn.init.zeros_(m.bias)

def init_weights_xavier(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)

def inspect_model(model):
    print("\n--- Inspection des paramètres (named_parameters) ---")
    for name, param in model.named_parameters():
        print(f"Nom: {name} | Taille: {list(param.size())} | Requires_grad: {param.requires_grad}")

# =====================================================================
# 6 & 7. Entraînement, Device (CPU/GPU) et Sauvegarde
# =====================================================================

def train_model(model, train_data, val_data, init_func, epochs=100, lr=0.01, device='cpu'):
    # Application de l'initialisation
    model.apply(init_func)
    model.to(device)
    
    X_train, y_train = train_data[0].to(device), train_data[1].to(device)
    X_val, y_val = val_data[0].to(device), val_data[1].to(device)
    
    criterion = nn.BCELoss() # Binary Cross Entropy car classification binaire
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_loss = float('inf')
    best_model_weights = None
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        model.train()
        
        # Propagation avant
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        
        # Rétropropagation et optimisation (Gradient)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            v_loss = criterion(val_outputs, y_val)
            val_losses.append(v_loss.item())
            
            # Sauvegarde du meilleur modèle
            if v_loss.item() < best_loss:
                best_loss = v_loss.item()
                best_model_weights = copy.deepcopy(model.state_dict())
                
    # Rechargement du meilleur modèle
    model.load_state_dict(best_model_weights)
    
    # Génération de la courbe d'apprentissage
    os.makedirs('figures', exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title("Courbe d'apprentissage du MLP")
    plt.xlabel("Epoques")
    plt.ylabel("Loss (BCE)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join('figures', 'mlp_loss_curve.png'))
    plt.close()
    
    return model, train_losses, val_losses

# =====================================================================
# 8. Évaluation des performances
# =====================================================================

def evaluate_model(model, test_data, device='cpu'):
    model.eval()
    X_test, y_test = test_data[0].to(device), test_data[1].to(device)
    
    with torch.no_grad():
        predictions_prob = model(X_test)
        predictions = (predictions_prob >= 0.5).float()
        
    y_true = y_test.cpu().numpy()
    y_pred = predictions.cpu().numpy()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\nPerformances sur l'ensemble de test :")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    
    os.makedirs('figures', exist_ok=True)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Matrice de Confusion")
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.savefig(os.path.join('figures', 'confusion_matrix_mlp.png'))
    plt.close()

if __name__ == "__main__":
    # Détection du Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device utilisé : {device}")
    
    # 1. Préparation
    train_data, val_data, test_data, input_dim = prepare_data()
    
    # 2. Création du modèle Custom
    model = MLPCustom(input_dim)
    inspect_model(model)
    
    # 3. Test des initialisations
    print("\n--- Entraînement avec initialisation Xavier ---")
    best_model, t_loss, v_loss = train_model(model, train_data, val_data, init_weights_xavier, device=device)
    
    # Sauvegarde sur le disque
    torch.save(best_model.state_dict(), 'best_mlp_model.pth')
    print("\nModèle sauvegardé sous 'best_mlp_model.pth'.")
    
    # Rechargement (Vérification)
    loaded_model = MLPCustom(input_dim)
    loaded_model.load_state_dict(torch.load('best_mlp_model.pth'))
    loaded_model.to(device)
    
    # 4. Évaluation finale
    evaluate_model(loaded_model, test_data, device)
