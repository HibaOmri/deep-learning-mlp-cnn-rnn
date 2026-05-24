import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
from collections import Counter

# =====================================================================
# 1 & 6. Préparation des données (Prédiction du prochain token)
# =====================================================================
# Corpus textuel simple pour démonstration rapide
text_data = "le deep learning adapte ses architectures a la structure des donnees tabulaires images et sequentielles. " * 5

# Tokenisation au niveau des caractères (plus simple et rapide pour l'exemple)
chars = tuple(set(text_data))
int2char = dict(enumerate(chars))
char2int = {ch: ii for ii, ch in int2char.items()}
encoded = np.array([char2int[ch] for ch in text_data])

def get_batches(arr, batch_size, seq_length):
    batch_size_total = batch_size * seq_length
    n_batches = len(arr) // batch_size_total
    arr = arr[:n_batches * batch_size_total]
    arr = arr.reshape((batch_size, -1))
    for n in range(0, arr.shape[1], seq_length):
        x = arr[:, n:n+seq_length]
        y = np.zeros_like(x)
        try:
            y[:, :-1], y[:, -1] = x[:, 1:], arr[:, n+seq_length]
        except IndexError:
            y[:, :-1], y[:, -1] = x[:, 1:], arr[:, 0]
        yield x, y

# =====================================================================
# 3 & 4. Modèles (RNN, LSTM, GRU)
# =====================================================================
class CharModel(nn.Module):
    def __init__(self, tokens, hidden_size=128, num_layers=2, model_type='RNN'):
        super(CharModel, self).__init__()
        self.chars = tokens
        self.vocab_size = len(tokens)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.model_type = model_type
        
        self.embedding = nn.Embedding(self.vocab_size, hidden_size)
        
        if model_type == 'RNN':
            self.rnn = nn.RNN(hidden_size, hidden_size, num_layers, batch_first=True)
        elif model_type == 'LSTM':
            self.rnn = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        elif model_type == 'GRU':
            self.rnn = nn.GRU(hidden_size, hidden_size, num_layers, batch_first=True)
            
        self.fc = nn.Linear(hidden_size, self.vocab_size)

    def forward(self, x, hidden):
        embeds = self.embedding(x)
        out, hidden = self.rnn(embeds, hidden)
        out = out.contiguous().view(-1, self.hidden_size)
        out = self.fc(out)
        return out, hidden

    def init_hidden(self, batch_size):
        weight = next(self.parameters()).data
        if self.model_type == 'LSTM':
            return (weight.new(self.num_layers, batch_size, self.hidden_size).zero_(),
                    weight.new(self.num_layers, batch_size, self.hidden_size).zero_())
        else:
            return weight.new(self.num_layers, batch_size, self.hidden_size).zero_()

# =====================================================================
# 5. Entraînement (BPTT, Gradient Clipping, Perplexité)
# =====================================================================
def train_model(model, data, epochs=10, batch_size=10, seq_length=15, lr=0.005, clip=5):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    epoch_losses = []
    
    print(f"\n--- Entraînement Modèle : {model.model_type} ---")
    for epoch in range(epochs):
        h = model.init_hidden(batch_size)
        total_loss = 0
        n_batches = 0
        
        for x, y in get_batches(data, batch_size, seq_length):
            x, y = torch.from_numpy(x), torch.from_numpy(y)
            
            # Détacher le hidden state (truncated BPTT)
            if model.model_type == 'LSTM':
                h = tuple([each.data for each in h])
            else:
                h = h.data
                
            model.zero_grad()
            output, h = model(x, h)
            loss = criterion(output, y.view(-1).long())
            loss.backward()
            
            # Gradient Clipping
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
            
        avg_loss = total_loss / n_batches
        epoch_losses.append(avg_loss)
        perplexity = math.exp(avg_loss)
        print(f"Epoch: {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Perplexité: {perplexity:.4f}")
        
    return epoch_losses

# =====================================================================
# 7 & 8. Seq2Seq (Encodeur-Décodeur) & Stratégies de Décodage
# =====================================================================
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim)
        
    def forward(self, src):
        # src = [src_len, batch_size]
        embedded = self.embedding(src)
        outputs, hidden = self.rnn(embedded)
        return hidden

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim)
        self.fc_out = nn.Linear(hid_dim, output_dim)
        
    def forward(self, input, hidden):
        # input = [batch_size] -> [1, batch_size]
        input = input.unsqueeze(0)
        embedded = self.embedding(input)
        output, hidden = self.rnn(embedded, hidden)
        prediction = self.fc_out(output.squeeze(0))
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        
    def forward(self, src, trg, teacher_forcing_ratio = 0.5):
        trg_len = trg.shape[0]
        batch_size = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        outputs = torch.zeros(trg_len, batch_size, trg_vocab_size).to(self.device)
        hidden = self.encoder(src)
        
        input = trg[0,:] # <sos> token
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden)
            outputs[t] = output
            top1 = output.argmax(1) # Décodage Glouton (Greedy)
            
            # Teacher forcing
            input = trg[t] if torch.rand(1).item() < teacher_forcing_ratio else top1
        return outputs

def greedy_decoding(model, src, max_len, start_token):
    """Implémentation conceptuelle du décodage glouton."""
    model.eval()
    with torch.no_grad():
        hidden = model.encoder(src)
        input = torch.tensor([start_token])
        outputs = []
        for _ in range(max_len):
            output, hidden = model.decoder(input, hidden)
            top1 = output.argmax(1)
            outputs.append(top1.item())
            input = top1
    return outputs

import matplotlib.pyplot as plt

if __name__ == "__main__":
    # Test Modèles Séquentiels (Next Token Prediction)
    print("Début de l'entraînement des modèles RNN/LSTM/GRU (Next Token)...")
    
    all_losses = {}
    for m_type in ['RNN', 'LSTM', 'GRU']:
        net = CharModel(chars, hidden_size=64, num_layers=1, model_type=m_type)
        losses = train_model(net, encoded, epochs=5, batch_size=10, seq_length=20)
        all_losses[m_type] = losses
        
    import os
    os.makedirs('figures', exist_ok=True)
    plt.figure(figsize=(8, 5))
    for m_type, losses in all_losses.items():
        plt.plot(losses, label=f'{m_type} Loss')
    plt.title("Comparaison des pertes (RNN vs LSTM vs GRU)")
    plt.xlabel("Epoques")
    plt.ylabel("Loss (CrossEntropy)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join('figures', 'rnn_loss_curves.png'))
    plt.close()
        
    print("\nL'architecture Seq2Seq avec Encodeur-Décodeur et décodage glouton est définie dans le code.")
