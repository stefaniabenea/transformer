import torch
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from dataset import NumberWordDataset, generate_data, collate_fn, input2idx, target2idx, decode_target,idx2input, trim_sequence
from models import TransformerModel

def evaluate(model, data_loader, device, criterion, print_samples=2):
    model.eval()
    total_tokens = 0
    correct_tokens = 0
    total_loss = 0
    examples_shown = 0
    
    with torch.no_grad():
        for i, (src, tgt) in enumerate(data_loader):
            src = src.to(device)
            tgt = tgt.to(device)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            outputs = model(src, tgt_input)  
            outputs = outputs.reshape(-1, outputs.size(-1))
            tgt_output = tgt_output.reshape(-1)

            loss = criterion(outputs, tgt_output)
            total_loss += loss.item()

            preds = outputs.argmax(dim=-1)   
            mask = (tgt_output != 0)
            correct = (preds == tgt_output) & mask
            
            correct_tokens += correct.sum().item()
            total_tokens += mask.sum().item()

           
            if examples_shown < 5:
                for i in range(min(3, src.size(0))):
                    input_chars = [idx2input[idx.item()] for idx in src[i] if idx.item() != 0]
                    target_tokens = tgt[i].tolist()
                    pred_tokens = preds[i].tolist()

                    pred_words = decode_target(pred_tokens if isinstance(pred_tokens, list) else [pred_tokens])
                    target_words = decode_target(target_tokens if isinstance(target_tokens, list) else [target_tokens])


                    print("Input chars:", input_chars)
                    print("Predicted words:", pred_words)
                    print("Target words:", target_words)
                    print("-" * 40)

                    examples_shown += 1
                    if examples_shown >= 5:
                        break

    avg_loss = total_loss / len(data_loader)           
    accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0
    model.train()
    return avg_loss, accuracy*100

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    input_vocab_size = len(input2idx)
    target_vocab_size = len(target2idx)
    num_samples = 60000
    
    full_dataset = NumberWordDataset(generate_data(num_samples=num_samples, max_len=6))
    
    
    train_size = int(0.9*num_samples)
    valid_size = len(full_dataset) - train_size
    train_dataset, valid_dataset = random_split(full_dataset, [train_size, valid_size])
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)
    
    model = TransformerModel(
        input_vocab_size=input_vocab_size,
        target_vocab_size=target_vocab_size,
        embed_size=128,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        forward_expansion=2,
        dropout=0.1,
        max_len=5000
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    num_epochs = 40
    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct_tokens = 0
        total_tokens = 0

        for src, tgt in train_loader:
            src = src.to(device)
            tgt = tgt.to(device)
            
            optimizer.zero_grad()
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            outputs = model(src, tgt_input)
            
            outputs = outputs.reshape(-1, outputs.size(-1))
            tgt_output = tgt_output.reshape(-1)
            
            loss = criterion(outputs, tgt_output)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = outputs.argmax(dim=-1)   
            mask = (tgt_output != 0)
            correct = (preds == tgt_output) & mask
            
            correct_tokens += correct.sum().item()
            total_tokens += mask.sum().item()
        
        avg_train_loss = total_loss / len(train_loader)
        accuracy_train = 100* correct_tokens / total_tokens if total_tokens > 0 else 0
        avg_val_loss, accuracy_val = evaluate(model, valid_loader, device, criterion)
        
        
        
        train_losses.append(avg_train_loss)
        train_accuracies.append(accuracy_train)
        val_losses.append(avg_val_loss)
        val_accuracies.append(accuracy_val)
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Train Acc: {accuracy_train:.2f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {accuracy_val:.2f}")
    
    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curves')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(train_accuracies, label='Train Accuracy')
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy Curves')
    plt.legend()

    plt.show()
    torch.save(model.state_dict(), "transformer_model.pth")
if __name__ == "__main__":
    train()
    
