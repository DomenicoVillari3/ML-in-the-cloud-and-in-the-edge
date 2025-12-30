import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import f1_score

def train(model, trainloader, epochs, device, lr=0.001):
    """
    Addestra il modello localmente sul set di dati del client.
    """
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    

    criterion = nn.CrossEntropyLoss()
    model.to(device)
    model.train()

    print(f"Inizio training locale per {epochs} epoche...")
    
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        # tqdm aggiunge una barra di caricamento utile per il debug nei container
        for images, labels in tqdm(trainloader, desc=f"Epoca {epoch+1}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad() #reset gradienti
            outputs = model(images) #forward pass
            loss = criterion(outputs, labels) #calcolo loss
            loss.backward() #backward pass 
            optimizer.step() #aggiorna pesi
            
            running_loss += loss.item() #somma loss per epoca
            _, predicted = torch.max(input=outputs.data, dim=1) #predizioni
            total += labels.size(0) #numero totale esempi
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(trainloader)
        epoch_acc = correct / total
        print(f"Fine Epoca {epoch+1}: Loss {epoch_loss:.4f}, Accuracy {epoch_acc:.4f}")

    return {
        "loss": epoch_loss,
        "accuracy": epoch_acc,
        "num_examples": total
    }

def test(model, testloader, device):
    """
    Valuta il modello localmente 
    """
    criterion = nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    all_preds, all_labels = [], [] # Per F1-Score
    model.to(device)
    model.eval()
    
    #no gradiente durante la valutazione (risparmio memoria,non vogliamo modificare i pesi)
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(input=outputs.data, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item() #conteggio corrette

            # Accumuliamo per F1 (portiamo su CPU e convertiamo in numpy)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    accuracy = correct / total
    # Usiamo 'macro' perché nei dati non-IID vogliamo dare peso uguale a ogni classe
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return loss / len(testloader), accuracy, f1,total