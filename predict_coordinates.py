import os
import random
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from torchvision.models import efficientnet_b0

class IndependentPatchNormalize:
    """Нормализует каждый тайл независимо (чтобы убрать подсказки по яркости)"""
    def __init__(self, eps=1e-5):
        self.eps = eps

    def __call__(self, tensor):
        for c in range(tensor.size(0)):
            m = tensor[c].mean()
            s = tensor[c].std()
            # epsilon для защиты от деления на сверхмалые числа
            tensor[c] = (tensor[c] - m) / (s + self.eps)
        return tensor

class CoordinateDataset(Dataset):
    def __init__(self, image_folder, transform=None):
        self.dataset = datasets.ImageFolder(image_folder)
        
        self.base_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(225)
        ])
        
        self.patch_transform = transforms.Compose([
            transforms.RandomCrop(64),
            transforms.RandomApply([transforms.ColorJitter(0.5, 0.5, 0.5, 0.2)], p=0.7),
            transforms.RandomGrayscale(p=0.3),
            transforms.ToTensor(),
            IndependentPatchNormalize()
        ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx] 
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        img = self.base_transform(img)
        
        patches = []
        cell_size = 75 
        
        # 3x3 (Истинный порядок 0, 1, 2... 8)
        for i in range(3):
            for j in range(3):
                left, upper = j * cell_size, i * cell_size
                cell = img.crop((left, upper, left + cell_size, upper + cell_size))
                patch = self.patch_transform(cell)
                patches.append(patch)
        
        # Случайный порядок
        order = list(range(9))
        random.shuffle(order)
        
        # Перемешиваем патчи согласно новому порядку
        shuffled_patches = [patches[p] for p in order]
        stacked_patches = torch.stack(shuffled_patches, dim=0)
        
        # Метки - это истинные позиции патчей. 
        # Если первый перетасованный патч был взят с позиции 5, его метка = 5.
        labels = torch.tensor(order, dtype=torch.long)
        
        return stacked_patches, labels

class CoordinatePredictorNetwork(nn.Module):
    def __init__(self):
        super(CoordinatePredictorNetwork, self).__init__()
        
        # 1. Тело (Backbone)
        self.backbone = efficientnet_b0(weights=None)
        self.feature_extractor = nn.Sequential(
            self.backbone.features,
            self.backbone.avgpool,
            nn.Flatten()
        )
        
        # 2. Bottleneck: Сжатие фичей каждого патча независимо
        self.bottleneck = nn.Sequential(
            nn.Linear(1280, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )
        
        # 3. Голова: Финальная классификация
        self.fc = nn.Sequential(
            nn.Linear(9 * 256, 512),
            nn.BatchNorm1d(512), # Адаптировано под 512
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, 81) 
        )

    def forward(self, x):
        B, N, C, H, W = x.size()
        
        # фичи всех 9 патчей
        x = x.view(B * N, C, H, W)
        features = self.feature_extractor(x) # [B*9, 1280]
        
        # Сжимаем
        compact_features = self.bottleneck(features) # [B*9, 256]
        
        # Склеиваем
        compact_features = compact_features.view(B, N * 256) # [B, 2304]
        
        # Предсказываем
        out = self.fc(compact_features) # [B, 81]
        
        return out.view(B, N, N) # [B, 9, 9]

# ==========================================
# 3. Основной тренировочный цикл
# ==========================================
def main():
    BATCH_SIZE = 64
    EPOCHS = 50
    LR = 1e-3
    PATIENCE = 10
    NUM_WORKERS = 8
    print(f"NUM_WORKERS={NUM_WORKERS}")
    
    TRAIN_DIR = "./imagenet/ILSVRC/Data/CLS-LOC/train" 
    VAL_DIR = "./imagenet/ILSVRC/Data/CLS-LOC/val"
    WEIGHTS_DIR = "weights2"
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    # Загрузка датасетов (БЕЗ перестановок Хэмминга)
    print("Загрузка датасетов")
    train_dataset = CoordinateDataset(image_folder=TRAIN_DIR)
    val_dataset = CoordinateDataset(image_folder=VAL_DIR)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=True)

    # Модель и утилиты
    model = CoordinatePredictorNetwork().to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Всего параметров: {total_params:,}")
    print(f"Обучаемых параметров: {trainable_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda')

    best_val_acc = 0.0
    epochs_no_improve = 0

    print("\nСтарт обучения (Предсказание координат)")
    for epoch in range(EPOCHS):
        # -- TRAIN --
        model.train()
        running_loss = 0.0
        correct, total = 0, 0
        
        train_bar = tqdm(train_loader, desc=f"Обучение: Эпоха {epoch+1}/{EPOCHS}")
        for i, (images, labels) in enumerate(train_bar):
            # images: [B, 9, 3, 64, 64]
            # labels: [B, 9]
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(images) # Выход: [B, 9, 9]
                
                # CrossEntropy ожидает [N, Classes] и [N]. Вытягиваем тензоры в ленту.
                outputs_flat = outputs.view(-1, 9) # Стало [B*9, 9]
                labels_flat = labels.view(-1)      # Стало [B*9]
                
                loss = criterion(outputs_flat, labels_flat)
            
            scaler.scale(loss).backward()
            # добавил 2 строки кода:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            # Статистика
            running_loss += loss.item()
            _, predicted = outputs_flat.max(1)
            total += labels_flat.size(0)
            correct += predicted.eq(labels_flat).sum().item()
            
            # i начинается с 0, поэтому делим на (i + 1)
            current_avg_loss = running_loss / (i + 1)
            current_acc = 100. * correct / total
            
            train_bar.set_postfix({
                'Loss': f'{current_avg_loss:.4f}', 
                'Patch Acc': f'{current_acc:.2f}%'
            })
            
        # -- VAL --
        model.eval()
        val_loss = 0.0
        val_correct, val_total = 0, 0
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Валидация: Эпоха {epoch+1}/{EPOCHS}")
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    outputs_flat = outputs.view(-1, 9)
                    labels_flat = labels.view(-1)
                    loss = criterion(outputs_flat, labels_flat)
                    
                val_loss += loss.item()
                _, predicted = outputs_flat.max(1)
                val_total += labels_flat.size(0)
                val_correct += predicted.eq(labels_flat).sum().item()
                
        val_acc = (val_correct / val_total) * 100
        print(f"Итог эпохи {epoch+1}: Train Patch Acc = {100.*correct/total:.2f}%, Val Patch Acc = {val_acc:.2f}%\n")
        
        scheduler.step()
        
        # -- EARLY STOPPING & SAVING --
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            save_path = os.path.join(WEIGHTS_DIR, "coord_effnet_best.pth")
            torch.save(model.state_dict(), save_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"Сработал Early Stopping. Обучение завершено.")
                break


if __name__ == "__main__":
    main()