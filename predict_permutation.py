import os
import random
import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets
from torchvision.models import efficientnet_b0
import torchvision.transforms.functional as TF

# 1. Генерация перестановок (Алгоритм Хэмминга)
def generate_permutations(num_classes=100, num_patches=9, save_path="data/permutations.npy"):
    if os.path.exists(save_path):
        print(f"Файл перестановок найден по пути {save_path}. Загрузка")
        return np.load(save_path)

    np.random.seed(42)
    print("Генерация пула перестановок")
    pool_size = 100000
    pool = np.array([np.random.permutation(num_patches) for _ in range(pool_size)])
    pool = np.unique(pool, axis=0) 
    
    selected = [pool[0]] 
    pool = np.delete(pool, 0, axis=0) 
    
    print(f"Отбор {num_classes} максимально непохожих перестановок")
    for _ in tqdm(range(num_classes - 1)):
        agreements = np.array([np.sum(pool == sel, axis=1) for sel in selected])
        max_agreements = np.max(agreements, axis=0)
        best_idx = np.argmin(max_agreements)
        
        selected.append(pool[best_idx])
        pool = np.delete(pool, best_idx, axis=0)
        
    selected = np.array(selected)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, selected)
    print(f"Готово. {num_classes} перестановок сохранено в {save_path}\n")
    
    return selected

# 2. Кастомные трансформации и Датасет
class IndependentPatchNormalize:
    """Нормализует каждый тайл независимо (чтобы убрать подсказки по яркости)"""
    def __init__(self, eps=1e-5):
        self.eps = eps

    def __call__(self, tensor):
        for c in range(tensor.size(0)):
            m = tensor[c].mean()
            s = tensor[c].std()
            tensor[c] = (tensor[c] - m) / (s + self.eps)
        return tensor

class SpatialColorJitter:
    """Пространственный сдвиг каналов R, G, B для борьбы с хроматической аберрацией"""
    def __init__(self, max_shift=2):
        self.max_shift = max_shift

    def __call__(self, img):
        # img - это PIL Image или Tensor. Проще работать с Tensor (C, H, W)
        if not isinstance(img, torch.Tensor):
            img = TF.to_tensor(img)
            
        c, h, w = img.size()
        if c != 3:
            return img
            
        # Пустой тензор для результата
        jittered_img = torch.zeros_like(img)
        
        for i in range(3): # Для каждого канала (R, G, B)
            dx = random.randint(-self.max_shift, self.max_shift)
            dy = random.randint(-self.max_shift, self.max_shift)
            
            # сдвиг канала
            # roll для циклического сдвига, или pad/crop для черного фона
            # Roll проще и быстрее, для small shift разница минимальна
            jittered_img[i] = torch.roll(img[i], shifts=(dy, dx), dims=(0, 1))
            
        return jittered_img

class JigsawDataset(Dataset):
    def __init__(self, image_folder, permutations, transform=None):
        self.dataset = datasets.ImageFolder(image_folder)
        self.permutations = permutations
        self.num_classes = len(permutations)
        
        self.base_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(225)
        ])
        
        self.patch_transform = transforms.Compose([
            transforms.RandomCrop(64),
            transforms.RandomApply([transforms.ColorJitter(0.5, 0.5, 0.5, 0.2)], p=0.7),
            transforms.ToTensor(),             # Перевод в тензор
            SpatialColorJitter(max_shift=2),   # Пространственный сдвиг каналов
            transforms.RandomGrayscale(p=0.3), # Обесвечиваем (тензоры он тоже умеет)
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
        
        for i in range(3):
            for j in range(3):
                left, upper = j * cell_size, i * cell_size
                cell = img.crop((left, upper, left + cell_size, upper + cell_size))
                patch = self.patch_transform(cell)
                patches.append(patch)
        
        # Случайный класс перестановки
        perm_idx = random.randint(0, self.num_classes - 1)
        permutation = self.permutations[perm_idx]
        
        shuffled_patches = [patches[p] for p in permutation]
        stacked_patches = torch.stack(shuffled_patches, dim=0)
        
        return stacked_patches, perm_idx

# 3. Архитектура сети (EfficientNet-B0 Backbone)
class JigsawEfficientNet(nn.Module):
    def __init__(self, num_classes=100):
        super(JigsawEfficientNet, self).__init__()
        
        self.backbone = efficientnet_b0(weights=None)
        
        self.feature_extractor = nn.Sequential(
            self.backbone.features,
            self.backbone.avgpool,
            nn.Flatten()
        )
        
        # Bottleneck: Сжатие фичей каждого патча независимо
        self.bottleneck = nn.Sequential(
            nn.Linear(1280, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )
        
        # Голова классификатора
        self.fc = nn.Sequential(
            nn.Linear(9 * 256, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        B, N, C, H, W = x.size()
        
        # Фичи всех 9 патчей
        x = x.view(B * N, C, H, W)
        features = self.feature_extractor(x) # [B*9, 1280]
        
        # Сжимаем
        compact_features = self.bottleneck(features) # [B*9, 256]
        
        # Склеиваем
        compact_features = compact_features.view(B, N * 256) # [B, 2304]
        
        # Предсказываем класс
        out = self.fc(compact_features) # [B, 100]
        
        return out

# 4. Основной тренировочный цикл
def main():
    # ---- НАСТРОЙКИ ----
    NUM_CLASSES = 100
    BATCH_SIZE = 64
    EPOCHS = 50
    LR = 1e-3
    PATIENCE = 10            
    NUM_WORKERS = 8
    
    TRAIN_DIR = "./imagenet/ILSVRC/Data/CLS-LOC/train" 
    VAL_DIR = "./imagenet/ILSVRC/Data/CLS-LOC/val"
    WEIGHTS_DIR = "weights"
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    permutations = generate_permutations(num_classes=NUM_CLASSES)
    
    print("Загрузка датасетов")
    train_dataset = JigsawDataset(image_folder=TRAIN_DIR, permutations=permutations)
    val_dataset = JigsawDataset(image_folder=VAL_DIR, permutations=permutations)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=True)

    model = JigsawEfficientNet(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    
    # AdamW, как и в первом скрипте, для честного сравнения
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    scaler = torch.amp.GradScaler('cuda')

    best_val_acc = 0.0
    epochs_no_improve = 0

    print("\nСтарт обучения (Классификация перестановок)")
    for epoch in range(EPOCHS):
        # -- TRAIN --
        model.train()
        running_loss = 0.0
        correct, total = 0, 0
        
        train_bar = tqdm(train_loader, desc=f"Обучение: Эпоха {epoch+1}/{EPOCHS}")
        for i, (images, labels) in enumerate(train_bar):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            
            # Клиппинг градиентов перед шагом
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            current_avg_loss = running_loss / (i + 1)
            current_acc = 100. * correct / total
            current_lr = scheduler.get_last_lr()[0]
            
            train_bar.set_postfix({
                'Loss': f'{current_avg_loss:.4f}', 
                'Puzzle Acc': f'{current_acc:.2f}%'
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
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_acc = (val_correct / val_total) * 100
        print(f"Итог эпохи {epoch+1}: Train Puzzle Acc = {100.*correct/total:.2f}%, Val Puzzle Acc = {val_acc:.2f}%\n")
        
        scheduler.step()
        
        # -- EARLY STOPPING & SAVING --
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            save_path = os.path.join(WEIGHTS_DIR, "jigsaw_effnet_best.pth")
            torch.save(model.state_dict(), save_path)
            print(f"--> Сохранена лучшая модель! (Val Puzzle Acc: {best_val_acc:.2f}%)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"Сработал Early Stopping. Обучение завершено.")
                break

if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn', force=True)
    main()