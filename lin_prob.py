import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torchvision.models import efficientnet_b0
from tqdm import tqdm

# ==========================================
# 1. Модель с АДАПТЕРОМ (Решение проблемы сдвига распределения)
# ==========================================
class FastLinearProbe(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        # 1. Чистый бэкбон без предобученных весов ImageNet
        self.backbone = efficientnet_b0(weights=None)
        self.backbone.classifier = nn.Identity() # Удаляем стандартную голову
        
        # 2. АДАПТЕР: Ключевое решение! 
        # affine=True означает, что слой выучит свои gamma (scale) и beta (shift),
        # чтобы выровнять "сломанные" признаки бэкбона под новую голову.
        self.adapter = nn.BatchNorm1d(1280, affine=True)
        
        # 3. Новая голова для 1000 классов ImageNet (инициализируется случайно)
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.backbone(x)    # [B, 1280] -> "Сырые" признаки из замороженного бэкбона
        x = self.adapter(x)     # [B, 1280] -> Выровненное распределение
        x = self.fc(x)          # [B, 1000] -> Логиты классов
        return x

# ==========================================
# 2. Хирургическая загрузка весов
# ==========================================
def load_backbone_weights(model, ckpt_path, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Чекпоинт не найден по пути: {ckpt_path}\nПроверь имя файла!")
    
    print(f"Загрузка весов из: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device)
    
    # Отбираем только веса бэкбона и убираем префикс "backbone."
    backbone_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items() if k.startswith("backbone.")}
    
    if len(backbone_dict) == 0:
        raise RuntimeError("Критическая ошибка: В файле весов не найдено слоев с префиксом 'backbone'!")
        
    # strict=False позволяет игнорировать отсутствие ключей старой головы (fc, bottleneck и т.д.)
    model.backbone.load_state_dict(backbone_dict, strict=False)
    print(f"Успешно загружено {len(backbone_dict)} слоев бэкбона.")

# ==========================================
# 3. Тренировочный цикл
# ==========================================
def main():
    # ВНИМАНИЕ: Убедись, что этот путь указывает на твой ЛУЧШИЙ чекпоинт от Jigsaw!
    # Если твой файл называется иначе (например, jigsaw_tinycnn_best.pth), измени эту строку.
    CKPT_PATH = "weights/jigsaw_effnet_best.pth" 
    
    BATCH_SIZE = 256
    EPOCHS = 10
    LR = 0.05
    NUM_WORKERS = 8
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")
    if torch.cuda.is_available():
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    # 1. Инициализируем модель
    model = FastLinearProbe(num_classes=1000).to(device)
    
    # 2. Загружаем веса
    load_backbone_weights(model, CKPT_PATH, device)
    
    # 3. НАМЕРТВО ЗАМОРАЖИВАЕМ бэкбон (для скорости и сохранения знаний)
    for param in model.backbone.parameters():
        param.requires_grad = False
        
    # 4. Оптимизатор учит ТОЛЬКО адаптер и новую голову
    optimizer = optim.SGD([
        {'params': model.adapter.parameters(), 'lr': LR},
        {'params': model.fc.parameters(), 'lr': LR}
    ], momentum=0.9, weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda')
    
    # 5. Стандартные трансформы ImageNet (224x224)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    TRAIN_DIR = r"..\ILSVRC\Data\CLS-LOC\train"
    VAL_DIR = r"..\ILSVRC\Data\CLS-LOC\val"
    
    print("Загрузка датасетов ImageNet...")
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=val_tf)
    
    # persistent_workers=True ускоряет загрузку между эпохами
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
    
    os.makedirs("weights_probe", exist_ok=True)
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        # --- TRAIN ---
        # Бэкбон в eval (фиксируем BatchNorm), а адаптер и голова в train
        model.backbone.eval()
        model.adapter.train()
        model.fc.train()    
        
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                out = model(imgs)
                loss = criterion(out, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            _, pred = out.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
            
            # Нормализация loss для отображения
            avg_loss = running_loss / (total / BATCH_SIZE)
            pbar.set_postfix(Loss=f'{avg_loss:.4f}', Acc=f'{100.*correct/total:.2f}%')
            
        # --- VAL ---
        model.eval() # всю модель в eval для валидации
        val_correct, val_total = 0, 0
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                _, pred = out.max(1)
                val_total += labels.size(0)
                val_correct += pred.eq(labels).sum().item()
                
        val_acc = 100. * val_correct / val_total
        print(f"\nИтог Epoch {epoch+1} | Val Acc: {val_acc:.2f}%\n")
        
        scheduler.step()
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = "weights_probe/probe_best_with_adapter.pth"
            torch.save(model.state_dict(), save_path)
            print(f"Сохранена лучшая модель ({best_acc:.2f}%) в {save_path}\n")

if __name__ == "__main__":
    # Фикс для мультипроцессорности в Windows
    import torch.multiprocessing
    torch.multiprocessing.set_start_method('spawn', force=True)
    main()