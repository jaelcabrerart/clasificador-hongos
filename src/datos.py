from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

MEDIA = [0.485, 0.456, 0.406]  # Normalización de ImageNet
DESV = [0.229, 0.224, 0.225]


def transformaciones(img_size=224):
    entrenamiento = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        T.ToTensor(),
        T.Normalize(MEDIA, DESV),
    ])

    evaluacion = T.Compose([
        T.Resize(int(img_size * 1.14)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(MEDIA, DESV),
    ])

    return entrenamiento, evaluacion


class HongosDataset(Dataset):
    def __init__(self, df, clase_a_id, transform):
        self.rutas = df['ruta_abs'].tolist()
        self.etiquetas = [clase_a_id[c] for c in df['clase']]
        self.transform = transform

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        img = Image.open(self.rutas[i]).convert('RGB')
        return self.transform(img), self.etiquetas[i]
