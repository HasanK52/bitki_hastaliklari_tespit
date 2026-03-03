# -*- coding: utf-8 -*-

import os
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from U_2_Net.u2net import U2NET

# MODEL YÜKLEME
model_path = "U_2_Net/saved_models/u2net.pth"
net = U2NET(3, 1)
net.load_state_dict(torch.load(model_path, map_location='cuda'))
net.cuda()
net.eval()

# DÖNÜŞÜM
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((320, 320)),
    transforms.ToTensor()
])

# Ana klasörler
input_root = "dataset/"
output_root = "dataset1/"

def remove_bg(img_path, output_path):
    image = cv2.imread(img_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_tensor = transform(image_rgb).unsqueeze(0).cuda()

    with torch.no_grad():
        d1, _, _, _, _, _, _ = net(image_tensor)
        pred = d1[:, 0, :, :]
        pred = (pred - pred.min()) / (pred.max() - pred.min())
        mask = pred.squeeze().cpu().numpy()
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
        mask = np.expand_dims(mask, axis=2)

        # Arka planı kaldır
        result = image_rgb * mask
        result = result.astype(np.uint8)

        # JPG olarak kaydet
        Image.fromarray(result).save(output_path, format='JPEG')

# Alt klasörleri tara
for root, dirs, files in os.walk(input_root):
    for file in files:
        if file.lower().endswith(".jpg"):
            input_path = os.path.join(root, file)
            relative_path = os.path.relpath(input_path, input_root)
            output_path = os.path.join(output_root, relative_path)

            # Çıkış klasörü varsa yoksa oluştur
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # İşle ve kaydet
            remove_bg(input_path, output_path)

print("Tüm görseller arka plansız şekilde JPG olarak kaydedildi.")
