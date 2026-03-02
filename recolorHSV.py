import cv2
import numpy as np

input_path  = "dress.png"
output_path = "dress_red_better.png"

img   = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
bgr   = img[:, :, :3]
alpha = img[:, :, 3]

hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

# Диапазон голубого
lower = np.array([85,  20, 20])
upper = np.array([140, 255, 255])
mask  = cv2.inRange(hsv, lower, upper)

# --- вычисляем средний Hue платья ---
mean_hue = int(np.mean(hsv[:, :, 0][mask > 0]))

# Целевой hue для красивого тёплого красного
target_hue = 2  # немного теплее чем 0

# вычисляем сдвиг
shift = target_hue - mean_hue

hsv_out = hsv.copy()

# --- делаем Hue shift ---
h_channel = hsv[:, :, 0].astype(int)
h_channel = np.where(mask > 0, (h_channel + shift) % 180, h_channel)

hsv_out[:, :, 0] = h_channel.astype(np.uint8)

# чуть усиливаем насыщенность, но аккуратно
s_channel = hsv[:, :, 1].astype(int)
s_channel = np.where(mask > 0,
                     np.clip(s_channel * 1.15, 0, 255),
                     s_channel)

hsv_out[:, :, 1] = s_channel.astype(np.uint8)

bgr_out = cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)
result  = np.dstack([bgr_out, alpha])

cv2.imwrite(output_path, result)
print("Готово:", output_path)