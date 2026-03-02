import cv2
import numpy as np

input_path  = "dress.png"
output_path = "dress_red_lab_blend.png"

img   = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
bgr   = img[:, :, :3]
alpha = img[:, :, 3]

# --- 1. Маска ткани ---
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
lower = np.array([85, 20, 20])
upper = np.array([140, 255, 255])
mask  = cv2.inRange(hsv, lower, upper).astype(np.float32) / 255.0
mask  = cv2.GaussianBlur(mask, (9,9), 0)

# --- 2. LAB ---
lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
L, A, B = cv2.split(lab)

# --- 3. Целевой цвет (красный) ---
target_bgr = np.uint8([[[80, 20, 200]]])  # можно менять
target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
_, A_t, B_t = cv2.split(target_lab)

# нейтральная точка LAB
A_neutral = 128
B_neutral = 128

# --- 4. Нормализация яркости ---
L_norm = L / 255.0
shadow_weight = 1.2 - L_norm
shadow_weight = np.clip(shadow_weight, 0.4, 1.2)

# --- 5. Исходная насыщенность ткани ---
color_strength = np.sqrt((A - 128)**2 + (B - 128)**2)
color_strength_norm = color_strength / np.max(color_strength + 1e-5)

# --- 6. Финальный коэффициент ---
blend_strength = mask * shadow_weight * (0.6 + 0.4 * color_strength_norm)

# --- 7. LAB color blending ---
A_new = A + (A_t - A_neutral) * blend_strength
B_new = B + (B_t - B_neutral) * blend_strength

A_new = np.clip(A_new, 0, 255)
B_new = np.clip(B_new, 0, 255)

lab_out = cv2.merge([L, A_new, B_new]).astype(np.uint8)
bgr_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)

result = np.dstack([bgr_out, alpha])
cv2.imwrite(output_path, result)

print("Готово:", output_path)