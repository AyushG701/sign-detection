import cv2
import time
import os

save_folder = "dataset"
os.makedirs(save_folder, exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Starting photo capture...")

for i in range(1, 15):
    ret, frame = cap.read()
    
    if ret:
        filename = os.path.join(save_folder, f"Z_{i:02d}.jpg")
        cv2.imwrite(filename, frame)
        print(f"Captured photo {i}/14 → {filename}")
    else:
        print(f"Failed to capture photo {i}")
    
    if i < 15:
        time.sleep(2)

cap.release()
cv2.destroyAllWindows()

print("saved")