import cv2
import time
import numpy as np

# 1. Camera start karein
cap = cv2.VideoCapture(0)
time.sleep(2) # Camera ko stabilise hone ka time dein

background = 0

# 2. Background capture (2 seconds ke liye background save karein)
for i in range(60):
    ret, background = cap.read()
# Horizontal flip taaki mirror image bane
background = np.flip(background, axis=1)

while(cap.isOpened()):
    ret, img = cap.read()
    if not ret:
        break
    
    img = np.flip(img, axis=1)
    
    # BGR (Blue-Green-Red) se HSV (Hue-Saturation-Value) mein convert karein
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 3. Red colour range define karein (Chaadar ka rang)
    lower_red = np.array([0, 120, 70])
    upper_red = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red, upper_red)

    lower_red = np.array([170, 120, 70])
    upper_red = np.array([180, 255, 255])
    mask2 = cv2.inRange(hsv, lower_red, upper_red)

    # Dono masks ko jodein
    mask = mask1 + mask2

    # Noise hatane ke liye (Morphology)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3,3),np.uint8))

    # Mask ko ulta karein (Chaadar ke alawa baaki sab kuch)
    mask_inv = cv2.bitwise_not(mask)

    # 4. Background aur Foreground ko merge karna
    # Chaadar wale hisse mein background dikhega
    res1 = cv2.bitwise_and(background, background, mask=mask)
    # Aapke baaki hisse mein live feed dikhegi
    res2 = cv2.bitwise_and(img, img, mask=mask_inv)

    # Final output window
    final_output = cv2.addWeighted(res1, 1, res2, 1, 0)
    cv2.imshow("Harry Potter Invisibility Cloak", final_output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


