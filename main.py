import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import os

# ==========================
# CREATE OUTPUT FOLDER
# ==========================
os.makedirs("output", exist_ok=True)

# ==========================
# LOAD MRI IMAGE
# ==========================
image = cv2.imread("dataset/brain_tumor_dataset/yes/Y1.jpg")

if image is None:
    print("Image not found!")
    exit()

# ==========================
# RGB CONVERSION
# ==========================
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# ==========================
# GRAYSCALE
# ==========================
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ==========================
# GAUSSIAN BLUR
# ==========================
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# ==========================
# HISTOGRAM EQUALIZATION
# ==========================
enhanced = cv2.equalizeHist(blurred)

# ==========================
# K-MEANS SEGMENTATION
# ==========================
pixel_values = enhanced.reshape((-1, 1))
pixel_values = np.float32(pixel_values)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(pixel_values)

segmented_image = labels.reshape(enhanced.shape)

segmented_uint8 = np.uint8(segmented_image * 85)

# ==========================
# THRESHOLDING
# ==========================
_, thresh = cv2.threshold(
    segmented_uint8,
    170,
    255,
    cv2.THRESH_BINARY
)

# ==========================
# MORPHOLOGICAL OPERATIONS
# ==========================
kernel = np.ones((5, 5), np.uint8)

opening = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    kernel
)

closing = cv2.morphologyEx(
    opening,
    cv2.MORPH_CLOSE,
    kernel
)

cleaned = closing

# ==========================
# CONTOUR DETECTION
# ==========================
contours, _ = cv2.findContours(
    cleaned,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image_rgb.copy()

area = 0
perimeter = 0
w = h = 0
cx = cy = 0
tumor_percentage = 0

if len(contours) > 0:

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    # Area
    area = cv2.contourArea(
        largest_contour
    )

    # Perimeter
    perimeter = cv2.arcLength(
        largest_contour,
        True
    )

    # Bounding Rectangle
    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    # Center Coordinates
    M = cv2.moments(
        largest_contour
    )

    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

    # Tumor Percentage
    brain_area = gray.shape[0] * gray.shape[1]

    tumor_percentage = (
        area / brain_area
    ) * 100

    # Draw Contour
    cv2.drawContours(
        result,
        [largest_contour],
        -1,
        (255, 0, 0),
        2
    )

    # Draw Rectangle
    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    # Draw Center Point
    cv2.circle(
        result,
        (cx, cy),
        5,
        (255, 255, 0),
        -1
    )

    # Display Area
    cv2.putText(
        result,
        f"Area:{int(area)}",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    print("\n===== TUMOR FEATURES =====")
    print("Area             :", area)
    print("Perimeter        :", perimeter)
    print("Width            :", w)
    print("Height           :", h)
    print("Center X         :", cx)
    print("Center Y         :", cy)
    print("Tumor Percentage :", round(tumor_percentage, 2), "%")

else:
    print("No suspicious region detected.")

# ==========================
# SAVE IMAGES
# ==========================
cv2.imwrite("output/grayscale_mri.jpg", gray)
cv2.imwrite("output/blurred_mri.jpg", blurred)
cv2.imwrite("output/enhanced_mri.jpg", enhanced)
cv2.imwrite("output/kmeans_segmentation.jpg", segmented_uint8)
cv2.imwrite("output/thresholded_region.jpg", thresh)
cv2.imwrite("output/morphology_result.jpg", cleaned)

cv2.imwrite(
    "output/tumor_detected.jpg",
    cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
)

# ==========================
# REPORT GENERATION
# ==========================
with open(
    "output/report.txt",
    "w"
) as file:

    file.write("BRAIN TUMOR DETECTION REPORT\n")
    file.write("============================\n\n")

    file.write(f"Tumor Area: {area}\n")
    file.write(f"Tumor Perimeter: {perimeter}\n")
    file.write(f"Tumor Width: {w}\n")
    file.write(f"Tumor Height: {h}\n")
    file.write(f"Center X: {cx}\n")
    file.write(f"Center Y: {cy}\n")
    file.write(
        f"Tumor Percentage: {tumor_percentage:.2f}%\n"
    )

# ==========================
# DISPLAY RESULTS
# ==========================
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(image_rgb)
plt.title("Original MRI")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(enhanced, cmap="gray")
plt.title("Enhanced")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(segmented_uint8, cmap="viridis")
plt.title("K-Means")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(cleaned, cmap="gray")
plt.title("Morphology")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(result)
plt.title("Tumor Detection")
plt.axis("off")

plt.tight_layout()
plt.show()

print("\nProject Execution Completed Successfully!")
print("Check output folder for results and report.")