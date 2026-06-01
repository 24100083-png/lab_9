import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("anh(1).png", cv2.IMREAD_GRAYSCALE)

img = img.astype(np.int32)

sobel_x_kernel = [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
]

sobel_y_kernel = [
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
]

laplacian_kernel = [
    [0, 1, 0],
    [1,-4, 1],
    [0, 1, 0]
]

def convolution(img, kernel):

    h, w = img.shape
    result = np.zeros((h, w), dtype=np.uint8)

    for i in range(1, h-1):
        for j in range(1, w-1):

            value = 0

            for m in range(3):
                for n in range(3):
                    value += img[i+m-1, j+n-1] * kernel[m][n]

            value = abs(value)

            if value > 255:
                value = 255

            result[i, j] = value

    return result

sobel_x = convolution(img, sobel_x_kernel)
sobel_y = convolution(img, sobel_y_kernel)
laplacian = convolution(img, laplacian_kernel)

plt.figure(figsize=(10,8))

plt.subplot(2,2,1)
plt.imshow(img, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(2,2,2)
plt.imshow(laplacian, cmap='gray')
plt.title("Laplacian")
plt.axis('off')

plt.subplot(2,2,3)
plt.imshow(sobel_x, cmap='gray')
plt.title("Sobel X")
plt.axis('off')

plt.subplot(2,2,4)
plt.imshow(sobel_y, cmap='gray')
plt.title("Sobel Y")
plt.axis('off')

plt.tight_layout()
plt.show()