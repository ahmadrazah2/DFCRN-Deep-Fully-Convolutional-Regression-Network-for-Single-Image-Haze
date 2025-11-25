import cv2
import numpy as np


def estimate_atmospheric_light(image, window_size=15, visualize=True):
    # Create a copy for visualization
    visualization = np.copy(image)

    # Convert to float32
    img = image.astype(np.float32) / 255.0

    # Compute standard dark channel: min(R, G, B)
    min_channel = np.min(img, axis=2)

    # Erode with window to get dark channel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window_size, window_size))
    dark_channel = cv2.erode(min_channel, kernel)

    # Get size and number of pixels to consider (0.1%)
    size = dark_channel.shape[0] * dark_channel.shape[1]
    num_pixels = int(max(size * 0.001, 1))

    # Find indices of 0.1% brightest pixels in dark channel
    flat_dark = dark_channel.flatten()
    indices = np.argpartition(flat_dark, -num_pixels)[-num_pixels:]

    # Select pixel with highest intensity (sum of R+G+B) among the brightest in dark channel
    max_intensity = -1
    atmospheric_light = np.zeros(3, dtype=np.float32)
    best_coords = None

    for idx in indices:
        y = idx // dark_channel.shape[1]
        x = idx % dark_channel.shape[1]
        pixel = img[y, x]
        intensity = np.sum(pixel)  # Or use max(pixel) if you prefer

        if intensity > max_intensity:
            max_intensity = intensity
            atmospheric_light = pixel
            best_coords = (x, y)

        # Mark candidate points
        if visualize:
            cv2.circle(visualization, (x, y), 3, (0, 0, 255), -1)  # Red dot
            cv2.circle(visualization, (x, y), 5, (0, 0, 255), 1)  # Red circle

    # Highlight best point
    if visualize and best_coords is not None:
        cv2.circle(visualization, best_coords, 7, (0, 255, 0), 2)  # Green circle

    return (atmospheric_light * 255).astype(np.uint8), visualization


if __name__ == "__main__":
    image = cv2.imread("h2.png")
    A, visualized_image = estimate_atmospheric_light(image)
    print("Atmospheric light values:", A)

    cv2.imshow("Atmospheric Light Detection", visualized_image)
    cv2.waitKey(0)
    # cv2.imwrite("ha4.png", visualized_image)
    # cv2.destroyAllWindows()
