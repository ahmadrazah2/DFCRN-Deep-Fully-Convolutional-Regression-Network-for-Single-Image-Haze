import cv2
import numpy as np


def estimate_atmospheric_light(img, dark_channel):
    # Flatten dark channel and get number of pixels for top 0.1%
    flat_dark = dark_channel.ravel()
    num_pixels = len(flat_dark)
    num_top_pixels = int(num_pixels * 0.001)  # Top 0.1%
    # Get indices of top 0.1% pixels in dark channel
    indices = np.argsort(flat_dark)[-num_top_pixels:]
    # Get corresponding pixel values from original image
    img_flat = img.reshape(-1, 3)
    top_pixels = img_flat[indices]

    # Compute median of these pixels
    A = np.median(top_pixels, axis=0)
    return A


def compute_dark_channel(img, patch_size=15):
    """
    Compute dark channel of the image.

    Args:
        img: Input image (BGR)
        patch_size: Size of the patch for min filter

    Returns:
        dark_channel: Dark channel image
    """
    # Get minimum intensity across RGB channels
    min_img = np.min(img, axis=2)

    # Apply minimum filter with patch_size
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_img, kernel)

    return dark_channel


def dehaze_image(hazy_img, transmission_map, gamma=0.01, delta=1):
    """
    Dehaze image using the formula J(x) = (I(x) - A) / (max(t(x), γ)^δ) + A

    Args:
        hazy_img: Input hazy image (BGR)
        transmission_map: Transmission map (single channel)
        gamma: Minimum transmission threshold (default 0.1)
        delta: Exponent for transmission (default 1.0)

    Returns:
        dehazed_img: Dehazed image
    """
    # Convert image to float32 for calculations
    hazy_img = hazy_img.astype(np.float32)

    # Compute dark channel
    dark_channel = compute_dark_channel(hazy_img)

    # Estimate atmospheric light
    A = estimate_atmospheric_light(hazy_img, dark_channel)

    # Initialize output image
    dehazed_img = np.zeros_like(hazy_img)

    # Apply dehazing formula for each channel
    for channel in range(3):
        # J(x) = (I(x) - A) / (max(t(x), γ)^δ) + A
        t = np.maximum(transmission_map, gamma) ** delta
        dehazed_img[:, :, channel] = (hazy_img[:, :, channel] - A[channel]) / t + A[channel]

    # Clip values to [0, 255] and convert back to uint8
    dehazed_img = np.clip(dehazed_img, 0, 255)
    dehazed_img = dehazed_img.astype(np.uint8)

    return dehazed_img


def main():
    # Load hazy image and transmission map
    hazy_img = cv2.imread('h4.png')
    transmission_map = cv2.imread('t4.png', cv2.IMREAD_GRAYSCALE)

    if hazy_img is None or transmission_map is None:
        print("Error: Could not load input images")
        return

    # Normalize transmission map to [0, 1]
    transmission_map = transmission_map.astype(np.float32) / 255.0

    # Dehaze image
    dehazed_img = dehaze_image(hazy_img, transmission_map, gamma=0.05, delta=1.0)

    # Save and display result
    # cv2.imwrite('d5.png', dehazed_img)
    # cv2.imwrite('d5.png', dehazed_img)
    cv2.imshow('Hazy Image', hazy_img)
    cv2.imshow('Dehazed Image', dehazed_img)

    # Wait for 'q' or ESC key
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 27 is ESC key
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()