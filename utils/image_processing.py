import cv2
import numpy as np
import os
from skimage.feature import graycomatrix, graycoprops
from skimage import measure

def preprocess_image(image_path):
    """
    Preprocess the wound image for feature extraction
    
    Args:
        image_path (str): Path to the wound image file
        
    Returns:
        dict: Dictionary containing the original image and preprocessed versions
    """
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Convert to RGB (OpenCV uses BGR by default)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create grayscale version
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    
    # Apply thresholding to segment the wound
    # This is a simple approach and might need to be refined for real-world use
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours in the thresholded image
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create a mask for the wound
    mask = np.zeros_like(gray_image)
    if contours:
        # Find the largest contour (assumed to be the wound)
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest_contour], 0, 255, -1)
    
    # Apply the mask to the original image
    masked_image = cv2.bitwise_and(rgb_image, rgb_image, mask=mask)
    
    # Return a dictionary of processed images for feature extraction
    return {
        'original': rgb_image,
        'gray': gray_image,
        'mask': mask,
        'masked': masked_image,
        'contours': contours
    }

def extract_features(processed_images):
    """
    Extract features from the preprocessed wound image
    
    Args:
        processed_images (dict): Dictionary containing preprocessed images
        
    Returns:
        dict: Dictionary of extracted features
    """
    features = {}
    
    # Extract size-related features
    if processed_images['contours']:
        largest_contour = max(processed_images['contours'], key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        # Normalize size by image dimensions
        img_height, img_width = processed_images['original'].shape[:2]
        img_area = img_height * img_width
        normalized_size = area / img_area
        
        # Store raw size for calculations
        features['size_raw'] = normalized_size
        
        # Format size as percentage of image with 1 decimal place for display
        size_percent = round(normalized_size * 100, 1)
        features['size'] = f"{size_percent}% of image"
        
        features['perimeter'] = perimeter
        
        # Shape irregularity (circularity)
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
            features['shape_irregularity'] = 1 - circularity  # Higher value = more irregular
        else:
            features['shape_irregularity'] = 0
    else:
        features['size_raw'] = 0
        features['size'] = "0% of image"
        features['perimeter'] = 0
        features['shape_irregularity'] = 0
    
    # Extract color features
    if np.sum(processed_images['mask']) > 0:
        # Get the masked region
        mask_bool = processed_images['mask'] > 0
        
        # Extract RGB values from the wound area
        r_values = processed_images['original'][:,:,0][mask_bool]
        g_values = processed_images['original'][:,:,1][mask_bool]
        b_values = processed_images['original'][:,:,2][mask_bool]
        
        # Calculate average color values
        features['color_red'] = np.mean(r_values) if len(r_values) > 0 else 0
        features['color_green'] = np.mean(g_values) if len(g_values) > 0 else 0
        features['color_blue'] = np.mean(b_values) if len(b_values) > 0 else 0
        
        # Calculate color intensity (higher for redder wounds)
        features['color_intensity'] = (features['color_red'] - 
                                      (features['color_green'] + features['color_blue'])/2) / 255.0
        
        # For display in the UI
        features['color'] = f"R: {int(features['color_red'])}, G: {int(features['color_green'])}, B: {int(features['color_blue'])}"
    else:
        features['color_red'] = 0
        features['color_green'] = 0
        features['color_blue'] = 0
        features['color_intensity'] = 0
        features['color'] = "N/A"
    
    # Extract texture features using GLCM (Gray Level Co-occurrence Matrix)
    if np.sum(processed_images['mask']) > 0:
        # Get the masked grayscale image
        masked_gray = cv2.bitwise_and(processed_images['gray'], 
                                     processed_images['gray'], 
                                     mask=processed_images['mask'])
        
        # Normalize to 8 levels to reduce computation
        masked_gray_normalized = (masked_gray // 32).astype(np.uint8)
        
        # Calculate GLCM
        try:
            glcm = graycomatrix(masked_gray_normalized, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], 8, symmetric=True, normed=True)
            
            # Calculate GLCM properties
            contrast = graycoprops(glcm, 'contrast').mean()
            dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
            homogeneity = graycoprops(glcm, 'homogeneity').mean()
            energy = graycoprops(glcm, 'energy').mean()
            correlation = graycoprops(glcm, 'correlation').mean()
            
            features['texture_contrast'] = contrast
            features['texture_dissimilarity'] = dissimilarity
            features['texture_homogeneity'] = homogeneity
            features['texture_energy'] = energy
            features['texture_correlation'] = correlation
            
            # For display in the UI
            features['texture'] = f"Contrast: {contrast:.2f}, Homogeneity: {homogeneity:.2f}"
        except Exception as e:
            print(f"Error calculating texture features: {e}")
            features['texture_contrast'] = 0
            features['texture_homogeneity'] = 0
            features['texture'] = "N/A"
    else:
        features['texture_contrast'] = 0
        features['texture_homogeneity'] = 0
        features['texture'] = "N/A"
    
    # Extract edge features
    if np.sum(processed_images['mask']) > 0:
        # Apply Canny edge detection to the masked region
        # First, apply the mask to the grayscale image
        masked_gray = cv2.bitwise_and(processed_images['gray'], processed_images['gray'], mask=processed_images['mask'])
        # Then apply Canny edge detection (without the mask parameter)
        edges = cv2.Canny(masked_gray, 50, 150)
        
        # Calculate edge density
        edge_pixels = np.sum(edges > 0)
        mask_pixels = np.sum(processed_images['mask'] > 0)
        
        if mask_pixels > 0:
            edge_density = edge_pixels / mask_pixels
        else:
            edge_density = 0
            
        features['edge_strength'] = edge_density
    else:
        features['edge_strength'] = 0
    
    # Estimate depth (this is a placeholder - real depth estimation would require more sophisticated techniques)
    # Here we use the intensity variation as a simple proxy for depth
    if np.sum(processed_images['mask']) > 0:
        masked_gray = cv2.bitwise_and(processed_images['gray'], 
                                     processed_images['gray'], 
                                     mask=processed_images['mask'])
        non_zero_pixels = masked_gray[masked_gray > 0]
        
        if len(non_zero_pixels) > 0:
            # Use standard deviation of intensity as a simple depth proxy
            depth_estimate = np.std(non_zero_pixels) / 255.0
        else:
            depth_estimate = 0
            
        features['depth_estimate'] = depth_estimate
    else:
        features['depth_estimate'] = 0
    
    return features