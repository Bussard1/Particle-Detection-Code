import numpy as np
import matplotlib.pyplot as plt
import cv2
from skimage.restoration import denoise_tv_chambolle
import pandas as pd


# the initial stage of the program creates a white circle over the dotted circle, so that that portion of the image is omitted.
# the second portion filters some noise from the image, converts it to a grayscale...
# turns it into a binary (all pixels are either pure black or pure white, no gradient)...
# contours are detected, and based off those contours, ellipses around the data are formed.
# ellipses that are too small and too large are filtered (background noise, or the numbers).
# the center of each is marked and calculated, as well as the area and the edge of the ellipse.
#the third portion saves the coordinates and area of each detected particle to an excel spreadsheet.


# Load the original image using cv2.imread
modified_image = cv2.imread('particle.png')

# Denoise the image
denoised_image = denoise_tv_chambolle(modified_image, weight=0.1)

# Scale the image to the range [0, 255] and convert to 8-bit unsigned integer
denoised_image_uint8 = cv2.normalize(denoised_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

# Convert the denoised image to grayscale
gray_image = cv2.cvtColor(denoised_image_uint8, cv2.COLOR_BGR2GRAY)

# Adjust the threshold value (replace threshold_value with your desired value)
threshold_value = 50  # Experiment with different values, higher values are closer to white
_, thresholded_image = cv2.threshold(gray_image, threshold_value, 255, cv2.THRESH_BINARY)

# Use Hough Circle Transform to detect circles
circles = cv2.HoughCircles(
    thresholded_image,
    cv2.HOUGH_GRADIENT,
    dp=1,
    minDist=300,  # Adjust this distance as per your requirement
    param1=1500,  # Experiment with different values
    param2=6,  # Experiment with different values
    minRadius=140,
    maxRadius=155
)

#this is used to place a white circle over the image so that it is not included in the final product

final_image = modified_image.copy()
if circles is not None:
    circles = np.uint16(np.around(circles))
    for circle in circles[0, :]:
        center = (circle[0], circle[1])
        radius = circle[2]
        cv2.circle(final_image, center, radius, (255, 255, 255), 7)  # White circle over the dotted circle
        

# this is the second stage of the program, where the particles are actually detected.


# denoise the image again, higher weight blurs the image more
denoised_image2 = denoise_tv_chambolle(final_image, weight=0.01)


#convert to 0-255 range, 8 bit image
denoised_image2_uint8 = cv2.normalize(denoised_image2, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

#convert to grayscale
gray_image2 = cv2.cvtColor(denoised_image2_uint8, cv2.COLOR_BGR2GRAY)

# create binary image
threshold_value2 = 146  # Experiment with different values, higher detects colors closer to white 
_, thresholded_image2 = cv2.threshold(gray_image2, threshold_value2, 255, cv2.THRESH_BINARY)


# Find contours in the processed image using different parameters
contours, _ = cv2.findContours(thresholded_image2, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

# Define a maximum and minimum area threshold to filter out big and small ellipses
# edit these values first if certain particles are being wrongly filtered out
max_area_threshold = 500
min_area_threshold = 10

# Define width-to-length ratio thresholds to exclude certain ellipses (not in use now, may be of use later
min_ratio = 0.7
max_ratio = 1.3

#this is the approximate pixel-to-nanometer conversion, based off the white bar in the bottom left. it may be slightly off
pixel_nanometer_conversion = 100 / 86

center_count = 0

x_coordinates_array = np.array([], dtype=np.int32)
y_coordinates_array = np.array([], dtype=np.int32)
pixel_area_array = np.array([], dtype=np.float32)
nanometer_area_array = np.array([], dtype=np.float32)

# Fit ellipses to the detected contours and mark the centers
final_image2 = modified_image.copy()
for contour in contours:
    if len(contour) >= 5:  # Need at least 5 points to fit an ellipse
        ellipse = cv2.fitEllipse(contour)
        center = (int(ellipse[0][0]), int(ellipse[0][1]))
        area = np.pi * ellipse[1][0] * ellipse[1][1]  # Calculate the area of the ellipse
        nano_area = pixel_nanometer_conversion * area # convert to nm
        if ellipse[1][0] * ellipse[1][1] <= max_area_threshold:
            if ellipse[1][0] * ellipse[1][1] >= min_area_threshold:
                cv2.ellipse(final_image2, ellipse, (0, 255, 0), 1)  # Green ellipse around each dot
                cv2.circle(final_image2, center, 1, (255, 0, 0), -1)  # Red center point, only easy to see when you zoom in
                center_count = center_count + 1
                #this part creates the arrays of values for coordinates and area
                x_coordinates_array = np.append(x_coordinates_array, center[0])
                y_coordinates_array = np.append(y_coordinates_array, center[1])
                pixel_area_array = np.append(pixel_area_array, area)
                nanometer_area_array = np.append(nanometer_area_array, nano_area)


#this part print the number of centers and the number of values in each array to confirm they are equal       

print("Number of centers: ", center_count)
print("Number of values in x_coordinates_array:", x_coordinates_array.shape[0])
print("Number of values in y_coordinates_array:", y_coordinates_array.shape[0])
print("Number of values in pixel_area_array (given in pixels squared):", pixel_area_array.shape[0])
print("Number of values in nanometer_area_array (given in nanometers squared):", nanometer_area_array.shape[0])


#this part takes the arrays, forms them into a data set and creates an excel file for them.
#i am unsure if this is your preferred method of saving data, but it does create a file you can find again.


full_data = {
    "x": x_coordinates_array,
    "y": y_coordinates_array,
    "area in pixels": pixel_area_array,
    "area in nanometers": nanometer_area_array
}

print(full_data)

#df = pd.DataFrame(full_data)


#this is where you name the output file. if you want to output file saved to a specific location, change "particle_data.xlsx" to...
#"C:/path/to/your/directory/particle_data.xlsx"
#output_file = "particle_data.xlsx"

#df.to_excel(output_file, index=False, columns=["x", "y", "area in pixels", "area in nanometers"])



# re-enable this code if a visual representation of the output is wanted
fig, axes = plt.subplots(nrows = 2, ncols = 1)
axes[0].imshow(denoised_image2)
axes[1].imshow(final_image2)
plt.axis('off')
plt.show()





