import inspect
import os
import shutil
import datetime
import cv2
import numpy as np
from PIL import Image




def empty_dir(directory_path: str):
    
    if not os.path.isabs(directory_path):
        break_ = 1

    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print('Failed to delete %s. Reason: %s' % (file_path, e))


def create_dir(directory_name: str, replace=False):
    # Check if path is absolute
    if not os.path.isabs(directory_name):
        raise ValueError(
            f"[ERROR] The provided path '{directory_name}' is not absolute.\n"
            "Please confirm and set the project path correctly."
        )

    # If it exists and replace=True, remove it
    if os.path.isdir(directory_name) and replace:
        shutil.rmtree(directory_name)

    # Create the new directory
    os.makedirs(directory_name, exist_ok=True)
    


def generate_video(images, output_directory: str, filename, convert_to_bgr=True):
    """
    generate a video from the given list of images, and save them at location output_directory/filename.mp4.
    @param images: List of images as numpy array of pixels. For each image, the expected shape is width * height * 3.
        images[n][-1] is expected to be a list of rgb pixels. But BGR pixels are accepted if convert_to_bgr is set to
        false.
    @param output_directory: A path. A '/' is added at the end if there's none in the given path.
    @param filename: a filename. Should not contain "/" characters or '.' except for the extension. If no '.' is found
        (aka no extension) a ".mp4" is added at the end.
    @param convert_to_bgr: (boolean) If True (default value), the colors are considered as RGB and are converted to BGR
        (which is the default opencv standard, don't ask me why).
    """
    if not os.path.isabs(output_directory):
        break_ = 1

    # Convert image colors
    if convert_to_bgr:
        images = [cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR) for img in images]

    if output_directory[-1] != os.sep:
        output_directory += os.sep

    # Verify filename
    if len(filename) < 4 or filename[-4:] != ".mp4":
        filename += ".mp4"
    assert len(filename.split(".")) == 2

    create_dir(output_directory)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    height, width, channels = images[0].shape
    fps = 30

    out = cv2.VideoWriter(output_directory + filename, fourcc, fps, (width, height))
    for image_data in images:
        image_data = image_data.astype(np.uint8)
        out.write(image_data)
    out.release()


def save_image(image: np.ndarray, output_directory: str, file_name: str, extension: str = "png"):
    
    if not os.path.isabs(output_directory):
        break_ = 1

    if output_directory[-1] != os.sep:
        output_directory += os.sep
    
    if not os.path.isdir(output_directory):
        print("directory ", output_directory, " not found", sep="")
        raise FileNotFoundError("Directory ", output_directory, " not found. Hint: directory without \"/\" at the beginning "
                                "will be considered as relative path. Add \"/\" at the beginning if your path is "
                                "absolute, and remove it if its not.")
    image = image.astype(np.uint8)
    image = Image.fromarray(image)
    
    if not file_name.endswith("." + extension):
        if len(file_name.split(".")) > 1:
            file_name = "".join(file_name.split(".")[:-1])  # Remove the last extension
        assert len(file_name.split(".")) == 1
        file_name += "." + extension
    image.save(output_directory + file_name)
