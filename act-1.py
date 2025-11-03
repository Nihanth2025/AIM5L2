import requests
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO
from config import HF_API_KEY

def generate_image_from_text(prompt):
    """
    Sends a prompt to Hugging Face's FLUX.1-schnell API and returns the generated image.
    """
    API_URL = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": prompt}

    response = requests.post(API_URL, headers=headers, json=payload)
    if response.status_code == 200:
        image = Image.open(BytesIO(response.content))
        return image
    else:
        raise Exception(f"Request failed with status code {response.status_code}: {response.text}")

def post_process_image(image):
    """
    Applies post-processing effects to the image.

    Effects include:
      - Increasing brightness by 20%
      - Enhancing contrast by 30%
      - Adding a Gaussian blur for a soft-focus effect
    """
    enhancer = ImageEnhance.Brightness(image)
    bright_image = enhancer.enhance(1.2)

    enhancer = ImageEnhance.Contrast(bright_image)
    contrast_image = enhancer.enhance(1.3)

    soft_focus_image = contrast_image.filter(ImageFilter.GaussianBlur(radius=2))

    return soft_focus_image

def main():
    print("Welcome to the Post-Processing Magic Workshop!")
    print("This program generates an image from text and applies post-processing effects.")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("Enter a description for the image (or 'exit' to quit):\n").strip()
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        if not user_input:
            print("Please enter a valid description.\n")
            continue
        try:
            print("\nGenerating image...")
            image = generate_image_from_text(user_input)
            print("Applying post-processing effects...\n")
            processed_image = post_process_image(image)
            processed_image.show()

            save_option = input("Do you want to save the processed image? (yes/no): ").strip().lower()
            if save_option == "yes":
                file_name = input("Enter a name for the image file (without extension): ").strip()
                processed_image.save(f"{file_name}.png")
                print(f"Image saved as {file_name}.png\n")
            print("-" * 80 + "\n")
        except Exception as e:
            print(f"An error occurred: {e}\n")

if __name__ == "__main__":
    main()
