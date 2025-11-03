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

def post_process_image(image, mode="normal"):
    """
    Applies post-processing effects to the image.
    Modes: 'normal', 'daylight', 'dark'
    """

    enhancer = ImageEnhance.Brightness(image)
    bright_image = enhancer.enhance(1.2)

    enhancer = ImageEnhance.Contrast(bright_image)
    contrast_image = enhancer.enhance(1.3)

    soft_focus_image = contrast_image.filter(ImageFilter.GaussianBlur(radius=2))

    if mode == "daylight":
        warm = soft_focus_image.convert("RGB")
        r, g, b = warm.split()
        r = r.point(lambda i: min(255, i * 1.1))
        g = g.point(lambda i: min(255, i * 1.05))
        b = b.point(lambda i: i * 0.9)
        result = Image.merge("RGB", (r, g, b))
        result = ImageEnhance.Brightness(result).enhance(1.25)
        result = ImageEnhance.Color(result).enhance(1.3)
        return result

    elif mode == "dark":
        cool = soft_focus_image.convert("RGB")
        r, g, b = cool.split()
        r = r.point(lambda i: i * 0.8)
        g = g.point(lambda i: i * 0.9)
        b = b.point(lambda i: min(255, i * 1.2))
        result = Image.merge("RGB", (r, g, b))
        result = ImageEnhance.Brightness(result).enhance(0.7)
        result = ImageEnhance.Color(result).enhance(1.1)
        return result

    return soft_focus_image  

def main():
    print("🎨 Welcome to the Post-Processing Magic Workshop!")
    print("Generate an image and apply daylight or dark effects.")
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
            print("\nGenerating image from Hugging Face...")
            image = generate_image_from_text(user_input)

            print("\nChoose an effect:")
            print("1️ Normal\n2️ Daylight\n3️ Dark")
            mode_choice = input("Select mode (1/2/3): ").strip()

            if mode_choice == "2":
                mode = "daylight"
            elif mode_choice == "3":
                mode = "dark"
            else:
                mode = "normal"

            print(f"Applying '{mode}' effect...\n")
            processed_image = post_process_image(image, mode)
            processed_image.show()

            save_option = input("Do you want to save the processed image? (yes/no): ").strip().lower()
            if save_option == "yes":
                file_name = input("Enter a name for the image file (without extension): ").strip()
                processed_image.save(f"{file_name}_{mode}.png")
                print(f"✅ Image saved as {file_name}_{mode}.png\n")

            print("-" * 80 + "\n")

        except Exception as e:
            print(f"⚠️ An error occurred: {e}\n")

if __name__ == "__main__":
    main()
