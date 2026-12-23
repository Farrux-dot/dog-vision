"""
Dog Vision — Gradio web app
Upload a dog photo and see the most likely breeds (out of 120).

Folder layout (keep these next to app.py):
    app.py
    dog_vision_model.keras     <- trained model from Colab
    class_names.json           <- 120 breed names from Colab
    requirements.txt           <- from Colab (exact TensorFlow version)
    examples/                  <- optional: a few dog photos (.jpg / .png)

Run on your computer:   python app.py   ->  open http://127.0.0.1:7860
"""

import json
import os

import gradio as gr
import numpy as np
import tensorflow as tf

# ZeroGPU on Hugging Face needs at least one @spaces.GPU function to start.
# Our TensorFlow model runs on the CPU, so this function is never called.
# (On your own computer "spaces" isn't installed, so this part is skipped.)
try:
    import spaces

    @spaces.GPU
    def _zerogpu_startup_check():
        pass
except ImportError:
    pass
    
# =====================================================================
# 1) SETTINGS — change things here (no need to touch the code below)
# =====================================================================

APP_TITLE = "🐶 Dog Vision"
APP_DESCRIPTION = (
    "Upload a photo of a dog and the AI will guess its breed "
    "(out of 120 breeds). Works best when the dog fills most of the photo."
)

MODEL_PATH = "dog_vision_model.keras"
CLASS_NAMES_PATH = "class_names.json"
IMG_SIZE = (224, 224)            # must match the size used in training

TOP_K = 5                        # how many breeds to show in the results
CONFIDENCE_THRESHOLD = 0.40      # below this -> show "not sure" warning (0.40 = 40%)

SHOW_EXAMPLES = True             # False = hide the example photos section
EXAMPLES_DIR = "examples"        # folder with example dog photos

ABOUT_TEXT = """
**Model:** EfficientNetV2-B0 (transfer learning + fine-tuning), TensorFlow/Keras
**Data:** Stanford Dogs dataset — 120 breeds, 12,000 training images
**Test accuracy:** top-1 **88.4%**, top-5 **99.2%** (8,580 test images)

**Limitations:** the model only knows 120 breeds and always picks one of them,
even for a photo of a cat. Mixed-breed dogs get the closest match.

**Author:** Farrux Olimov · [Hugging Face](https://huggingface.co/FF2050)
"""


# =====================================================================
# 2) LOAD THE MODEL AND BREED NAMES (runs once when the app starts)
# =====================================================================

for path in (MODEL_PATH, CLASS_NAMES_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{path}' not found. Put it in the same folder as app.py.")

model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_NAMES_PATH) as f:
    class_names = json.load(f)


# =====================================================================
# 3) PREDICTION — photo in, breeds + message out
# =====================================================================

def predict(image):
    if image is None:
        return None, "👆 Please upload a dog photo first."

    # Same preparation as training: RGB, 224x224, plain 0-255 pixels
    # (EfficientNetV2 does its own pixel scaling inside the model)
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32)[np.newaxis, ...]   # shape (1, 224, 224, 3)

    probs = model.predict(arr, verbose=0)[0]
    results = {class_names[i]: float(probs[i]) for i in range(len(class_names))}

    best = int(np.argmax(probs))
    best_name, best_prob = class_names[best], float(probs[best])

    if best_prob < CONFIDENCE_THRESHOLD:
        message = (f"⚠️ **Not sure.** Best guess is **{best_name}** ({best_prob:.0%}), "
                   "but confidence is low. This may be a mixed breed, an unclear photo, "
                   "or not a dog at all.")
    else:
        message = f"✅ Most likely a **{best_name}** ({best_prob:.0%} confident)."

    return results, message


# =====================================================================
# 4) PAGE LAYOUT
# =====================================================================

def find_example_images():
    if not SHOW_EXAMPLES or not os.path.isdir(EXAMPLES_DIR):
        return []
    files = sorted(os.listdir(EXAMPLES_DIR))
    return [os.path.join(EXAMPLES_DIR, f) for f in files
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]


with gr.Blocks(title="Dog Vision") as demo:
    gr.Markdown(f"# {APP_TITLE}\n{APP_DESCRIPTION}")

    with gr.Row():
        # Left side: photo + buttons
        with gr.Column():
            image_input = gr.Image(type="pil", label="Dog photo")
            with gr.Row():
                predict_button = gr.Button("🔍 Predict breed", variant="primary")
                clear_button = gr.Button("Clear")

        # Right side: results
        with gr.Column():
            message_output = gr.Markdown()
            label_output = gr.Label(num_top_classes=TOP_K, label=f"Top {TOP_K} breeds")

    example_images = find_example_images()
    if example_images:
        gr.Examples(examples=example_images, inputs=image_input,
                    label="No photo? Click an example, then press Predict")

    with gr.Accordion("About this model", open=False):
        gr.Markdown(ABOUT_TEXT)

    # What the buttons do
    predict_button.click(predict, inputs=image_input, outputs=[label_output, message_output])
    clear_button.click(lambda: (None, None, ""), outputs=[image_input, label_output, message_output])


if __name__ == "__main__":
    demo.launch()
