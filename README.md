# 🐶 Dog Vision — Dog Breed Classifier

Upload a photo of a dog and the model predicts its breed out of **120 breeds**.
Built with **TensorFlow/Keras** using **transfer learning** (EfficientNetV2-B0 pretrained on ImageNet) and trained on the **Stanford Dogs** dataset.

**🔗 Live demo:** https://ff2050-dog-vision.hf.space  
**🤗 Hugging Face Space (code + model):** https://huggingface.co/spaces/FF2050/dog-vision
**📓 Notebook:** [`dog_vision.ipynb`](dog_vision.ipynb) — open in Google Colab

![Demo screenshot](assets/demo.png) <!-- add a screenshot of the app here -->

---

## Results

| Stage | Top-1 accuracy | Top-5 accuracy |
|---|---|---|
| Feature extraction (5 epochs, frozen base) | 88.2% | 99.2% |
| + Fine-tuning (last 30 layers, 5 more epochs) | 88.39% | 99.16% |

_Measured on the official Stanford Dogs test split (8,580 images)._

**Hardest breeds:** Siberian Husky (52%), Eskimo Dog (54%), English Foxhound (61%), Collie (64%).  
**Most common mix-ups (true → predicted):** Siberian Husky → Eskimo Dog (33×), Scottish Deerhound → Irish Wolfhound (18×), Shih-Tzu → Lhasa (18×), Staffordshire Bullterrier → American Staffordshire Terrier (16×) — breeds that even people often confuse.

---

## Dataset

[Stanford Dogs Dataset](http://vision.stanford.edu/aditya86/ImageNetDogs/): 20,580 images of 120 breeds.
I used the official split: **12,000 training images** (100 per breed) and **8,580 test images**.

## Approach

1. **Data preparation** — organised images into `train/<breed>/` and `test/<breed>/` folders using the official split files, resized to 224×224, batched (32) with `tf.data` prefetching.
2. **Data augmentation** — random horizontal flip, rotation and zoom (training only) to help the model generalise.
3. **Transfer learning** — EfficientNetV2-B0 base (frozen) + dropout + 120-class softmax head. Adam (lr = 1e-3), categorical cross-entropy.
4. **Fine-tuning** — unfroze the last 30 layers (BatchNorm kept frozen), retrained with lr = 1e-5.
5. **Evaluation** — top-1 / top-5 accuracy, per-breed accuracy, most-confused breed pairs, most confident mistakes.
6. **Deployment** — Gradio web app showing the top 5 predicted breeds with a low-confidence warning, hosted on Hugging Face Spaces.

## Project structure

```
dog-vision/
├── dog_vision.ipynb        # training notebook (Google Colab, GPU)
├── app.py                  # Gradio demo app
├── requirements.txt        # app dependencies
├── class_names.json        # 120 breed names (exported by the notebook)
├── examples/               # sample dog photos for the demo
└── assets/
    └── demo.png            # screenshot used in this README
```

The trained model (`dog_vision_model.keras`, ~36 MB) is not stored in this repo.
Download it from the [Hugging Face Space files](https://huggingface.co/spaces/FF2050/dog-vision/tree/main) and place it next to `app.py`.

## How to run

**Train the model**
1. Open `dog_vision.ipynb` in Google Colab and set *Runtime → Change runtime type → T4 GPU*.
2. Run all cells. The last step downloads `dog_vision_export.zip` with the model, class names and pinned requirements.

**Run the demo locally**
Download `dog_vision_model.keras` from the Hugging Face Space (see above) into this folder, then:
```bash
pip install -r requirements.txt
python app.py
```
Then open the local link shown in the terminal.

## Limitations

- The model only knows these 120 breeds; mixed breeds get the closest match.
- It always predicts *some* breed — even for a photo of a cat or a car. A "dog / not dog" check would fix this.
- Stanford Dogs images come from ImageNet, the same dataset the base model was pretrained on, so test accuracy may be somewhat optimistic compared with brand-new photos.

## What I learned

- Organising a real image dataset and building efficient `tf.data` input pipelines.
- Why transfer learning works so well with limited data, and how fine-tuning with a small learning rate adds extra accuracy.
- Looking beyond one accuracy number: per-class accuracy and confusion pairs show where a model really struggles.
- Packaging a model into a web app that anyone can try.

## Credits

- Dataset: Khosla et al., *Novel Dataset for Fine-Grained Image Categorization*, Stanford University.
- Project based on the Dog Vision project from the *Complete A.I. & Machine Learning, Data Science Bootcamp* (Zero To Mastery, Udemy), extended with fine-tuning, error analysis and a deployed demo.

## Author

**Farrux Olimov** — [Hugging Face](https://huggingface.co/FF2050)
