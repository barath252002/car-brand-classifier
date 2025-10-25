# Car/Custom Image Classification Project with ResNet50 Transfer Learning

This project implements **image classification using ResNet50** through **transfer learning**. The model is trained on a custom dataset and deployed via a simple Flask web app.

---

## 📂 Project Structure

```
├── Datasets
│   ├── train/           # Training images organized in class folders
│   └── test/            # Testing/validation images organized in class folders
├── Transfer Learning Resnet 50.ipynb  # Jupyter notebook for training the model
├── model_resnet50.h5   # Trained ResNet50 model
├── app.py              # Flask app for model inference
├── requirements.txt    # Python dependencies
├── static
│   ├── css             # CSS files for Flask app
│   └── js              # JS files for Flask app
├── templates
│   ├── base.html       # Base HTML template
│   └── index.html      # Main interface for prediction
├── web_scrape.py       # Optional script to scrape image data
└── README.md
```

---

## ⚙️ Setup Instructions

1. **Clone the repository**

   ```bash
   git clone <repository_url>
   cd <repository_folder>
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare dataset**

   * Place your training images inside `Datasets/train` with one folder per class.
   * Place your testing images inside `Datasets/test` similarly.

4. **Train the model**
   Open `Transfer Learning Resnet 50.ipynb` and run the notebook.

   * The notebook uses **ResNet50** as the base model.
   * Custom **fully connected layers** are added on top of ResNet50.
   * The trained model will be saved as `model_resnet50.h5`.

5. **Run the Flask app**

   ```bash
   python app.py
   ```

   * Open a browser at `http://127.0.0.1:5000/`.
   * Upload an image to get class predictions.

---

## 🧠 Notes

* Transfer learning allows faster training and better accuracy with smaller datasets.
* The current setup does **not use `GlobalAveragePooling2D`**; a **Flatten layer** is used instead before dense layers.
* Data augmentation is applied during training to improve generalization.

---

## 👨‍🎓 Evaluation

* You can monitor **training and validation accuracy** in the notebook.
* Test your model using images in `Datasets/test` or via the Flask app interface.

---

## 📦 Requirements


```bash
pip install -r requirements.txt
```

---

## 📷 Optional Scripts

* `web_scrape.py`: Script to collect images from the web for your dataset.

---

## ⚡ Author

Barath M
