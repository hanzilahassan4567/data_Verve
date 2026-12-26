# WASTE AI — Multi-Model Vision (Waste Classification Assistant)

**WASTE AI — Multi-Model Vision** is an interactive Streamlit web application built for waste image classification, multi-model ensemble comparison, probability inspection, and practical waste-handling guidance across **17 waste categories**.

Rather than relying on a single classifier, the application runs inference across four vision models—**Custom CNN**, **ResNet50**, **EfficientNetB0**, and **MobileNetV2**—and lets users inspect weighted soft-voting ensembles, standalone model predictions, side-by-side combination comparisons, and exportable reports.

---

## What This App Does

1. **Image Upload & Inference (`JPG`, `PNG`, `WEBP`)**
   - Users upload a waste image (for example, `mobile.png` or `keyboard.webp`) and click **Submit & Predict**.
   - Displays the uploaded preview image alongside the active view and source filename.

2. **Four Multi-Model Exploration Views**
   - **1. 4-Model Ensemble**: Computes a weighted soft-voting probability distribution across **ResNet50 (0.60 / 60%)**, **EfficientNetB0 (0.15 / 15%)**, **MobileNetV2 (0.15 / 15%)**, and **Custom CNN (0.10 / 10%)**.
   - **2. 3-Pretrained Ensemble**: Computes an equal soft-voting average (**33.33% each**) across **ResNet50**, **EfficientNetB0**, and **MobileNetV2**, setting **Custom CNN to 0%**.
   - **3. Individual 4 Models**: Shows standalone soft probability predictions (**100% standalone weight each**) for **Custom CNN**, **ResNet50**, **EfficientNetB0**, and **MobileNetV2** so you can compare how each architecture behaves on the same image.
   - **4. Combinations Comparison**: Compares **4-Model Ensemble**, **3-Pretrained Ensemble**, and **Best Individual** (100% standalone weight on the single highest-confidence model) side by side, including target filename matching (`WINNER`, `MATCH`, `MISS`), top-3 probabilities, a summary comparison table, and **JSON / CSV** downloads.

3. **Confidence, Agreement & Probability Breakdown**
   - Highlights the **Predicted Class**, **Top Soft Prob** (highest confidence percentage), **Lead Margin** (difference between the top and runner-up class probabilities), and **Model Agreement** (e.g., `1/4 Models` or `2/4 Models`).
   - Renders a bar chart of all classes plus an expandable **Exact Class Probabilities** table for detailed inspection.

4. **Waste Handling Guidance & Live Model Status**
   - Displays a sidebar status panel showing all four models (`ONLINE`).
   - Provides category-specific handling instructions—such as **Electronic Waste (E-Waste)** guidance (wiping personal data, removing SIM/SD cards, using e-waste recycling or refurbishment centers), **Large Appliance / Scrap** guidance, or **General / Residual Waste** guidance.

---

## Supported Waste Classes (17 Classes)

`battery`, `cardboard`, `glass`, `metal`, `microwave`, `mobile`, `organic`, `paper`, `PCB`, `plastic`, `player`, `printer`, `Television`, `trash`, `Washing Machine`, `keyboard`, `mouse`

---

## Project Structure

```text

├── finalcode.py            # Training, evaluation, and model export workflow
├── saved_models/           # Saved model weights and class label metadata
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
