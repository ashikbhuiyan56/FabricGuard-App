# FabricGuard – Explainable Garment Defect Inspection

**CSE437 Computer Vision · Daffodil International University**

FabricGuard is a Streamlit app for quality inspectors in Bangladesh's ready-made garment (RMG) industry. It:

- classifies a photo of a garment defect into one of **6 types**: broken button, button hike, color defect, foreign yarn, hole, sewing error
- shows **where the model looked** with a Grad-CAM heat-map
- sends **uncertain cases to manual review**
- suggests a **corrective action**
- keeps an **inspection log** and a shift report

| Name | ID |
|---|---|
| Abir Kamorkar | 242310005101004 |
| Ashik Bhuiyan | 242310005101103 |
| Tanjila Tasnim Punna | 242310005101513 |
| Mehedi Islam Miazi Sami | 242310005101582 |
| Sabbir Hossien Hamim | 242310005101803 |

## Model
| Item | Value |
|---|---|
| Model | EfficientNet-B0, ImageNet pre-trained, fully fine-tuned, 320 × 320 input |
| Test accuracy / macro-F1 | 0.940 / 0.936 (368 test images, leakage-safe split) |
| Inference | ≈ 9 ms / image on GPU, ≈ 120 ms / image on CPU |
| Default threshold | τ = 0.8 → 92 % of images decided automatically with 96.8 % accuracy |

## Run locally
```bash
pip install -r requirements.txt
# put best_model.pt (saved by the Part 5 notebook) into models/
streamlit run app.py
```

## App workflow
1. **Input:** upload one or more images, take a photo with the camera, or pick a sample image.
2. **Input check:** the app rejects unsupported, corrupted or too-small files, and warns about dark, over-exposed or blurred photos.
3. **Preprocessing:** grayscale, histogram equalisation and resize, the same steps as the training data.
4. **Output:** defect type, confidence, probability of every class, Grad-CAM heat-map, AUTO / MANUAL REVIEW decision and the recommended action.
5. **Shift report tab:** counts per defect type and the inspection log, downloadable as CSV.

## Repository
```
app.py              Streamlit application
models/             best_model.pt (trained checkpoint)
sample_images/      12 test-split images (2 per class) for the demo
notebooks/          Colab notebooks for Parts 3–5 (EDA, baselines, optimisation)
requirements.txt
```

## Dataset and licence
- **Dataset:** R. Islam, S. Ullah, S. Rahaman, J. H. Sheebly and S. R. Shaon, "Fabric Defect," Mendeley Data, V1, 2025, doi:10.17632/y62b4pfyz2.1. Licence: CC BY 4.0. The sample images are taken from this dataset.
- **Decision support only:** the inspector makes the final accept / rework / reject decision.
