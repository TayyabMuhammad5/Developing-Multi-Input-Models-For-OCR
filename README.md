# Developing Multi-Input Models For OCR

## Project Overview
DigiNsure Inc. is digitizing historical insurance claim documents to enhance claims processing. This project builds a multi-modal Optical Character Recognition (OCR) classification model using PyTorch. By combining both the **image** of the scanned document and its **textual insurance type** (home, life, auto, health, etc.), the model captures nuanced information to accurately classify IDs as primary or secondary.

## Dataset
- **File**: `ocr_insurance_dataset.pkl`
- **Format**: Contains image matrices and one-hot encoded insurance types, alongside mapping dictionaries for types and labels.

## Technologies Used
- **Python**: NumPy, Matplotlib, Pickle
- **Deep Learning**: PyTorch, `torch.nn`, `DataLoader`

## Methodology
1. **Data Loading & Inspection**: Loaded the serialized dataset and visualized the scanned document images alongside their ground-truth labels.
2. **Multi-Modal Architecture**: Designed a PyTorch Neural Network capable of taking multiple inputs (2D image tensors and 1D categorical tensors).
3. **Training & Evaluation**: Trained the model to fuse the visual and textual representations to accurately classify the document's ID type (Primary vs. Secondary).
