# XRD Crystal System Classifier

A 1D-CNN that identifies the **crystal system** of an inorganic material 
from its X-ray diffraction (XRD) pattern.

**Live demo:** [link — to be added after Streamlit Cloud deployment]

---

## Overview

Crystallographic structure identification traditionally requires expert 
analysis of XRD patterns — labor-intensive and time-consuming. This project 
applies a lightweight convolutional neural network to automate the first 
step of that workflow: predicting one of 7 crystal systems (cubic, hexagonal, 
tetragonal, orthorhombic, monoclinic, triclinic, trigonal) directly from a 
1D XRD pattern.

**Portfolio note:** This is a *portfolio demonstration* that bridges Ph.D. 
research in nanophysics with modern machine learning workflows, built as 
part of the UT Austin McCombs Post Graduate Program in AI & Machine Learning.

---

## Approach

**Data pipeline**
- Downloaded 2,901 stable inorganic crystal structures from the 
  [Materials Project](https://next-gen.materialsproject.org/) database
- Filtered for binary/ternary/quaternary compositions with energy above 
  hull < 0.1 eV
- Computed physics-based XRD patterns using pymatgen's `XRDCalculator` 
  (Cu Kα radiation, 20°–80° 2θ, 0.02° resolution)
- Normalized intensity per pattern to [0, 1]

**Model architecture (44,000 parameters)**
```
Input (1, 3000)
  → Conv1d(1→32, kernel=7) + ReLU + MaxPool1d(4)
  → Conv1d(32→64, kernel=5) + ReLU + MaxPool1d(4)
  → Conv1d(64→128, kernel=3) + ReLU + MaxPool1d(4)
  → AdaptiveAvgPool1d(1)
  → Linear(128→64) + ReLU + Dropout(0.3)
  → Linear(64→7)
```

**Training**
- PyTorch, Adam optimizer (lr=1e-3), CrossEntropyLoss
- 70% train / 15% val / 15% test (stratified)
- 20 epochs, batch size 32

---

## Results (v1)

| Model | Test Accuracy |
|---|---|
| Random guess (7 classes) | 14.3% |
| Logistic regression baseline | 44.3% |
| **1D-CNN (this work)** | **49.3%** |

Confusion analysis shows physics-consistent errors:
- Monoclinic ↔ Triclinic (both lowest-symmetry)
- Hexagonal ↔ Trigonal (share hexagonal lattice)
- Orthorhombic ↔ Monoclinic (adjacent in symmetry hierarchy)

**Known v1 limitations**
- Class imbalance: `tetragonal` under-represented (167 vs. ~500 for others) 
  → systematic misclassification of tetragonal samples
- CPU-only training limited to 20 epochs; validation loss still trending 
  down at final epoch

**v2 improvements planned**
- Class-weighted loss (balances the tetragonal under-representation)
- GPU training with 50–100 epochs
- Learning rate scheduling
- Target: 65–75% test accuracy

---

## Repository contents

```
xrd-classifier/
├── streamlit_app.py           # The Streamlit demo application
├── requirements.txt           # Python dependencies
├── xrd_classifier_v1.pth      # Trained model weights (v1)
├── real_examples.json         # Real Materials Project examples for demo
├── README.md                  # This file
└── .gitignore
```

All files sit at the top level — no subdirectories. Simple to work with 
locally and to deploy on Streamlit Cloud.

---

## Try locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Browser opens at `http://localhost:8501`.

---

## Author

**Amba Prasad**  
Ph.D. Candidate, Nanophysics · UT Austin McCombs AI/ML PG Program  
Alpharetta, GA

---

## License

MIT
