# ParkSense — Smart Parking

ParkSense looks at a parking-lot camera image and classifies every parking space in it as **Empty** or **Occupied**. It comes with a Streamlit dashboard that draws each space on the image, counts the free ones and lists their numbers.

The project was built as a Pattern Recognition course project on the PKLot dataset and compares classical machine learning (HOG/LBP features with KNN, SVM, Random Forest, Extra Trees, Hist Gradient Boosting) against a small CNN trained from scratch and two fine-tuned pretrained networks (MobileNetV2, ResNet18).

## Results

`results/metrics.csv` holds the numbers the dashboard displays:

| Model | Accuracy | Precision | Recall | F1 | Test crops |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.9918 | 1.0000 | 0.9835 | 0.9917 | 4,000 |
| SVM | 0.9990 | 1.0000 | 0.9980 | 0.9990 | 4,000 |
| Extra Trees | 0.9956 | 0.9941 | 0.9965 | 0.9953 | 104,653 |
| Random Forest | 0.9930 | 0.9911 | 0.9941 | 0.9926 | 104,653 |
| Hist Gradient Boosting | 0.9905 | 0.9905 | 0.9893 | 0.9899 | 104,653 |
| CNN (scratch) | 0.9964 | 0.9962 | 0.9962 | 0.9962 | 104,653 |
| MobileNetV2 | 0.9976 | 0.9967 | 0.9981 | 0.9974 | 104,653 |
| ResNet18 | 0.9983 | 0.9975 | 0.9988 | 0.9981 | 104,653 |

**Read this table in two halves.** KNN and SVM were measured on a balanced sample of **4,000 test crops** (and trained on 10,000). The other six models were measured on all **104,653 test crops**. The two groups are not directly comparable: different test sets, and the 4,000-crop sample is class-balanced while the full split is not. A higher number in the top two rows does not mean a better model.

## How the pipeline works

### Part A — Preprocessing and group-wise splits

- Downloads PKLot (about 4.56 GB, from the Hugging Face mirror below) and parses the XML annotation of every image.
- Keeps spaces that have an occupancy label: 719,528 polygons extracted, 25,773 dropped for a missing label, leaving **693,755** labelled crops from **12,416** images across the three cameras PUCPR, UFPR04 and UFPR05.
- Splits **by group, not by crop**: a group is a camera plus date plus image, so no image and no scene ever lands in two splits. Result: 67 train groups, 17 validation groups, 15 test groups, which gives 481,635 / 107,467 / 104,653 crops. The notebook asserts zero group and zero image overlap.
- Masks each space polygon, pads it to a square and resizes to 128×128, and computes the normalisation mean and std on the training split only (mean RGB 0.314, 0.312, 0.299).

### Part A2 — HOG and LBP features with KNN and SVM

- Balanced sample: 10,000 training crops, 2,000 validation crops, 4,000 test crops, all drawn from the Part A splits.
- Features: HOG with 9 orientations, 16×16 cells, 2×2 blocks and L2-Hys normalisation (1,764 values), LBP (160 values), and the two concatenated (1,924 values).
- Both classifiers are tuned on the validation split only: SVM lands on an RBF kernel with C=10 and gamma=scale, KNN on k=3 with distance weights.
- Test accuracy: KNN 0.9918, SVM 0.9990, both on HOG features, both saved as `.joblib` bundles (scaler plus model).

### Part B — PCA, K-Means, t-SNE and anomaly detection

- 12,000 balanced training crops and 2,000 test crops, HOG features, standardised.
- PCA: 90% of the variance needs 237 components; 95% is not reached within 300 components (best 92.5%). The first two components keep only 19.4%, so the data does not compress to a 2-D picture. Clustering runs on the first 50 components, which keep 67.1%.
- K-Means: swept k = 2 to 10. The best silhouette score is at k = 2, but with k = 2 the clusters do not match the occupancy labels: ARI 0.0027 on train, **0.0025 on the held-out test split**, purity 0.527. The clusters follow the camera instead, cluster 0 is 86% PUCPR.
- t-SNE projection for a visual check, coloured by label, site and weather.
- Anomaly detection: Isolation Forest at 2% contamination flags 240 crops; a Mahalanobis distance at the 98th percentile flags 240; the two agree on 32. Anomalies cluster on UFPR04 (about 10% of its crops) rather than on one class.

### Part C — CNN, transfer learning and tree classifiers

- CNN from scratch: 4 conv-batchnorm-ReLU-maxpool blocks, global average pooling, dropout and a linear head, 389,890 parameters, 25.2 minutes on a Colab T4. A small search over 5 configurations (learning rate, batch size, dropout, Adam vs SGD) picks the base configuration on validation F1, never on test.
- MobileNetV2 (ImageNet weights, last blocks fine-tuned, 2,226,434 parameters, 16.3 minutes) and ResNet18 (ImageNet weights, layer3 and layer4 fine-tuned, 11,177,538 parameters, 19.7 minutes).
- Tree-based classifiers on HOG features: Random Forest (120 trees), Extra Trees (140 trees) and Hist Gradient Boosting, trained on 6,000 training crops and 5,000 validation crops. The winner is chosen on validation F1 only (Extra Trees, 0.9972) and then evaluated once on the full 104,653-crop test split.
- All deep models and the tree models are evaluated on the same 104,653 test crops.

### Part D — Permutation importance and Grad-CAM

- Permutation importance over the 1,764 HOG features, to show which cells of the image the tree model leans on.
- Grad-CAM on the fine-tuned ResNet18, overlaying the heat map on the crop the model got right and on one it got wrong.
- Class distribution per split and a combined accuracy chart that pulls the Part 4 and Part 5 metric files.

### Dashboard prediction

The dashboard's **Live demo** page runs two kinds of prediction. Upload a whole parking-lot image plus the matching camera XML and it predicts every space in one batch: it draws green polygons with the space number for free spaces and red for occupied ones, counts occupancy and offers the table as a CSV. Or upload a single space crop for one prediction with its confidence. There is no live webcam or video capture in this repository: the demo works on uploaded images.

## Repository structure

```
parksense/
├── app.py                  Streamlit dashboard
├── requirements.txt
├── README.md
├── ParkSense_clean.ipynb   the whole pipeline, one notebook
├── models/                 trained models the dashboard loads
│   ├── person2_svm_hog.joblib
│   ├── person2_knn_hog.joblib
│   ├── parksense_best_model.joblib
│   ├── cnn_scratch.pth
│   ├── mobilenetv2.pth
│   └── resnet18.pth
├── results/                numbers and figures the dashboard shows
│   ├── metrics.csv
│   ├── hog_lbp.png
│   ├── cm_classical.png
│   ├── cm_deep.png
│   └── cm_trees.png
└── cameras/                space polygons for the three PKLot cameras
    ├── PUCPR.xml
    ├── UFPR04.xml
    └── UFPR05.xml
```

`app.py` reads exactly these three folders, next to itself. A file in the wrong folder is the same as a missing file to the app.

## Run the notebook

1. Open `ParkSense_clean.ipynb` in Google Colab and switch the runtime to GPU (Runtime → Change runtime type → T4 GPU).
2. Run all cells from top to bottom. The first cell downloads PKLot (about 4.56 GB) and extracts it, which takes a few minutes.
3. Parts write to `/content/processed`, `/content/parkp3/outputs`, `/content/p4_outputs` and `/content/advanced_ml_outputs`. Training the three deep models takes about an hour in total on a T4; the classical parts take seconds to minutes.
4. The last cell copies the six model files into a `models/` folder, copies one XML per camera into `cameras/`, writes a `versions.txt`, and downloads the result as `ParkSense_models.zip`. Unzip it next to `app.py`.
5. The figures in `results/` are not produced by that export cell. Copy them from the notebook outputs by hand: `metrics.csv`, `hog_lbp.png` and the three confusion-matrix images.

Training is the slow part and it is deterministic apart from GPU non-determinism; the seed is 42 throughout.

## Run the dashboard locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.10 or newer is recommended. `requirements.txt` pins scikit-learn 1.6.1, scikit-image 0.25.2 and joblib 1.6.0, because the `.joblib` bundles were pickled with those versions. The dashboard needs `models/`, `results/` and `cameras/` beside `app.py`; without models it shows a warning instead of the demo.

The pages are: Overview, Dataset, Methodology & models, Comparison, Live demo. The Comparison page reads `results/metrics.csv` and warns in its caption that KNN and SVM were tested on 4,000 crops while the rest were tested on 104,653.

## Missing artifacts

`app.py` lists six models. Three of them are in `models/`:

- `parksense_best_model.joblib` (Extra Trees)
- `cnn_scratch.pth`
- `mobilenetv2.pth`

These three are still missing and the Live demo will not offer them until they are added to `models/`:

- `person2_svm_hog.joblib`
- `person2_knn_hog.joblib`
- `resnet18.pth`

The notebook produces all three (Part A2 saves the SVM and KNN bundles, Part 4 saves the ResNet18 weights); they were simply not uploaded. Nothing else in the repository is referenced by `app.py` and missing.

## Limitations

- **K-Means does not recover occupancy.** With k = 2 it scores an ARI of about 0.0025 on the test split. Its clusters track the camera site, not empty versus occupied. Occupancy is not the dominant direction of variation in raw HOG space.
- **The KNN and SVM numbers are not comparable with the rest.** They come from a balanced 4,000-crop test sample and 10,000 training crops; the other six models were trained on far more data and tested on all 104,653 crops. The table above is two experiments, not one leaderboard.
- **There is no standalone side-by-side comparison that puts the Person 2 models on the same axis as the other six.** The combined comparison chart reads only the deep-learning and tree-model metric files, so KNN and SVM appear only in their own section. Treating their accuracy as directly comparable with the CNNs would be wrong twice over: different test set and different training budget.
- **Training budgets differ between model families** (6,000 crops for the trees, 10,000 for KNN/SVM, 60,000 for the CNNs), so part of every gap is data volume, not the method.
- **One dataset, three fixed cameras.** PKLot covers PUCPR, UFPR04 and UFPR05 in sunny, cloudy and rainy weather. A model trained here is not shown to transfer to a new camera angle or to conditions PKLot does not contain, such as night.
- **Prediction is per uploaded image.** There is no video or webcam stream handling, so nothing here tracks how long a space stays free.
- **Class order is fixed.** The models assume index 0 = Empty and 1 = Occupied, which is how the crops were labelled.

## Data

PKLot, the parking lot database from UFPR: <https://web.inf.ufpr.br/vri/databases/parking-lot-database/>. The notebook downloads the 4.56 GB archive from the Hugging Face mirror <https://huggingface.co/datasets/teenygrad/pklot>, which is the same data packaged as a single tar file.
