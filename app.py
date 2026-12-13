from pathlib import Path
import xml.etree.ElementTree as ET

import streamlit as st

# Heavy third-party libraries (cv2, numpy, pandas, joblib, scikit-image, torch) are imported
# inside the functions that use them, so the first page paints before they are loaded.

ROOT = Path(__file__).resolve().parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"
CLASSES = ["Empty", "Occupied"]
MODEL_FILES = {
    "SVM (HOG)": "person2_svm_hog.joblib",
    "KNN (HOG)": "person2_knn_hog.joblib",
    "Best tree model (HOG)": "parksense_best_model.joblib",
    "CNN (scratch)": "cnn_scratch.pth",
    "MobileNetV2": "mobilenetv2.pth",
    "ResNet18": "resnet18.pth",
}
METHODS = {
    "SVM": "RBF-kernel classifier on 1764 HOG features (C=10).",
    "KNN": "Majority vote of the 3 nearest training crops in HOG space, weighted by distance.",
    "Random Forest": "120 decision trees on random subsets of data and HOG features.",
    "Extra Trees": "140 trees with randomised split thresholds.",
    "Hist Gradient Boosting": "Trees added one by one, each correcting earlier errors.",
    "CNN (scratch)": "4 Conv-BatchNorm-ReLU-MaxPool blocks, global pooling, linear head.",
    "MobileNetV2": "ImageNet-pretrained lightweight network, fine-tuned on the last 4 blocks.",
    "ResNet18": "ImageNet-pretrained residual network, fine-tuned on layer3 and layer4.",
}

st.set_page_config(page_title="ParkSense | Smart Parking", page_icon="🅿️", layout="wide")


def show_image(name):
    path = RESULTS / name
    if path.exists():
        st.image(str(path))


@st.cache_resource
def load_model(name):
    path = MODELS / MODEL_FILES[name]
    if path.suffix == ".joblib":
        import joblib
        return joblib.load(path)

    import torch
    from torch import nn
    from torchvision import models

    if name == "CNN (scratch)":
        class SimpleCNN(nn.Module):
            def __init__(self):
                super().__init__()
                def block(i, o):
                    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                         nn.ReLU(inplace=True), nn.MaxPool2d(2))
                self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, 2))

            def forward(self, x):
                return self.classifier(self.pool(self.features(x)))
        net = SimpleCNN()
    elif name == "MobileNetV2":
        net = models.mobilenet_v2()
        net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.last_channel, 2))
    else:
        net = models.resnet18()
        net.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(net.fc.in_features, 2))
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def predict(crops, name):
    import numpy as np
    model = load_model(name)
    if isinstance(model, dict):
        import cv2
        from skimage.feature import hog
        X = np.array([hog(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), orientations=9, pixels_per_cell=(16, 16),
                          cells_per_block=(2, 2), block_norm="L2-Hys") for c in crops], np.float32)
        if "scaler" in model:
            X = model["scaler"].transform(X)
        clf = model["model"]
        pred = clf.predict(X)
        conf = clf.predict_proba(X).max(1) if hasattr(clf, "predict_proba") else [None] * len(X)
        return pred, conf

    import torch
    if name == "CNN (scratch)":
        mean, std = [0.314186, 0.311966, 0.298566], [0.317459, 0.314234, 0.305291]
    else:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    x = np.stack([c[..., ::-1] for c in crops]).astype(np.float32) / 255
    x = torch.from_numpy(((x - mean) / std).astype(np.float32)).permute(0, 3, 1, 2)
    with torch.no_grad():
        probs = torch.cat([model(b).softmax(1) for b in x.split(64)])
    return probs.argmax(1).numpy(), probs.max(1).values.numpy()


def extract_crop(image, poly):
    import cv2
    import numpy as np
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    x, y, w, h = cv2.boundingRect(poly)
    x0, y0 = max(x, 0), max(y, 0)
    roi = image[y0:y + h, x0:x + w]
    if roi.size == 0:
        return None
    roi = cv2.bitwise_and(roi, roi, mask=mask[y0:y + h, x0:x + w])
    ch, cw = roi.shape[:2]
    s = max(ch, cw)
    square = np.zeros((s, s, 3), np.uint8)
    square[(s - ch) // 2:(s - ch) // 2 + ch, (s - cw) // 2:(s - cw) // 2 + cw] = roi
    return cv2.resize(square, (128, 128), interpolation=cv2.INTER_AREA)


def _parse_spaces(source):
    import numpy as np
    spaces = []
    for space in ET.parse(source).getroot().findall("space"):
        points = [[int(p.get("x")), int(p.get("y"))] for p in space.iter() if p.tag.lower() == "point"]
        if len(points) >= 3:
            spaces.append((space.get("id"), np.array(points, np.int32), space.get("occupied")))
    return spaces


@st.cache_data(show_spinner=False)
def _read_spaces_cached(path):
    return _parse_spaces(path)


def read_spaces(xml_file):
    if isinstance(xml_file, (str, Path)):
        return _read_spaces_cached(str(xml_file))
    return _parse_spaces(xml_file)


def read_image(upload):
    import cv2
    import numpy as np
    return cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def overview():
    st.subheader("Idea")
    st.write("Drivers waste time looking for a free space. ParkSense looks at each parking space "
             "in a camera image and classifies it as **Empty** or **Occupied**.")
    st.subheader("Objectives")
    st.markdown("- Prepare PKLot crops with one shared, group-wise split.\n"
                "- Compare classical ML, a CNN built from scratch and transfer learning.\n"
                "- Show free and occupied spaces in an interactive demo.")


def dataset():
    import pandas as pd
    st.write("**PKLot**: 3 camera views (PUCPR, UFPR04, UFPR05) in sunny, cloudy and rainy weather.")
    a, b, c = st.columns(3)
    a.metric("Images", "12,416")
    b.metric("Labelled spaces", "693,755")
    c.metric("Input size", "128×128")
    split = pd.DataFrame({"Empty": [247179, 55302, 55497], "Occupied": [234456, 52165, 49156]},
                         index=["1. Train", "2. Validation", "3. Test"])
    st.bar_chart(split, stack=False)
    st.dataframe(split)


def methodology():
    st.markdown("1. Parse annotations and drop spaces without a label.\n"
                "2. Mask each space polygon, pad to a square, resize to 128×128.\n"
                "3. Split by site and date (about 70/15/15).\n"
                "4. Extract HOG and LBP features; explore with PCA, K-Means, t-SNE and anomaly detection.\n"
                "5. Train classical models, a CNN and pretrained networks.\n"
                "6. Evaluate on the test split and explain with permutation importance and Grad-CAM.")
    st.subheader("Models")
    for name, text in METHODS.items():
        with st.expander(name):
            st.write(text)
    st.subheader("Features and clustering")
    show_image("hog_lbp.png")
    st.write("K-Means with k=2 did not separate Empty from Occupied (test ARI 0.0025): "
             "its clusters follow the camera site instead.")


def comparison():
    path = RESULTS / "metrics.csv"
    if not path.exists():
        st.info("results/metrics.csv is missing.")
        return
    import pandas as pd
    df = pd.read_csv(path)
    st.dataframe(df, hide_index=True)
    st.caption("KNN and SVM were tested on a balanced sample of 4,000 crops; the other models on all "
               "104,653 test crops. Compare the two groups with care.")
    metric = st.selectbox("Metric", ["accuracy", "precision", "recall", "f1"])
    st.bar_chart(df.set_index("model")[metric], horizontal=True)
    st.subheader("Confusion matrices")
    for title, name in [("KNN and SVM", "cm_classical.png"), ("Deep learning", "cm_deep.png"),
                        ("Best tree model", "cm_trees.png")]:
        st.write(title)
        show_image(name)


def demo():
    import cv2
    import numpy as np
    import pandas as pd
    available = [n for n, f in MODEL_FILES.items() if (MODELS / f).exists()]
    if not available:
        st.warning("No models found. Run the last notebook cell and copy its models folder next to app.py.")
        return
    name = st.selectbox("Model", available)
    mode = st.radio("Input", ["Parking lot image", "Single space crop"], horizontal=True)
    image_file = st.file_uploader("Image", type=["jpg", "jpeg", "png"])

    if mode == "Single space crop":
        if image_file:
            image = read_image(image_file)
            pred, conf = predict([cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)], name)
            st.image(image, channels="BGR", width=250)
            st.success(CLASSES[int(pred[0])] + (f" ({conf[0]:.1%})" if conf[0] is not None else ""))
        return

    cameras = {p.stem: p for p in sorted((ROOT / "cameras").glob("*.xml"))}
    camera = st.selectbox("Camera", list(cameras) + ["Other (upload XML)"])
    xml_file = cameras.get(camera) or st.file_uploader("Space positions (XML)", type=["xml"])
    if not (image_file and xml_file):
        return
    image = read_image(image_file)
    spaces = [(i, p, t, extract_crop(image, p)) for i, p, t in read_spaces(xml_file)]
    spaces = [s for s in spaces if s[3] is not None]
    if not spaces:
        st.error("No parking spaces were found in this XML for this image.")
        return
    pred, conf = predict([s[3] for s in spaces], name)

    rows = []
    for (space_id, poly, _, _), p, c in zip(spaces, pred, conf):
        cv2.polylines(image, [poly], True, (0, 0, 255) if p else (0, 200, 0), 3)
        if not p:
            x, y = poly.mean(0).astype(int)
            cv2.putText(image, str(space_id), (int(x) - 10, int(y) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        rows.append({"space": space_id, "prediction": CLASSES[int(p)],
                     "confidence": None if c is None else round(float(c), 3)})
    occupied = int(np.sum(pred))
    a, b, c = st.columns(3)
    a.metric("Empty", len(spaces) - occupied)
    b.metric("Occupied", occupied)
    c.metric("Occupancy", f"{occupied / len(spaces):.0%}")
    st.image(image, channels="BGR", caption="Green = empty (with space number), red = occupied")
    free = [str(r["space"]) for r in rows if r["prediction"] == "Empty"]
    st.success("Free spaces: " + ", ".join(free) if free else "The parking lot is full.")
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True)
    st.download_button("Download predictions", table.to_csv(index=False), "predictions.csv")


PAGES = {"Overview": overview, "Dataset": dataset, "Methodology & models": methodology,
         "Comparison": comparison, "Live demo": demo}
page = st.sidebar.radio("Page", list(PAGES))
st.title("🅿️ ParkSense — Smart Parking")
PAGES[page]()
