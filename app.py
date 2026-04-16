import io
import os
import json
import math
import random
from typing import Tuple, Dict, List

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# Optional ML imports
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

try:
    from skimage.feature import hog
    SKIMAGE_AVAILABLE = True
except Exception:
    SKIMAGE_AVAILABLE = False

try:
    import joblib
    JOBLIB_AVAILABLE = True
except Exception:
    JOBLIB_AVAILABLE = False


# ==================================
# 页面基础配置
# ==================================
st.set_page_config(
    page_title="图像识别课程作业演示系统",
    page_icon="🖼️",
    layout="wide"
)


# ==================================
# 一些全局常量
# ==================================
CLASS_NAMES = ["Knife", "Pistol"]
DEFAULT_IMAGE_SIZE = 128
MODEL_DIR = "models"
RESULTS_DIR = "results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ==================================
# 工具函数
# ==================================
def safe_softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-12)


def pil_to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def pil_to_gray(image: Image.Image) -> Image.Image:
    return image.convert("L")


def resize_pil(image: Image.Image, size: Tuple[int, int]) -> Image.Image:
    return image.resize(size)


def normalize_np(image_np: np.ndarray) -> np.ndarray:
    return image_np.astype(np.float32) / 255.0


def save_uploaded_file(uploaded_file, save_dir: str = "uploads") -> str:
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return save_path


def show_prediction_card(pred_label: str, probs: Dict[str, float], method_name: str):
    st.markdown(f"### 预测结果：{pred_label}")
    st.caption(f"当前方法：{method_name}")
    for k, v in probs.items():
        st.progress(float(v), text=f"{k}: {v:.2%}")


# ==================================
# 第1题：HOG + BoW + SVM 的演示函数
# 这里做成“可加载模型；没有模型时给出演示模式”
# ==================================
def extract_dense_hog_descriptors(
    image_gray: np.ndarray,
    patch_size=(32, 32),
    step_size=16,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2)
) -> np.ndarray:
    if not SKIMAGE_AVAILABLE:
        raise RuntimeError("当前环境未安装 scikit-image，无法提取 HOG 特征。")

    h, w = image_gray.shape
    ph, pw = patch_size
    descriptors = []

    for y in range(0, h - ph + 1, step_size):
        for x in range(0, w - pw + 1, step_size):
            patch = image_gray[y:y + ph, x:x + pw]
            feat = hog(
                patch,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                block_norm='L2-Hys',
                feature_vector=True
            )
            descriptors.append(feat)

    if len(descriptors) == 0:
        return np.zeros((1, 324), dtype=np.float32)
    return np.array(descriptors, dtype=np.float32)


def bow_histogram_from_descriptors(desc: np.ndarray, kmeans, vocab_size: int) -> np.ndarray:
    words = kmeans.predict(desc)
    hist, _ = np.histogram(words, bins=np.arange(vocab_size + 1))
    hist = hist.astype(np.float32)
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist.reshape(1, -1)


def demo_hog_bow_rule(image: Image.Image) -> Tuple[str, Dict[str, float], Dict]:
    """
    没有训练好的 sklearn 模型时，提供一个可运行的演示模式：
    使用边缘强度和长宽方向梯度做简单启发式判断。
    这不是正式训练模型，只用于网页演示不至于报错。
    """
    gray = np.array(resize_pil(pil_to_gray(image), (128, 128)), dtype=np.float32)

    if CV2_AVAILABLE:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    else:
        gx = np.gradient(gray, axis=1)
        gy = np.gradient(gray, axis=0)

    edge_x = float(np.mean(np.abs(gx)))
    edge_y = float(np.mean(np.abs(gy)))
    score_pistol = 0.5 + 0.01 * (edge_x - edge_y)
    score_pistol = min(max(score_pistol, 0.05), 0.95)
    score_knife = 1.0 - score_pistol

    probs = {"Knife": score_knife, "Pistol": score_pistol}
    pred = max(probs, key=probs.get)
    details = {
        "mean_abs_grad_x": edge_x,
        "mean_abs_grad_y": edge_y,
        "mode": "demo_rule"
    }
    return pred, probs, details


def predict_hog_bow_svm(image: Image.Image) -> Tuple[str, Dict[str, float], Dict]:
    model_path = os.path.join(MODEL_DIR, "hog_bow_svm.pkl")
    if JOBLIB_AVAILABLE and os.path.exists(model_path):
        bundle = joblib.load(model_path)
        kmeans = bundle["kmeans"]
        scaler = bundle["scaler"]
        clf = bundle["clf"]
        vocab_size = bundle.get("vocab_size", 60)
        class_names = bundle.get("class_names", CLASS_NAMES)

        gray = np.array(resize_pil(pil_to_gray(image), (128, 128)), dtype=np.uint8)
        desc = extract_dense_hog_descriptors(gray)
        hist = bow_histogram_from_descriptors(desc, kmeans, vocab_size)
        hist_scaled = scaler.transform(hist)

        if hasattr(clf, "predict_proba"):
            prob_values = clf.predict_proba(hist_scaled)[0]
        else:
            decision = clf.decision_function(hist_scaled)
            if np.ndim(decision) == 0:
                prob_values = np.array([1.0 - 1/(1+np.exp(-decision)), 1/(1+np.exp(-decision))])
            else:
                prob_values = safe_softmax(np.array(decision))

        probs = {class_names[i]: float(prob_values[i]) for i in range(len(class_names))}
        pred = max(probs, key=probs.get)
        return pred, probs, {"mode": "trained_model", "model_path": model_path}

    return demo_hog_bow_rule(image)


# ==================================
# 第3/4题：CNN / ResNet 演示
# 支持加载你本地训练好的 .pth；没有模型时就给出演示提醒
# ==================================
if TORCH_AVAILABLE:
    class SimpleCNN(nn.Module):
        def __init__(self, num_classes=2):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 16 * 16, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, num_classes)
            )

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x


    def conv3x3(in_planes, out_planes, stride=1):
        return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

    def conv1x1(in_planes, out_planes, stride=1):
        return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


    class BasicBlock(nn.Module):
        expansion = 1
        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = conv3x3(inplanes, planes, stride)
            self.bn1 = nn.BatchNorm2d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = conv3x3(planes, planes)
            self.bn2 = nn.BatchNorm2d(planes)
            self.downsample = downsample

        def forward(self, x):
            identity = x
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)
            out = self.bn2(out)
            if self.downsample is not None:
                identity = self.downsample(x)
            out += identity
            out = self.relu(out)
            return out


    class Bottleneck(nn.Module):
        expansion = 4
        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = conv1x1(inplanes, planes)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = conv3x3(planes, planes, stride)
            self.bn2 = nn.BatchNorm2d(planes)
            self.conv3 = conv1x1(planes, planes * self.expansion)
            self.bn3 = nn.BatchNorm2d(planes * self.expansion)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample

        def forward(self, x):
            identity = x
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            out = self.conv2(out)
            out = self.bn2(out)
            out = self.relu(out)
            out = self.conv3(out)
            out = self.bn3(out)
            if self.downsample is not None:
                identity = self.downsample(x)
            out += identity
            out = self.relu(out)
            return out


    class ResNet(nn.Module):
        def __init__(self, block, layers, num_classes=2):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(block, 64, layers[0])
            self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
            self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
            self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        def _make_layer(self, block, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes * block.expansion:
                downsample = nn.Sequential(
                    conv1x1(self.inplanes, planes * block.expansion, stride),
                    nn.BatchNorm2d(planes * block.expansion),
                )
            layers = [block(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes * block.expansion
            for _ in range(1, blocks):
                layers.append(block(self.inplanes, planes))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)
            return x


    def resnet18(num_classes=2):
        return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

    def resnet34(num_classes=2):
        return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)

    def resnet50(num_classes=2):
        return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes)


def preprocess_for_torch(image: Image.Image, image_size: int = 128) -> np.ndarray:
    image = pil_to_rgb(image).resize((image_size, image_size))
    arr = np.array(image, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return arr


def preprocess_for_resnet(image: Image.Image, image_size: int = 224) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image = pil_to_rgb(image).resize((image_size, image_size))
    arr = np.array(image, dtype=np.float32) / 255.0
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return arr


@st.cache_resource

def load_torch_model(model_choice: str, file_bytes: bytes = None):
    if not TORCH_AVAILABLE:
        return None

    if model_choice == "CNN":
        model = SimpleCNN(num_classes=2)
    elif model_choice == "ResNet18":
        model = resnet18(num_classes=2)
    elif model_choice == "ResNet34":
        model = resnet34(num_classes=2)
    elif model_choice == "ResNet50":
        model = resnet50(num_classes=2)
    else:
        return None

    if file_bytes is not None:
        buffer = io.BytesIO(file_bytes)
        state = torch.load(buffer, map_location="cpu")
        # 兼容 checkpoint / 纯 state_dict
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)

    model.eval()
    return model


def predict_with_torch_model(image: Image.Image, model_choice: str, uploaded_weight_file) -> Tuple[str, Dict[str, float], Dict]:
    if not TORCH_AVAILABLE:
        raise RuntimeError("当前环境未安装 torch，无法加载 CNN / ResNet 模型。")

    if uploaded_weight_file is None:
        raise RuntimeError("请先上传对应模型的 .pth 权重文件。")

    file_bytes = uploaded_weight_file.getvalue()
    model = load_torch_model(model_choice, file_bytes)

    if model_choice == "CNN":
        arr = preprocess_for_torch(image, 128)
    else:
        arr = preprocess_for_resnet(image, 224)

    x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(x).cpu().numpy()[0]
    probs_arr = safe_softmax(logits)
    probs = {CLASS_NAMES[i]: float(probs_arr[i]) for i in range(len(CLASS_NAMES))}
    pred = max(probs, key=probs.get)
    return pred, probs, {"logits": logits.tolist(), "mode": "uploaded_pth"}


# ==================================
# UI 部分
# ==================================
st.title("图像识别课程作业展示系统")
st.write("支持上传原始图片，并通过不同方法进行分类演示。你可以把它部署到 Streamlit，作为课程作业的网页展示界面。")

with st.sidebar:
    st.header("功能区")
    page = st.radio(
        "选择页面",
        ["项目说明", "在线预测", "结果对比", "使用说明"]
    )


if page == "项目说明":
    st.subheader("项目简介")
    st.markdown(
        """
本系统用于展示图像识别课程作业的 5 个部分中的模型效果，重点支持：

- 第 1 题：HOG + Bag of Words + SVM
- 第 3 题：CNN 模型测试
- 第 4 题：不同深度 ResNet 对比
- 第 5 题：将系统封装成可交互 Web 应用

当前页面可作为 GitHub 项目的首页展示说明。
        """
    )

    st.subheader("推荐项目目录")
    st.code(
        """project/
├─ streamlit_app.py
├─ requirements.txt
├─ README.md
├─ models/
│  ├─ hog_bow_svm.pkl              # 可选
│  ├─ simple_cnn.pth               # 可选
│  ├─ resnet18_knife_pistol.pth    # 可选
│  ├─ resnet34_knife_pistol.pth    # 可选
│  └─ resnet50_knife_pistol.pth    # 可选
└─ results/
   └─ metrics.json                 # 可选
""",
        language="text"
    )

elif page == "在线预测":
    st.subheader("上传图片并进行在线预测")

    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_image = st.file_uploader(
            "上传原始图片（jpg / png / jpeg）",
            type=["jpg", "jpeg", "png", "bmp", "webp"]
        )

        method = st.selectbox(
            "选择识别方法",
            [
                "HOG + BoW + SVM",
                "CNN",
                "ResNet18",
                "ResNet34",
                "ResNet50"
            ]
        )

        st.caption("说明：CNN / ResNet 需要你上传对应的 .pth 权重文件；HOG+BoW+SVM 可读取 models/hog_bow_svm.pkl，如果没有则进入演示模式。")

        uploaded_weight = None
        if method in ["CNN", "ResNet18", "ResNet34", "ResNet50"]:
            uploaded_weight = st.file_uploader(
                "上传对应模型的 .pth 权重文件",
                type=["pth", "pt"]
            )

        show_preprocessed = st.checkbox("显示预处理后的图像", value=True)
        run_btn = st.button("开始识别", type="primary")

    with col2:
        if uploaded_image is not None:
            image = Image.open(uploaded_image)
            st.image(image, caption="上传的原始图片", use_container_width=True)

    if uploaded_image is not None and run_btn:
        image = Image.open(uploaded_image)

        try:
            if method == "HOG + BoW + SVM":
                pred, probs, details = predict_hog_bow_svm(image)
            else:
                pred, probs, details = predict_with_torch_model(image, method, uploaded_weight)

            st.success("识别完成")
            show_prediction_card(pred, probs, method)

            if show_preprocessed:
                st.subheader("预处理结果")
                if method == "HOG + BoW + SVM":
                    gray_img = resize_pil(pil_to_gray(image), (128, 128))
                    st.image(gray_img, caption="灰度化 + 128×128", use_container_width=False)
                elif method == "CNN":
                    proc = preprocess_for_torch(image, 128)
                    proc_show = np.transpose(proc, (1, 2, 0))
                    st.image(proc_show, caption="CNN 输入（128×128）", use_container_width=False)
                else:
                    proc = preprocess_for_resnet(image, 224)
                    proc_show = np.transpose(proc, (1, 2, 0))
                    proc_show = (proc_show - proc_show.min()) / (proc_show.max() - proc_show.min() + 1e-8)
                    st.image(proc_show, caption=f"{method} 输入（224×224, 可视化后）", use_container_width=False)

            with st.expander("查看识别细节"):
                st.json(details)

        except Exception as e:
            st.error(f"识别失败：{e}")
            st.info("如果你使用 CNN / ResNet，请确认上传的是和当前模型结构对应的 .pth 文件。")

elif page == "结果对比":
    st.subheader("模型结果对比")
    st.write("你可以把前几题的最终结果填到这里，作为网页展示部分。")

    default_results = {
        "HOG+BoW+SVM": {
            "accuracy": 0.7722,
            "knife_f1": 0.85,
            "pistol_f1": 0.53
        },
        "CNN": {
            "accuracy": 0.8795,
            "knife_f1": 0.93,
            "pistol_f1": 0.69
        },
        "ResNet18": {
            "accuracy": 0.0,
            "knife_f1": 0.0,
            "pistol_f1": 0.0
        },
        "ResNet34": {
            "accuracy": 0.0,
            "knife_f1": 0.0,
            "pistol_f1": 0.0
        },
        "ResNet50": {
            "accuracy": 0.0,
            "knife_f1": 0.0,
            "pistol_f1": 0.0
        }
    }

    result_path = os.path.join(RESULTS_DIR, "metrics.json")
    if os.path.exists(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = default_results

    st.dataframe(results, use_container_width=True)

    st.info("你可以把第 4 题跑出来的 ResNet18/34/50 结果写入 results/metrics.json，这里就会自动展示。")

elif page == "使用说明":
    st.subheader("如何使用这个网页项目")
    st.markdown(
        """
### 1. 本地运行
在项目目录下执行：
```bash
streamlit run streamlit_app.py
```

### 2. 发布到 GitHub
把以下文件上传到仓库：
- streamlit_app.py
- requirements.txt
- README.md
- models/（可选，若模型文件较大可不上传，改为运行时手动上传）
- results/metrics.json（可选）

### 3. 发布到 Streamlit Cloud
- 用 GitHub 登录 Streamlit Cloud
- 选择你的仓库
- 主文件设置为 `streamlit_app.py`
- 点击部署

### 4. 关于模型文件
- HOG+BoW+SVM：优先读取 `models/hog_bow_svm.pkl`
- CNN/ResNet：建议在网页中手动上传 `.pth` 文件，避免 GitHub 仓库过大
        """
    )

st.markdown("---")
st.caption("作者：图像识别课程作业演示系统 | 支持上传原始图片、展示多种分类方法、适合 GitHub + Streamlit 部署")
