如何使用YOLOv8训练密集行人数据集 通过训练出的行人检测权重pt模型 建立深度学习yolov8密集行人检测系统
@[toc]

密集行人数据集

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fda0d5f76a6647c68a151a4dfcea0102.png)
 训练集15000张 验证集4300张
yolo格式，
train val test已经划分好
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a9c769306c8847dd9ce5ff446d9f8f63.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/464020e73dc341fc8c4f502000691f34.png)
使用YOLOv8训练密集行人数据集（包含15000张训练图像、4370张验证图像，并且已经按照YOLO格式划分好），代码示例仅供参考。

### 一、准备工作

#### 安装依赖

首先，确保安装了必要的库。YOLOv8可以通过Ultralytics的官方包进行安装：

```bash
pip install ultralytics
```

#### 数据集组织

确保你的数据集按照以下结构组织：

```
dense_pedestrian_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

每个`.jpg`图像文件都有一个对应的`.txt`标签文件，格式为YOLO（类别ID 中心x 中心y 宽度 高度），所有坐标均归一化。

### 二、创建YAML配置文件

创建一个名为`data.yaml`的文件，用于描述数据集的位置和类别信息。假设只有一个类别“person”：

```yaml
train: ./dense_pedestrian_dataset/images/train
val: ./dense_pedestrian_dataset/images/val
test: ./dense_pedestrian_dataset/images/test

nc: 1  # 类别数量
names: ['person']  # 类别名称
```

### 三、训练模型

#### 加载预训练模型并开始训练

下面是一个Python脚本示例，展示如何加载YOLOv8的预训练模型并开始训练：

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')  # 或者选择其他预训练模型如 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'

# 训练模型
results = model.train(data='path/to/data.yaml',  # data.yaml 文件路径
                      imgsz=640,                  # 输入图片尺寸
                      epochs=100,                 # 训练轮数
                      batch=16,                   # 批次大小
                      name='dense_pedestrian_detection', # 实验名称
                      device='0' if torch.cuda.is_available() else 'cpu')  # 使用GPU或CPU
```

如果直接从命令行运行训练命令，可以使用如下命令：

```bash
yolo task=detect mode=train model=yolov8s.pt data=path/to/data.yaml epochs=100 imgsz=640 batch=16 name=dense_pedestrian_detection device=0
```

### 四、评估模型性能

训练完成后，可以在验证集上评估模型性能：

```bash
yolo task=detect mode=val model=runs/detect/dense_pedestrian_detection/weights/best.pt data=path/to/data.yaml
```

这将输出模型的精度指标，例如 mAP@0.5, mAP@0.5:0.95 等。

### 五、推理与部署

#### 单图推理

```python
from ultralytics import YOLO
import cv2
from PIL import Image

model = YOLO('runs/detect/dense_pedestrian_detection/weights/best.pt')
results = model('path/to/image.jpg')

for r in results:
    im_array = r.plot()
    im = Image.fromarray(im_array[..., ::-1])  # 转换颜色通道顺序
    im.show()  # 显示结果
```

#### 视频或摄像头实时检测

```python
def detect_video(video_path=0):  # 默认使用摄像头
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        annotated_frame = results[0].plot()
        cv2.imshow("Pedestrian Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # 按 q 键退出
            break
    cap.release()
    cv2.destroyAllWindows()

# 使用示例
detect_video()  # 使用摄像头
# 或者指定视频路径
# detect_video('path/to/video.mp4')
```

### 六、模型导出

为了便于在不同平台上部署，可以将模型导出为不同的格式：

#### 导出为 ONNX 格式

```bash
yolo export model=best.pt format=onnx
```

#### 导出为 TensorRT（NVIDIA 设备）

```bash
yolo export model=best.pt format=engine device=0
```

#### 导出为 OpenVINO（Intel 设备）

```bash
yolo export model=best.pt format=openvino
```

要根据训练好的 **YOLOv8 权重文件**（如 `best.pt`）建立一个完整的 **深度学习密集行人检测系统**，同学需要从以下几个核心模块来构建：

---

## 🧠 一、系统目标

使用训练好的 YOLOv8 模型权重，实现对图像或视频中密集行人的实时检测，并具备以下功能：

- 图像检测
- 视频流/摄像头检测
- RTSP 流检测
- 结果可视化
- 可视化边界框 + 类别标签
- 性能统计（FPS、置信度分布等）
- 支持 Web 或 GUI 界面
- 可部署到服务器或边缘设备

---

## 📁 二、系统结构设计

```
行人检测系统
├── 模型加载模块（加载 best.pt）
├── 推理模块（图片 / 视频 / RTSP 流）
├── 结果解析与绘制模块
├── 性能统计模块（FPS、类别计数）
├── 用户界面模块（GUI 或 Web 前端）
└── 部署模块（本地 / Docker / 边缘设备）
```

---

## 🛠️ 三、详细代码实现

### ✅ 1. 安装依赖

```bash
pip install ultralytics opencv-python numpy PyQt5 flask streamlit
```

---

### ✅ 2. 加载模型并进行图像推理

#### 📌 示例：YOLOv8 模型加载与图像检测

```python
from ultralytics import YOLO
import cv2

# 加载训练好的模型权重
model = YOLO('runs/detect/train/weights/best.pt')  # 替换为你自己的路径

def detect_image(image_path):
    results = model(image_path, conf=0.3)  # 设置置信度阈值
    result = results[0]

    # 获取图像并绘制结果
    annotated_frame = result.plot()
    cv2.imshow("Detection Result", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 使用示例
detect_image("path/to/test.jpg")
```

---

### ✅ 3. 实时视频流检测（支持摄像头 / RTSP）

```python
def detect_video(source=0):  # source 可为摄像头索引或 RTSP 地址
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("无法打开视频源")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.3)
        annotated_frame = results[0].plot()

        cv2.imshow("Live Detection", annotated_frame)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# 使用摄像头
detect_video()

# 使用 RTSP 流
# detect_video("rtsp://admin:password@192.168.1.100:554/stream1")
```

---

### ✅ 4. 结果解析与输出信息

```python
def parse_results(results):
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            xyxy = box.xyxy.tolist()[0]
            label = result.names[cls_id]
            detections.append({
                "class": label,
                "confidence": conf,
                "bbox": xyxy
            })
    return detections

# 示例调用
results = model("test.jpg")
print(parse_results(results))
```

输出格式如下：

```json
[
  {
    "class": "person",
    "confidence": 0.78,
    "bbox": [x1, y1, x2, y2]
  },
  ...
]
```

---

### ✅ 5. GUI 界面（PyQt5 示例）

```python
import sys
from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QPushButton, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt

class DetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("行人检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.label = QLabel(self)
        self.label.resize(800, 500)
        self.label.setAlignment(Qt.AlignCenter)

        self.btn = QPushButton("选择图片", self)
        self.btn.move(350, 550)
        self.btn.clicked.connect(self.open_image)

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)")
        if file_name:
            results = model(file_name)
            im_array = results[0].plot()
            qimg = QImage(im_array.data, im_array.shape[1], im_array.shape[0], QImage.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(qimg)
            self.label.setPixmap(pixmap.scaled(self.label.size(), Qt.KeepAspectRatio))

app = QApplication(sys.argv)
window = DetectionApp()
window.show()
sys.exit(app.exec_())
```

---

### ✅ 6. Web API 接口（Flask 示例）

```python
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads/'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']
    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    results = model(path)
    detections = parse_results(results)

    return jsonify(detections)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

启动后可通过 POST 请求上传图片进行行人检测：

```bash
curl -X POST http://localhost:5000/detect -F "image=@test.jpg"
```

---

### ✅ 7. 模型导出用于部署

```bash
# 导出为 ONNX 格式
yolo export model=best.pt format=onnx

# 导出为 TensorRT（NVIDIA 设备）
yolo export model=best.pt format=engine device=0

# 导出为 OpenVINO（Intel 设备）
yolo export model=best.pt format=openvino
```

---



---

以上文字及代码仅供参考学习。
