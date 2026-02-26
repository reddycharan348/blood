from flask import Flask, request, render_template_string, redirect
import numpy as np
import onnxruntime as ort
from PIL import Image
import os
import io
import base64

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB limit

# Load ONNX model
model_path = "bloodgroup.onnx"
if os.path.exists(model_path):
    sess = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
else:
    sess = None

class_labels = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']
blood_group_emojis = {
    'A+': '🅰️➕', 'A-': '🅰️➖',
    'B+': '🅱️➕', 'B-': '🅱️➖',
    'AB+': '🆎➕', 'AB-': '🆎➖',
    'O+': '🅾️➕', 'O-': '🅾️➖'
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Blood Group Detection</title>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box;font-family:'Poppins',sans-serif}
body{background:linear-gradient(135deg,#8e2de2,#4a00e0);min-height:100vh;display:flex;justify-content:center;align-items:center}
.container{background:white;width:95%;max-width:500px;padding:40px 30px;border-radius:20px;box-shadow:0 20px 40px rgba(0,0,0,0.2);text-align:center;animation:fadeIn 1s}
@keyframes fadeIn{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
h1{font-size:24px;color:#4a00e0;margin-bottom:10px}
p{font-size:14px;color:#777;margin-bottom:25px}
.upload-box{border:2px dashed #4a00e0;padding:25px;border-radius:15px;margin-bottom:20px;cursor:pointer;transition:.3s}
.upload-box:hover{background:#f3f0ff}
input[type=file]{display:none}
.btn{background:linear-gradient(135deg,#8e2de2,#4a00e0);color:white;border:none;padding:12px 25px;border-radius:30px;cursor:pointer;transition:.3s}
.btn:hover{transform:scale(1.05);box-shadow:0 10px 20px rgba(0,0,0,0.2)}
.result{margin-top:25px;padding:20px;background:#f3f0ff;border-radius:15px}
.result h2{color:#4a00e0;margin-bottom:10px}
.conf{font-size:14px;color:#555}
img{margin-top:15px;width:150px;border-radius:10px;box-shadow:0 10px 20px rgba(0,0,0,0.2)}
footer{margin-top:25px;font-size:12px;color:#aaa}
</style>
</head>
<body>
<div class="container">
<h1>🩸 AI Blood Group Detection</h1>
<p>Upload a fingerprint image to predict blood group instantly</p>
<form method="POST" enctype="multipart/form-data">
<label class="upload-box">
📂 Click to Upload Fingerprint Image
<input type="file" name="file" required>
</label><br>
<button type="submit" class="btn">Predict Blood Group</button>
</form>
{% if prediction %}
<div class="result">
<h2>{{ prediction }}</h2>
<div class="conf">Confidence: {{ confidence }}</div>
{% if image_data %}
<img src="data:image/png;base64,{{ image_data }}">
{% endif %}
</div>
{% endif %}
<footer>Powered by ONNX AI Model • Developed by Elu 🚀</footer>
</div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)

        if file and sess:
            try:
                img_bytes = file.read()
                img = Image.open(io.BytesIO(img_bytes)).convert('L').resize((128, 128))
                x = np.array(img, dtype=np.float32) / 255.0
                x = np.expand_dims(x, axis=0)
                x = np.expand_dims(x, axis=-1)

                pred = sess.run([output_name], {input_name: x})[0]
                pred_class = np.argmax(pred)
                confidence = float(np.max(pred)) * 100

                label = class_labels[pred_class]
                emoji = blood_group_emojis.get(label, '')

                encoded_img = base64.b64encode(img_bytes).decode('utf-8')

                return render_template_string(
                    HTML_TEMPLATE,
                    prediction=f"{emoji} {label}",
                    confidence=f"{confidence:.2f}%",
                    image_data=encoded_img
                )
            except Exception as e:
                return f"Error: {str(e)}", 500

    return render_template_string(HTML_TEMPLATE, prediction=None)

if __name__ == '__main__':
    app.run(debug=True)

