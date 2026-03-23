import os
import numpy as np
import cv2
import gradio as gr
import tensorflow as tf
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
CLASS_NAMES = ["Dark", "Green", "Light", "Medium"]
CLASS_NAMES_PT = {"Dark": "Torra Escura", "Green": "Cru (Verde)", "Light": "Torra Clara", "Medium": "Torra Media"}

model_path = os.path.join(MODEL_DIR, "best.keras")
if not os.path.exists(model_path):
    model_path = os.path.join(MODEL_DIR, "final.keras")

model = keras.models.load_model(model_path)
print(f"Modelo carregado: {model_path}")


def classificar(imagem):
    if imagem is None:
        return "Envie uma imagem."

    img = cv2.resize(imagem, (224, 224))
    img = img.astype(np.float32)
    img = keras.applications.mobilenet_v2.preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    probs = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(probs))
    classe = CLASS_NAMES[idx]
    confianca = float(probs[idx]) * 100

    resultado = f"Classificacao: {CLASS_NAMES_PT[classe]}\nConfianca: {confianca:.1f}%\n\n"
    resultado += "Probabilidades:\n"
    for i, name in enumerate(CLASS_NAMES):
        resultado += f"  {CLASS_NAMES_PT[name]}: {probs[i]*100:.1f}%\n"

    return resultado


interface = gr.Interface(
    fn=classificar,
    inputs=gr.Image(type="numpy", label="Foto do grao de cafe"),
    outputs=gr.Textbox(label="Resultado"),
    title="Classificador de Graos de Cafe",
    description="Envie uma foto de um grao de cafe para identificar o nivel de torra.",
)
if __name__ == "__main__":
    interface.launch(server_name="0.0.0.0", server_port=7860)
