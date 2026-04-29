from fastapi import FastAPI
import gradio as gr
from app import demo

app = FastAPI()

# Mount the Gradio app
app = gr.mount_gradio_app(app, demo, path="/")