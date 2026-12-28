import gradio as gr
from config import ROOT, EXT, SIZE
from predict import Predictor

predictor = Predictor()


def classify(image, threshold):
    if image is None:
        raise gr.Error('请先上传图片')
    label, scores, info = predictor(image, threshold)
    return f'## {label}', scores, info


with gr.Blocks(title='马哥教育 · 杯子识别', theme=gr.themes.Soft(),
               analytics_enabled=False) as demo:
    gr.Markdown(f'# 马哥教育 · 杯子识别实验室\nCupCNN　/　RGB {SIZE} × {SIZE}　/　23,649 个参数')
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type='pil', sources=['upload'], label='上传待识别图片')
            threshold = gr.Slider(0, 1, value=0.5, step=0.01, label='有杯子判定阈值')
            with gr.Row():
                submit = gr.Button('开始识别', variant='primary')
                reset = gr.Button('清空')
        with gr.Column():
            result = gr.Markdown('## 等待识别')
            scores = gr.Label(label='预测概率（按分数排序）')
            info = gr.Textbox(label='设备与耗时（含预处理）', interactive=False)
            gr.Markdown('当“有杯子”的概率达到阈值时判为有杯子。调整阈值后请重新识别，概率排序可能与判定不同。')
    samples = [[str(p)] for p in sorted((ROOT/'samples').glob('*')) if p.suffix.lower() in EXT]
    if samples:
        gr.Examples(samples, inputs=[photo])
    submit.click(classify, [photo, threshold], [result, scores, info], api_name='classify')
    reset.click(lambda: (None, 0.5, '## 等待识别', None, ''),
                outputs=[photo, threshold, result, scores, info])

if __name__ == '__main__':
    demo.launch(server_name='127.0.0.1', server_port=7860, share=False)
