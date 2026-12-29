import os
os.environ["NO_PROXY"] = os.getenv("NO_PROXY", os.getenv("no_proxy", "")) + ",localhost,127.0.0.1,0.0.0.0"
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
import gradio as gr
from predict import Predictor, parser


def main():
    p = parser()
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--host', default='0.0.0.0')
    a = p.parse_args()
    predict = Predictor(a)
    ck = predict.ck

    def classify(image):
        if image is None:
            raise gr.Error('请先上传一张图片')
        scores = predict(image)
        return scores

    with gr.Blocks(title='马哥教育 · 图像二分类实验室') as demo:
        gr.Markdown('# 马哥教育  /  图像二分类实验室\n'
                    f"模型 **{predict.cfg['experiment']}**　·　第 **{ck['epoch']}** 轮　·　"
                    f"验证准确率 **{ck['val_acc']:.2%}**　·　设备 **{predict.device}**")
        with gr.Row():
            image = gr.Image(type='pil', sources=['upload', 'clipboard'], label='上传或粘贴图片')
            label = gr.Label(num_top_classes=2, label='分类结果')
        with gr.Row():
            gr.ClearButton([image, label], value='清空')
            button = gr.Button('开始识别', variant='primary')
        button.click(classify, image, label, api_name='classify')
        gr.Markdown("类别为 " + " / ".join(predict.cfg['classes']) + "。上传其他内容时也会给出二选一结果。")
    password = os.getenv('CNN_PASSWORD')
    demo.launch(server_name=a.host, server_port=a.port, share=False,
                auth=('student', password) if password else None,
                blocked_paths=[os.path.abspath('.')], max_file_size='12mb')


if __name__ == '__main__':
    main()
