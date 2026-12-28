"""Local Gradio demo for the PathMNIST 64×64 GAN and the team's SVM."""
import argparse
import logging
from pathlib import Path

import gradio as gr
import joblib
from langchain_core.runnables import RunnableLambda

from pathmnist_gan import CHECKPOINT, GANImageGenerator
from pathmnist_generator import LABELS, class_from_prompt, predict_with_svm


def build_workflow(generator, svm):
    """Compose generation and inference for use in Gradio or the team app."""
    def generate(request):
        prompt, seed = request
        return prompt, generator.generate_image(prompt, seed=seed)

    def classify(generated):
        prompt, image = generated
        return prompt, image, predict_with_svm(image, svm)

    return RunnableLambda(generate, name="generate_patch") | RunnableLambda(
        classify, name="classify_with_svm"
    )


def build_demo(workflow):
    def run_demo(prompt, seed):
        prompt = (prompt or "").strip()
        try:
            class_from_prompt(prompt)
            if seed is not None and not 0 <= seed <= 2**32 - 1:
                raise ValueError("Enter a seed between 0 and 4,294,967,295.")
        except ValueError as error:
            return "", None, "", str(error)

        try:
            used_prompt, image, prediction = workflow.invoke(
                (prompt, None if seed is None else int(seed))
            )
        except Exception:
            logging.exception("PathMNIST demo workflow failed")
            return "", None, "", "The demo could not complete. Check the server log."
        return used_prompt, image, prediction, ""

    with gr.Blocks(title="PathMNIST generation demo") as demo:
        gr.Markdown("# PathMNIST generation demo\nGenerate a synthetic patch and classify it with the team’s SVM.")
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(
                    label="Prompt",
                    value="Generate a histology patch for smooth muscle",
                    info="Include one PathMNIST class name.",
                    lines=2,
                    elem_id="generation-prompt",
                )
                seed = gr.Number(label="Seed", value=100, precision=0,
                                 info="Clear the seed to generate a random sample.")
                generate = gr.Button("Generate and classify", variant="primary")
                with gr.Accordion("Supported classes", open=False):
                    gr.Markdown(", ".join(LABELS))
            with gr.Column():
                used_prompt = gr.Textbox(label="Prompt used", interactive=False,
                                         elem_id="used-prompt")
                image = gr.Image(label="Generated patch", type="pil", format="png",
                                 interactive=False, height=300, elem_id="generated-patch")
                prediction = gr.Textbox(label="SVM prediction", interactive=False,
                                         elem_id="svm-prediction")
                status = gr.Markdown(elem_id="generation-status")
        generate.click(run_demo, inputs=[prompt, seed],
                       outputs=[used_prompt, image, prediction, status],
                       api_name="generate_and_classify")
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svm", type=Path, default=Path("svm_best.joblib"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    generator = GANImageGenerator(args.checkpoint)
    if generator.size != 64:
        parser.error("--checkpoint must be a 64×64 GAN checkpoint")
    svm = joblib.load(args.svm)
    demo = build_demo(build_workflow(generator, svm))
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
