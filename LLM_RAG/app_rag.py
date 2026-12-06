import gradio as gr
from rag_pipeline import ask_rag


def chatbot(question):

    if not question.strip():
        return "Please enter a question.", ""

    answer, sources = ask_rag(question)

    return answer, "\n".join(sources)


demo = gr.Interface(
    fn=chatbot,
    inputs=gr.Textbox(
        label="Your question",
        placeholder="What does TUM mean?",
        lines=3
    ),
    outputs=[
        gr.Textbox(
            label="RAG Answer",
            lines=8
        ),
        gr.Textbox(
            label="Retrieved Sources",
            lines=6
        )
    ],
    title="PathMNIST - LLM + RAG Assistant",
    description="Educational assistant for colorectal histology. Not for medical diagnosis.",
    examples=[
        ["What are the nine tissue classes in PathMNIST?"],
        ["What does TUM mean?"],
        ["What is the difference between NORM and TUM?"]
    ]
)


if __name__ == "__main__":
    demo.launch()