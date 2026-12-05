import time
from rag_pipeline import ask_rag, llm

# Questions de test
questions = [
    "What are the nine tissue classes in PathMNIST?",
    "What does TUM mean?",
    "What is the difference between NORM and TUM?",
    "Why might a classifier confuse NORM and TUM?",
    "Who is the president of France?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("Question :", question)

    # 1. LLM sans RAG
    start = time.perf_counter()

    response = llm.invoke(question)

    time_without_rag = time.perf_counter() - start

    print("\n--- WITHOUT RAG ---")
    print(response.content)
    print(f"Response time: {time_without_rag:.2f} seconds")

    # 2. LLM avec RAG
    start = time.perf_counter()

    answer, sources = ask_rag(question)

    time_with_rag = time.perf_counter() - start

    print("\n--- WITH RAG ---")
    print(answer)

    print("\nRetrieved sources:")
    for source in sources:
        print(source)

    print(f"Response time: {time_with_rag:.2f} seconds")
    