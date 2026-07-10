Textual criteria code:

- Définitions des critères textuels : https://docs.google.com/spreadsheets/d/1YX6PK4_2PKsXMWrwKNAlwArbgsXKJUyXzDzACCLQe60/edit?usp=sharing

- Topic extraction with sentence-transformers: "Sentence Transformers.ipynb" : This script performs semantic search on text files containing audio descriptions by computing the similarity between predefined topics and the text content using SentenceTransformers. The process involves text chunking, topic modeling, and semantic similarity calculation based on sentence embeddings.

- Topic extraction with LDA: "LDA.ipynb" : This script calculates the similarity between predefined topics and an audio description using a combination of Latent Dirichlet Allocation (LDA) for topic modeling and word embeddings from Spacy to measure semantic similarity. It preprocesses the text data, infers topic distributions, and computes similarity scores for each predefined topic.

- BM25: "bm25.py" - This script performs document similarity analysis using the BM25 (Okapi BM25) algorithm. It computes the top 3 most similar documents for each text file in a given folder based on their content.

- Use of Llama: 'dialog_summary.ipynb' : This code is designed for performing retrieval-augmented generation (RAG) for summarizing TV series episodes and evaluating the summaries based on predefined criteria. The process involves two main stages: summarization and evaluation.
    1. Summarization: The LLM (Llama 3.1) is used to summarize the dialogue of the first episode of a TV series, preserving key points and context.
    2. Evaluation: The generated summary is then evaluated against a set of criteria (provided as a JSON file), and precise scores are assigned for each criterion.