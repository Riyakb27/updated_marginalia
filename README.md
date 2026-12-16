@"
# Marginalia

A Streamlit app for asking questions about your documents, web links and images, with live web search and image generation. Answers cite their sources.

## Features

- Upload PDF, Word, text, Markdown, CSV and image files, or paste web links
- Hybrid search (meaning and keywords) with optional reranking
- Live news and prices through web search
- Image generation (free, no key)
- Free providers: Groq, Google Gemini, OpenRouter free models, Ollama

## Setup

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

## Usage

1. Add files, images or links in the sidebar and click Add to library.
2. Choose a provider, enter your free API key and select a model.
3. Ask questions in the Ask tab, or open Create to generate images.
"@ | Set-Content README.md
```