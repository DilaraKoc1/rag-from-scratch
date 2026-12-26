# RAG from scratch

A RAG pipeline in plain Python, with local models running in [Ollama](https://ollama.com). It answers questions about the employee handbook of a fictional café.

I started from Tech With Tim's video [How to Build RAG From Scratch in 50 Lines of Python](https://www.youtube.com/watch?v=f9uAG3AQGWM), which is also where the handbook comes from. Since then I have split the script into modules, added an evaluation and compared prompts and models.

## Why I'm building this

I worked on the LLM pipeline of a RAG assistant for legal and technical documents in a university project at the FernUniversität in Hagen. Now I want to build my own and write as many parts as possible from scratch.

There are plenty of frameworks that could do much of this for me, but where's the fun in that? I want to see what happens behind the scenes and figure out why some approaches work better than others. A lot is decided before the LLM generates its first token: how the documents are split, what gets retrieved and what ends up in the prompt.

## How it works

The handbook is split into paragraphs, and `nomic-embed-text` turns each one into a vector. For every question, the 3 most similar paragraphs (cosine similarity) go into the prompt. The LLM is told to use only those, and to say "I Don't know" if the answer isn't in there.

There is no vector database. The embeddings are computed again at every start. Follow-up questions don't work reliably, because each question is handled on its own.

## Run it

Needs Python 3.14+, [uv](https://docs.astral.sh/uv/) and Ollama.

```shell
ollama pull nomic-embed-text
ollama pull qwen2.5:14b
uv run rag
```

```text
Ask: How early do I have to ask for days off?

PTO requests go to the shift manager at least two weeks in advance.
```

`qwen2.5:14b` is 9 GB. You can set a smaller model in `src/rag/config.py`.

## Evaluation

```shell
uv run python -m rag.evaluate
```

This also needs `qwen3:4b-instruct` and `llama3.1:8b`.

There are 17 test questions in `eval/goldset.jsonl`. The handbook answers 12 of them, the other 5 check whether the model makes something up.

Retrieval finds all relevant paragraphs with k=3 (96% recall with k=1). The table shows how many answers contain the expected keywords, and how often the model said "I Don't know" although the answer was in the handbook:

| Model | `baseline` | `synonyms` | `answer_first` |
|---|---|---|---|
| qwen3:4b-instruct | 76%, 2/12 | 76%, 2/12 | 82%, 2/12 |
| llama3.1:8b | 82%, 2/12 | 76%, 4/12 | 82%, 2/12 |
| qwen2.5:14b | 100%, 2/12 | 94%, 5/12 | 94%, 1/12 |

`baseline` is the original prompt. `synonyms` adds that the question may use different words than the handbook. `answer_first` tells the model to answer directly if the answer is there. The full texts are in `src/rag/generation.py`.

None of them made up an answer to the 5 unanswerable questions.

I use `qwen2.5:14b` with `answer_first`, even though `baseline` scores 100%. Two of the `baseline` answers say "I Don't know" and then give the right answer anyway, and the keyword check doesn't notice.

One question is worth about 6 percentage points here, so don't read too much into small differences.

## Next

Longer documents and other chunking strategies, then keyword search and reranking. After that embeddings and attention, access control and prompt injection.
