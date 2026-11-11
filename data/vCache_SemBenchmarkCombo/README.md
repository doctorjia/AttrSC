---
license: apache-2.0
---

# SemBenchmarkCombo Dataset

The SemBenchmarkCombo benchmark is designed to evaluate semantic caching strategies for Large Language Model (LLM) inference in real-world scenarios. This dataset combines diverse prompts with their corresponding LLM responses, embeddings, and performance metrics, enabling researchers to benchmark semantic caching algorithms across various use cases.

## Dataset Construction

This benchmark is constructed by combining unique samples from two complementary datasets to create a "no-hit" evaluation scenario some prompts have no semantically similar match:

1. **[SemBenchmarkLmArena](https://huggingface.co/datasets/vCache/SemBenchmarkLmArena) (3,500 unique samples)**: We extract one representative prompt per semantic class from the LM-Arena dataset, which contains 63,796 prompts organized into 3,500 semantic classes. These samples provide diverse, long-form chatbot queries covering technical discussions, creative tasks, and domain-specific questions.

2. **[SemBenchmarkClassification](https://huggingface.co/datasets/vCache/SemBenchmarkClassification) (24,000 samples)**: We randomly sample 24,000 short-form classification queries from this benchmark, which spans three distinct domains: CommonsenseQA (reasoning tasks), E-commerce Categorization (product classification), and Amazon Instant Video Reviews (sentiment analysis).

The resulting dataset of 27,500 prompts is specifically designed such that the SemBenchmarkLmArena prompts have no semantic match, but the ones from SemBenchmarkClassification do. This "no-hit" configuration serves several evaluation purposes:
- Establishing baseline performance metrics for semantic caching systems
- Measuring false positive rates in similarity matching algorithms  
- Analyzing cache miss handling and fallback strategies
- Benchmarking embedding quality for distinguishing semantically distinct queries

## Dataset Description

This benchmark dataset contains 27,500 examples, each consisting of:
- **Prompts**: Natural language queries spanning multiple domains and task types
- **Responses**: Generated outputs from Llama 3 8B model
- **Embeddings**: Vector representations computed using the GTE (General Text Embeddings) model
- **Latency Metrics**: Precise measurements of response generation and embedding computation times
- **Metadata**: Dataset source identifiers and output format specifications

## Dataset Structure

Each example in the dataset contains the following fields:

- `id`: Unique identifier for each example
- `ID_Set`: Two prompts with the same ID_Set share a semantically similar response
- `dataset_name`: Source dataset name (`lm arena`, `commonsense_qa`, `amazon_instant_video`, `ecommerce_categorization`)
- `prompt`: The input text prompt presented to the language model
- `response_llama_3_8b`: Generated response from Llama 3 8B model
- `response_llama_3_8b_lat`: Response generation latency in seconds (double precision)
- `emb_gte`: Embedding vector representation serialized as string
- `emb_gte_lat`: Embedding computation latency in seconds (4 decimal precision)
- `output_format`: Expected output format specification (e.g., "Answer with 'yes' or 'no' only")

