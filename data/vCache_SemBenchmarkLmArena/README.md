---
license: apache-2.0
---

The SemCacheLMArena benchmark is designed to evaluate semantic caching in chatbot environments, where users may issue semantically similar prompts with different phrasing. In such settings, caches must generalize across diverse surface forms while maintaining response correctness. This benchmark captures these challenges by grouping semantically similar user inputs and testing whether caching systems can reuse responses accurately.

To construct the benchmark, we use the LM-Arena human preference dataset, which contains 100,000 real-world user queries. We randomly sample 3,500 distinct prompts, each of which defines a class. For each class, we generate between 1 and 23 semantically similar variants using GPT-4.1-nano, resulting in a total of 60,000 prompts. A class ID is assigned to each prompt to evaluate caching correctness: a cache hit is considered correct if the retrieved response belongs to the same class as the query. To support model-agnostic evaluation, we generate responses for all prompts using GPT-4.1-nano and GPT-4o-mini.