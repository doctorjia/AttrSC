import os
import pyarrow.parquet as pq
from datasets import BuilderConfig, GeneratorBasedBuilder, DatasetInfo, Features, Split, SplitGenerator, Version, Value, Sequence

# Read the README for the dataset description
_DESCRIPTION = open(os.path.join(os.path.dirname(__file__), "README.md"), encoding="utf-8").read()
_LICENSE = "apache-2.0"
_CITATION = ""

class SemBenchmarkLmArenaConfig(BuilderConfig):
    """BuilderConfig for SemBenchmarkLmArena."""
    def __init__(self, **kwargs):
        super(SemBenchmarkLmArenaConfig, self).__init__(**kwargs)

class SemBenchmarkLmArena(GeneratorBasedBuilder):
    """SemBenchmarkLmArena: a large-scale LM Arena benchmark for semantic caching."""

    BUILDER_CONFIGS = [
        SemBenchmarkLmArenaConfig(
            name="default",
            version=Version("1.0.0"),
            description="Default configuration for SemBenchmarkLmArena",
        ),
    ]

    def _info(self):
        # Manually define features to avoid reading large Parquet file for schema inference
        features = Features({
            "id": Value("int64"),
            "task": Value("string"),
            "ID_Set": Value("int64"),
            "dataset_name": Value("string"),
            "output_format": Value("string"),
            "text": Value("string"),
            "emb_text-embedding-3-large": Sequence(Value("float32")),
            "emb_text-embedding-3-large_lat": Value("float32"),
            "emb_text-embedding-3-small": Sequence(Value("float32")),
            "emb_text-embedding-3-small_lat": Value("float32"),
            "response_gpt-4o-mini": Value("string"),
            "response_gpt-4o-mini_lat": Value("float32"),
            "response_gpt-4.1-nano": Value("string"),
            "response_gpt-4.1-nano_lat": Value("float32"),
            "emb_gte": Sequence(Value("float32")),
            "emb_gte_lat": Value("float32"),
            "emb_gte_ft": Sequence(Value("float32")),
            "emb_gte_ft_lat": Value("float32"),
            "emb_e5_large_v2": Sequence(Value("float32")),
            "emb_e5_large_v2_lat": Value("float32"),
            "emb_e5_large_v2_ft": Sequence(Value("float32")),
            "emb_e5_large_v2_ft_lat": Value("float32")
        })

        return DatasetInfo(
            description=_DESCRIPTION,
            features=features,
            supervised_keys=None,
            homepage="",
            citation=_CITATION,
            license=_LICENSE,
        )

    def _split_generators(self, dl_manager):
        data_dir = os.path.abspath(os.path.dirname(__file__))
        return [
            SplitGenerator(
                name=Split.TRAIN,
                gen_kwargs={"parquet_file": os.path.join(data_dir, "train.parquet")},
            ),
        ]

    def _generate_examples(self, parquet_file):
        """Yields examples as (key, example) tuples from the Parquet file."""
        parquet_reader = pq.ParquetFile(parquet_file)
        # Iterate over record batches
        for batch in parquet_reader.iter_batches(batch_size=1000):
            batch_dict = batch.to_pydict()
            batch_size = len(batch_dict[next(iter(batch_dict))])
            for idx in range(batch_size):
                example = {col: batch_dict[col][idx] for col in batch_dict}
                yield example.get("id", idx), example 