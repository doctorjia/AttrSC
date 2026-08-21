import os
import pyarrow.parquet as pq
from datasets import BuilderConfig, GeneratorBasedBuilder, DatasetInfo, Features, Split, SplitGenerator, Version

# Read the README for the dataset description
_DESCRIPTION = open(os.path.join(os.path.dirname(__file__), "README.md"), encoding="utf-8").read()
_LICENSE = "apache-2.0"
_CITATION = ""

class SemBenchmarkLMArenaCleanConfig(BuilderConfig):
    """BuilderConfig for SemBenchmarkLMArenaClean."""
    def __init__(self, **kwargs):
        super(SemBenchmarkLMArenaCleanConfig, self).__init__(**kwargs)

class SemBenchmarkLMArenaClean(GeneratorBasedBuilder):
    """SemBenchmarkLMArenaClean: deduplicated LMArena benchmark for semantic caching."""

    BUILDER_CONFIGS = [
        SemBenchmarkLMArenaCleanConfig(
            name="default",
            version=Version("1.0.0"),
            description="Default configuration for SemBenchmarkLMArenaClean",
        ),
    ]

    def _info(self):
        parquet_file = os.path.join(self.config.data_dir, "train.parquet")
        schema = pq.ParquetFile(parquet_file).schema_arrow
        features = Features.from_arrow_schema(schema)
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
        for batch in parquet_reader.iter_batches(batch_size=1000):
            batch_dict = batch.to_pydict()
            batch_size = len(batch_dict[next(iter(batch_dict))])
            for idx in range(batch_size):
                example = {col: batch_dict[col][idx] for col in batch_dict}
                yield example.get("id", idx), example