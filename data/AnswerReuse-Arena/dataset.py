import os

import pyarrow.parquet as pq
from datasets import BuilderConfig, DatasetInfo, Features, GeneratorBasedBuilder, Split, SplitGenerator, Version


_DESCRIPTION = open(os.path.join(os.path.dirname(__file__), "README.md"), encoding="utf-8").read()


class AttrSCLMArenaConfig(BuilderConfig):
    pass


class AttrSCLMArena(GeneratorBasedBuilder):
    BUILDER_CONFIGS = [
        AttrSCLMArenaConfig(
            name="default",
            version=Version("1.0.0"),
            description="Unique queries participating in LM Arena semantic-similar pairs",
        )
    ]

    def _info(self):
        path = os.path.join(self.config.data_dir, "train.parquet")
        return DatasetInfo(
            description=_DESCRIPTION,
            features=Features.from_arrow_schema(pq.ParquetFile(path).schema_arrow),
            supervised_keys=None,
            # Model responses retain their providers' terms; see README.md.
            license="cc-by-4.0",
        )

    def _split_generators(self, dl_manager):
        path = os.path.join(os.path.dirname(__file__), "train.parquet")
        return [SplitGenerator(name=Split.TRAIN, gen_kwargs={"parquet_file": path})]

    def _generate_examples(self, parquet_file):
        reader = pq.ParquetFile(parquet_file)
        for batch in reader.iter_batches(batch_size=1000):
            for row in batch.to_pylist():
                yield row["id"], row
