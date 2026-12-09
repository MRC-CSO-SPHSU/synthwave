"""
SDV 1.x / 2.x differences, so the same code runs with either (added 2026-11-30).

The system upgrade of 2026-11-30 moved Python to 3.14, for which only SDV >= 2 is available. SDV 2:
  - takes the data of single-table synthesizers as {table_name: DataFrame} (validate, auto_assign_transformers,
    fit, preprocess, ...) and returns {table_name: DataFrame} from sample()
  - loads synthesizers with sdv.utils.load_synthesizer instead of CTGANSynthesizer.load
  - renamed CTGANSynthesizer's cuda argument to enable_gpu (see Syntets.init_models)
  - keeps no computer_representation in the metadata (see synthesizer.utils.metadata_constructor)
Models saved with SDV 1 cannot be loaded with SDV 2 (sdv.metadata.single_table.SingleTableMetadata is gone).
"""
import pandas as pd
import sdv

SDV2 = int(sdv.__version__.split(".")[0]) >= 2


def tables(model, df: pd.DataFrame):
    """The data argument for a single-table synthesizer's methods."""
    return {model._table_name: df} if SDV2 else df


def frame(data) -> pd.DataFrame:
    """The DataFrame from what a single-table synthesizer returns (sample() gives a dict in SDV 2)."""
    if isinstance(data, dict):
        assert len(data) == 1, list(data)
        return next(iter(data.values()))
    return data


def load_model(filepath):
    """Load a saved single-table synthesizer."""
    if SDV2:
        from sdv.utils import load_synthesizer
        return load_synthesizer(filepath)
    from sdv.single_table import CTGANSynthesizer
    return CTGANSynthesizer.load(filepath=filepath)
