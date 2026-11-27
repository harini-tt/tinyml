"""SGLang plugin: hierarchical speculative decoding in one server process.

Written against sgl-project/sglang @ a3f0bff5 (sglang_engine.SOURCES). Off unless
TINYML_HIER_MODE is set, so an installed plugin never changes a stock server.

    plugin.py   entry point: hooks SpeculativeAlgorithm.create_worker
    worker.py   the DFlashWorkerV2 subclass the scheduler constructs instead
"""
