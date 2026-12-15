def register():
    from importlib.metadata import version

    from vllm import ModelRegistry

    if version("vllm") != "0.17.1":
        raise RuntimeError("This adapter is verified only with vLLM 0.17.1")
    ModelRegistry.register_model(
        "MolmoAct2ForConditionalGeneration", "molmoact2_adapter.model:MolmoAct2ForConditionalGeneration"
    )
