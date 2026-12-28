def test_vllm_general_plugin_entrypoint():
    import importlib.metadata as metadata

    entrypoints = [
        ep
        for ep in metadata.entry_points(group="vllm.general_plugins")
        if ep.name == "glimmer_tree"
    ]
    assert entrypoints
    assert entrypoints[0].value == "glimmer_tree_xpu:register"


def test_register_is_reentrant_and_disabled_by_env(monkeypatch):
    monkeypatch.setenv("GLIMMER_Q4_TREE", "0")
    import glimmer_tree_xpu

    glimmer_tree_xpu._done = False
    glimmer_tree_xpu.register()
    glimmer_tree_xpu.register()
    assert glimmer_tree_xpu._done is True
