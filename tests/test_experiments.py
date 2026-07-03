from rag.experiment.run_experiment import main as run_experiment


def test_run_experiment():

    result = run_experiment()

    # main() may return None after printing results,
    # or return experiment results if you implemented it that way.
    assert result is None or isinstance(result, (list, dict))


def test_module_imports():
    import rag.experiment.ingest_data
    import rag.experiment.build_embeddings
    import rag.experiment.build_index
    import rag.experiment.generate_report
    import rag.experiment.run_experiment

    assert True