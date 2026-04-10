def print_evaluation(results: dict):
    """Simple wrapper to format eval outputs."""
    print("===== Evaluation Results =====")
    for key, value in results.items():
        print(f"{key}: {value}")
    print("==============================")
