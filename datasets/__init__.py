from datasets.magnifai import MagnifAI128


def get_dataset(args, config):
    """Fixed index split (by image pair): rows [0, n_train) train, [n_train, n_train + n_test) test.
    Returns (train, test, val); val is the test split, as in the paper run (held-out loss and sampling)."""
    n_train = config.data.n_train
    n_test = config.data.n_test
    dataset = MagnifAI128(config.data.path, 0, n_train)
    test_dataset = MagnifAI128(config.data.path, n_train, n_train + n_test)
    val_dataset = test_dataset

    return dataset, test_dataset, val_dataset
