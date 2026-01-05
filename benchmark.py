import os
import time
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from utils.preprocess import load_dataset
from utils.dataloader import DataGen
from models.MBESNPNet import build_my_net
from configs.mbesnp_config import Config


def build_model(dataset: str, model_name: str):
    cfg = Config()
    if dataset == "ptbxl":
        classes = 5
    elif dataset == "cpsc":
        classes = 9
    elif dataset == "chapman":
        classes = 4
    else:
        raise ValueError("Unsupported dataset")
    model = build_my_net(cfg, classes=classes)
    weights = os.path.join(os.getcwd(), "checkpoints", f"{model_name}_{dataset}_weights.h5")
    if os.path.exists(weights):
        model.load_weights(weights)
    return model, cfg, classes


def get_test_generator(dataset: str, batch_size: int, classes: int, cfg: Config, sampling_rate: int = 100):
    data_path = os.path.join("../data/", dataset)
    try:
        _, _, X_test_scale, y_test, _, _ = load_dataset(path=data_path, sampling_rate=sampling_rate)
        gen = DataGen(X_test_scale, y_test, batch_size=batch_size)
        return gen, len(y_test)
    except Exception:
        n = 512
        X = np.random.randn(n, cfg.signal_len, cfg.input_channels).astype(np.float32)
        y = np.zeros((n, classes), dtype=np.int32)
        gen = DataGen(X, y, batch_size=batch_size)
        return gen, n


def measure_inference_time(model: tf.keras.Model, gen: DataGen, warmup: int = 3) -> float:
    batches = list(gen)
    for i, (X, _) in enumerate(batches):
        model.predict(X, verbose=0)
        if i + 1 >= warmup:
            break
    total_time = 0.0
    total_samples = 0
    for X, _ in batches:
        start = time.perf_counter()
        model.predict(X, verbose=0)
        end = time.perf_counter()
        total_time += end - start
        total_samples += len(X)
    return (total_time * 1000.0) / max(total_samples, 1)


def compute_flops(model: tf.keras.Model) -> int:
    specs = []
    for inp in model.inputs:
        shape = [1] + [d if d is not None else 1 for d in inp.shape[1:]]
        specs.append(tf.TensorSpec(shape, inp.dtype))
    @tf.function
    def forward(*x):
        return model(*x)
    concrete = forward.get_concrete_function(*specs)
    frozen = convert_variables_to_constants_v2(concrete)
    graph_def = frozen.graph.as_graph_def()
    with tf.Graph().as_default() as graph:
        tf.compat.v1.import_graph_def(graph_def, name="")
        run_meta = tf.compat.v1.RunMetadata()
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        flops = tf.compat.v1.profiler.profile(graph=graph, run_meta=run_meta, options=opts)
    return int(flops.total_float_ops) if flops is not None else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=Config().dataset)
    parser.add_argument("--model", type=str, default="mbesnp_net")
    parser.add_argument("--batchsize", type=int, default=32)
    parser.add_argument("--sampling_rate", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    model, cfg, classes = build_model(args.dataset, args.model)
    gen, _ = get_test_generator(args.dataset, args.batchsize, classes, cfg, args.sampling_rate)

    params_m = model.count_params() / 1e6
    flops = compute_flops(model)
    avg_ms = measure_inference_time(model, gen, warmup=args.warmup)

    print(f"Params (M): {params_m:.2f}")
    print(f"FLOPs: {flops}")
    print(f"Avg inference time per sample (ms): {avg_ms:.2f}")


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()