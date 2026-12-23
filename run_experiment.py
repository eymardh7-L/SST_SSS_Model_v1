"""Run one experiment of the article and store its record in results/.

    python run_experiment.py benchmark
    python run_experiment.py bootstrap --workers 8
    python run_experiment.py reference_fits --only 0 1 2 --output trial.json

The reference fits come first, because the diagnostics and the variants start from them. Run
`benchmark` alone and with one worker: it records run times.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

from threelayer import diagnostics, variants
from threelayer.inversion import (SOLVERS, SOLVERS_ORIGINAL_COORDINATES, reference_fit,
                                  run_solvers)
from threelayer.profiles import argo_profiles
from threelayer.records import RESULTS_FOLDER, save_record

REPETITIONS = 20      # sets of seeds in the repeated benchmark
TWIN_VECTORS = 100    # random parameter vectors in the twin experiment


def benchmark(index, solvers=SOLVERS, repetition=0):
    """The four solvers on one profile. The seed depends on the profile and on the repetition."""
    seed = 42 + index + 1000 * repetition
    return run_solvers(argo_profiles()[index].layer_means, seed, solvers)


def benchmark_original_coordinates(index):
    """The same benchmark with the global solvers searching in the original coordinates."""
    return benchmark(index, SOLVERS_ORIGINAL_COORDINATES)


def benchmark_repeated(index):
    """Costs of the four solvers for twenty other seeds."""
    runs = [benchmark(index, repetition=k) for k in range(1, REPETITIONS + 1)]
    return {name: [run[name]["cost"] for run in runs] for name in SOLVERS}


def reference_fits(index):
    """Best of 120 random starts, polished."""
    return reference_fit(argo_profiles()[index].layer_means, seed=1000 + index)


EXPERIMENTS = {
    "reference_fits": reference_fits,
    "benchmark": benchmark,
    "benchmark_original_coordinates": benchmark_original_coordinates,
    "benchmark_repeated": benchmark_repeated,
    "sobol": diagnostics.sobol,
    "bootstrap": diagnostics.bootstrap,
    "cross_validation": diagnostics.cross_validation,
    "near_optimal": diagnostics.near_optimal,
    "twin_random": diagnostics.twin_random,
    "twin_reference": diagnostics.twin_reference,
    "variants": variants.variants,
    "variants_30C": variants.variants_30C,
}


def items_of(experiment):
    """What an experiment runs over: the profiles, or the random vectors of the twin experiment."""
    return range(TWIN_VECTORS) if experiment == "twin_random" else sorted(argo_profiles())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--workers", type=int, default=1, help="number of parallel processes")
    parser.add_argument("--only", type=int, nargs="+", metavar="INDEX",
                        help="run only these profiles (give also --output)")
    parser.add_argument("--output", help="file to write; the default is results/<experiment>.json")
    options = parser.parse_args()
    if options.only and not options.output:
        parser.error("--only gives a partial record: choose its file with --output")

    items = options.only or list(items_of(options.experiment))
    function = EXPERIMENTS[options.experiment]
    if options.workers > 1:
        with ProcessPoolExecutor(options.workers) as pool:
            entries = list(pool.map(function, items))
    else:
        entries = [function(item) for item in items]

    path = options.output or RESULTS_FOLDER / f"{options.experiment}.json"
    save_record(dict(zip(items, entries)), path)
    print(f"{options.experiment}: {len(items)} entries written to {path}")


if __name__ == "__main__":
    main()
