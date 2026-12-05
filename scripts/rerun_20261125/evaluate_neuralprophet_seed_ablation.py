"""Repeat the two long-history NeuralProphet arms using explicitly supplied seeds."""
import argparse
import sys

import evaluate_direct_spike_neuralprophet as classifier
import evaluate_exact7_factorial as price
import evaluate_exact7_factorial_direct as direct
import evaluate_price_diffs_neuralprophet as regressor
from freeze_exact7_weather_panel import ROOT


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seed", type=int)
    args = cli.parse_args()
    regressor.SEED = classifier.SEED = args.seed
    home = ROOT / "model_results/four_crop_exact7_neuralprophet_seeds_v01" / str(args.seed)
    for runner, route in [(price,"price"),(direct,"direct")]:
        runner.OUT = home / route
        runner.STARTS = {"long": runner.STARTS["long"]}
        runner.ARMS = {arm: runner.ARMS[arm] for arm in ("base","both")}
        sys.argv = [sys.argv[0], "neuralprophet"]
        runner.main()


if __name__ == "__main__":
    main()
