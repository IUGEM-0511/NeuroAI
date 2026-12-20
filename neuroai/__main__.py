"""Command-line entry point."""
import argparse
import json
from pathlib import Path
from .data import synthetic, eegbci_trials
from .model import evaluate
from .report import render


def main():
    p = argparse.ArgumentParser(description='Offline EEG motor imagery baseline and HTML report')
    p.add_argument('--source', choices=['synthetic', 'physionet'], default='synthetic')
    p.add_argument('--subjects', nargs='+', type=int, default=[1, 2, 3])
    p.add_argument('--cache', default='data')
    p.add_argument('--output', default='reports')
    args = p.parse_args()
    trials = synthetic() if args.source == 'synthetic' else eegbci_trials(args.subjects, args.cache)
    metrics = evaluate(trials)
    metrics.update(source=trials.source, group_kind=trials.group_kind)
    dest = Path(args.output); dest.mkdir(parents=True, exist_ok=True)
    (dest / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    render(trials, metrics, dest / 'report.html')
    print(f'{trials.source}\nBalanced accuracy: {metrics["balanced_accuracy"]:.1%}\nReport: {dest / "report.html"}')

if __name__ == '__main__':
    main()
