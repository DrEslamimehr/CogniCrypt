"""
CogniCrypt CLI — Command-line interface for malware detection.

Usage:
  cognicrypt detect <binary>         Analyze a binary for malicious behavior
  cognicrypt scan <directory>        Scan a directory of binaries
  cognicrypt train                   Train the vulnerability classifier
  cognicrypt generate-dataset        Generate synthetic training data
  cognicrypt info                    Show configuration and system info
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cognicrypt import __version__
from cognicrypt.config import CogniCryptConfig


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def cmd_detect(args: argparse.Namespace) -> int:
    """Analyze a single binary."""
    config = _load_config(args)
    setup_logging(config.log_level)

    from cognicrypt.engine.explorer import LLMGuidedExplorer

    explorer = LLMGuidedExplorer(args.binary, config)
    result = explorer.detect(budget=args.budget)

    print(f"\n{'=' * 60}")
    print(f"  CogniCrypt Detection Result")
    print(f"{'=' * 60}")
    print(f"  Binary:          {args.binary}")
    print(f"  Verdict:         {result.verdict}")
    print(f"  Confidence:      {result.confidence:.4f}")
    print(f"  Paths explored:  {result.paths_explored}")
    print(f"  Time:            {result.elapsed_seconds:.2f}s")
    print(f"{'=' * 60}\n")

    if args.output:
        output = {
            "binary": args.binary,
            "verdict": result.verdict,
            "confidence": result.confidence,
            "paths_explored": result.paths_explored,
            "elapsed_seconds": result.elapsed_seconds,
        }
        Path(args.output).write_text(json.dumps(output, indent=2))

    return 0 if result.verdict == "BENIGN" else 1


def cmd_scan(args: argparse.Namespace) -> int:
    """Scan a directory of binaries."""
    config = _load_config(args)
    setup_logging(config.log_level)

    from cognicrypt.engine.explorer import LLMGuidedExplorer

    binary_dir = Path(args.directory)
    binaries = sorted(f for f in binary_dir.iterdir() if f.is_file())

    if not binaries:
        print(f"No files found in {binary_dir}")
        return 1

    print(f"Scanning {len(binaries)} files in {binary_dir}...\n")

    results = []
    malicious_count = 0

    for binary_path in binaries:
        try:
            explorer = LLMGuidedExplorer(str(binary_path), config)
            result = explorer.detect(budget=args.budget)
            status = "MALICIOUS" if result.verdict == "MALICIOUS" else "BENIGN"
            if result.verdict == "MALICIOUS":
                malicious_count += 1
            print(f"  [{status:>9}] {binary_path.name} (score={result.confidence:.3f})")
            results.append({
                "file": binary_path.name,
                "verdict": result.verdict,
                "confidence": result.confidence,
            })
        except Exception as e:
            print(f"  [   ERROR] {binary_path.name}: {e}")
            results.append({"file": binary_path.name, "verdict": "ERROR"})

    print(f"\nSummary: {malicious_count}/{len(binaries)} malicious")

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))

    return 1 if malicious_count > 0 else 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train the vulnerability classifier."""
    config = _load_config(args)
    setup_logging(config.log_level)

    from cognicrypt.classifier.training import ClassifierTrainer
    from cognicrypt.datasets.generator import DatasetGenerator

    print("Generating training data...")
    gen = DatasetGenerator(config.classifier)

    if args.data_dir:
        features, labels = gen.from_binaries(args.data_dir, args.labels)
    elif args.ember_dir:
        features, labels = gen.from_ember(args.ember_dir)
    else:
        features, labels = gen.synthetic(
            n_malicious=args.n_malicious,
            n_benign=args.n_benign,
        )

    train_f, train_l, val_f, val_l = gen.train_val_split(features, labels)
    print(f"Training: {len(train_f)} samples, Validation: {len(val_f)} samples")

    trainer = ClassifierTrainer(config.classifier, device=config.device)
    history = trainer.train(
        train_f, train_l, val_f, val_l,
        checkpoint_dir=config.checkpoint_dir,
    )

    # Save final model
    output_path = Path(config.checkpoint_dir) / "final_classifier.pt"
    trainer.save(output_path)
    print(f"\nModel saved to {output_path}")
    print(f"Best validation accuracy: {max(history.get('val_acc', [0])):.4f}")

    return 0


def cmd_generate_dataset(args: argparse.Namespace) -> int:
    """Generate a synthetic dataset."""
    config = _load_config(args)
    setup_logging(config.log_level)

    from cognicrypt.datasets.generator import DatasetGenerator
    import numpy as np

    gen = DatasetGenerator(config.classifier)
    features, labels = gen.synthetic(
        n_malicious=args.n_malicious,
        n_benign=args.n_benign,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "features.npy", features)
    np.save(output_dir / "labels.npy", labels)

    print(f"Dataset saved to {output_dir}/")
    print(f"  Features: {features.shape}")
    print(f"  Labels:   {labels.shape} ({int(labels.sum())} malicious, {int(len(labels) - labels.sum())} benign)")

    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """Show system and configuration info."""
    config = _load_config(args)

    print(f"\nCogniCrypt v{__version__}")
    print(f"{'=' * 40}")

    # Python
    print(f"Python:      {sys.version.split()[0]}")

    # PyTorch
    try:
        import torch
        print(f"PyTorch:     {torch.__version__}")
        print(f"CUDA:        {torch.cuda.is_available()} ({torch.cuda.device_count()} GPUs)")
    except ImportError:
        print("PyTorch:     NOT INSTALLED")

    # angr
    try:
        import angr
        print(f"angr:        {angr.__version__}")
    except ImportError:
        print("angr:        NOT INSTALLED")

    # Z3
    try:
        import z3
        print(f"Z3:          {z3.get_version_string()}")
    except ImportError:
        print("Z3:          NOT INSTALLED")

    # Transformers
    try:
        import transformers
        print(f"Transformers: {transformers.__version__}")
    except ImportError:
        print("Transformers: NOT INSTALLED")

    print(f"\nLLM Backend: {config.llm.backend}")
    print(f"RL Mode:     {'lightweight' if config.rl.lightweight else 'full PPO'}")
    print(f"Device:      {config.device}")
    print()

    return 0


def _load_config(args: argparse.Namespace) -> CogniCryptConfig:
    """Load configuration from file or defaults."""
    if hasattr(args, "config") and args.config:
        return CogniCryptConfig.from_yaml(args.config)
    return CogniCryptConfig()


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="cognicrypt",
        description="CogniCrypt: AI-Generated Malware Detection Framework",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", "-c", help="Path to YAML config file")

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # detect
    p_detect = subparsers.add_parser("detect", help="Analyze a binary")
    p_detect.add_argument("binary", help="Path to binary file")
    p_detect.add_argument("--budget", "-b", type=int, default=1000, help="Exploration budget")
    p_detect.add_argument("--output", "-o", help="Output JSON file")

    # scan
    p_scan = subparsers.add_parser("scan", help="Scan a directory")
    p_scan.add_argument("directory", help="Directory of binaries")
    p_scan.add_argument("--budget", "-b", type=int, default=500, help="Budget per binary")
    p_scan.add_argument("--output", "-o", help="Output JSON file")

    # train
    p_train = subparsers.add_parser("train", help="Train the classifier")
    p_train.add_argument("--data-dir", help="Directory of labeled binaries")
    p_train.add_argument("--labels", help="CSV file with labels")
    p_train.add_argument("--ember-dir", help="EMBER dataset directory")
    p_train.add_argument("--n-malicious", type=int, default=1250)
    p_train.add_argument("--n-benign", type=int, default=1250)

    # generate-dataset
    p_gen = subparsers.add_parser("generate-dataset", help="Generate synthetic dataset")
    p_gen.add_argument("--output-dir", "-o", default="./data", help="Output directory")
    p_gen.add_argument("--n-malicious", type=int, default=1250)
    p_gen.add_argument("--n-benign", type=int, default=1250)
    p_gen.add_argument("--seed", type=int, default=42)

    # info
    subparsers.add_parser("info", help="Show system info")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return 0

    commands = {
        "detect": cmd_detect,
        "scan": cmd_scan,
        "train": cmd_train,
        "generate-dataset": cmd_generate_dataset,
        "info": cmd_info,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
