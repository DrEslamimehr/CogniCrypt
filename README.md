# CogniCrypt Prototype

This repository contains a **prototype implementation** of
CogniCrypt—a framework for detecting zero‑day, AI‑generated malware
using a combination of concolic execution and large language models.
The design follows the algorithms and system architecture outlined in
the paper *“CogniCrypt: Synergistic Directed Execution and
LLM‑Driven Analysis for Zero‑Day AI‑Generated Malware Detection”* by
George Edwards and Mahdi Eslamimehr.

The goal of this repository is to provide a scaffold that can be
extended into a fully functional detector once all required
dependencies (angr, z3, PyTorch, Transformers, TRL, etc.) are
available.  In the absence of those packages, the prototype falls
back to deterministic heuristics and simple models to remain runnable
on constrained environments.

## Components

The implementation is organised into the following modules inside the
`cognicrypt` package:

* **`cognicrypt/engine.py`** – A concolic execution engine.  When
  `angr` and `claripy` are installed it uses them to explore
  execution paths just like the engine described in Section 5.2 of
  the paper【948279467055932†L668-L731】.  Without those libraries it falls back to
  executing a user‑supplied Python function on randomly generated
  inputs and synthesises dummy path constraints and branch points.

* **`cognicrypt/llm_prioritizer.py`** – An LLM‑based path prioritiser.
  The original system leverages large language models to rank
  execution paths by their likelihood of exposing malicious behaviour
  using prompts akin to Listing 1.3【948279467055932†L745-L860】.  This module loads a
  Hugging Face model if the `transformers` library is available;
  otherwise it uses a deterministic hash over the constraint and
  disassembly strings to produce a reproducible score.

* **`cognicrypt/classifier.py`** – A vulnerability classifier that
  implements Algorithm 2 and Algorithm 4【948279467055932†L524-L600】.  It extracts
  simple numerical features from symbolic path constraints and
  execution traces (e.g. variable count, parentheses depth, API call
  histogram, control‑flow metrics) and feeds them into either a
  PyTorch multilayer perceptron or a logistic regression model.
  Training code and hyperparameters should be provided by the user if
  a neural network is desired.

* **`cognicrypt/rl_feedback.py`** – A reinforcement learning feedback
  module implementing a lightweight analogue of Algorithm 3
  【948279467055932†L552-L577】.  It adjusts the path prioritiser’s scores based
  on detection outcomes via a simple reward mechanism.

* **`cognicrypt/signature.py`** – A signature synthesiser based on
  Algorithm 5【948279467055932†L603-L621】.  It clusters malicious path
  constraints using DBSCAN from scikit‑learn and derives a
  generalised signature by intersecting the constraints and common
  trace tokens.

* **`cognicrypt/cognicrypt.py`** – A high‑level orchestration script
  that implements the main detection loop from Algorithm 1
  【948279467055932†L465-L521】.  It glues together the engine, prioritiser,
  classifier and RL module to explore program paths, classify them and
  either halt on the first malicious detection or exhaust a user
  configurable exploration budget.

## Installation

This prototype is designed to run out of the box on Python 3.10 or
higher without any external dependencies.  To leverage the full
capabilities described in the paper, install the following packages
into your Python environment (commands reflect versions cited in
Section 5.6 of the paper【948279467055932†L1020-L1050】):

```bash
python3.11 -m venv cognicrypt_env
source cognicrypt_env/bin/activate
pip install angr==9.2.100 z3-solver==4.12.6.0
pip install torch==2.2.1
pip install transformers==4.38.2 trl==0.7.11
pip install scikit-learn==1.4.1 pyzmq==25.1.2
pip install lief==0.14.1 capstone==5.0.1
pip install networkx==3.2.1
```

Note that some of these packages (e.g. `angr` and `z3-solver`) may
require system‑level dependencies and a Linux environment to build.
If installation fails you may need to consult the respective
projects’ documentation.

## Usage

To use CogniCrypt on a Python function or a compiled binary, import
the top‑level `detect` function and call it with the program to
analyse.  For example:

```python
from cognicrypt import detect

def my_prog(inp: bytes) -> int:
    # This is a trivial program that always returns zero
    return 0

result = detect(my_prog, budget=10)
print(result.label)  # "BENIGN" or "MALICIOUS"
print(result.path_constraint)
print(result.concrete_trace)
```

When running in environments with angr installed, you can pass the
path to a binary file instead of a Python function.  See the
docstrings in `cognicrypt/engine.py` for details.

## Limitations

* **Symbolic Execution** – Without `angr` and `z3`, the engine
  cannot perform true concolic execution or satisfiability checking.
  It generates one dummy constraint and a single branch point per
  exploration to illustrate the algorithmic flow.

* **LLM Path Prioritisation** – In the absence of the `transformers`
  library and a model checkpoint, the prioritiser falls back to a
  deterministic hash.  You can supply your own model name when
  constructing an `LLMPathPrioritizer` to enable LLM scoring.

* **Classifier Training** – A fully fledged transformer classifier
  like the one in Table 2 of the paper【948279467055932†L864-L880】 is not
  included.  Users must train their own model on symbolic and
  concrete trace features and adapt the classification code
  accordingly.

* **Reinforcement Learning** – The RL module in this prototype
  implements a simple reward table rather than PPO.  Integrating
  TRL’s PPO trainer requires the `trl` package and further tuning.

Nevertheless, this repository provides a ready‑to‑push baseline that
mirrors the structure of the CogniCrypt framework and can be
extended as required.# CogniCrypt
