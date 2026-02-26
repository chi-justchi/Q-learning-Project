# Q-learning-Project

Small reinforcement learning project using Q-learning. Includes an autograder and test-suite for running public tests locally.

## Contents

- `reinforcement/` — project source (includes `autograder.py`)
- `test_cases/` — test definitions and solutions
- `requirements.txt` — Python dependencies
- `README.md` — this file

## Prerequisites

- macOS (development machine)
- Python 3.10+ (3.10 or 3.11 recommended)
- Git
- Optionally: `gh` (GitHub CLI) for creating repos

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

If requirements.txt is missing, install common packages manually (e.g., pytest).
Running the project
Run the autograder (example):
python -m reinforcement.autograder --student-code=your_agent.py
