# Homework 2 - A/B Testing

This project implements two multi-armed bandit algorithms for advertisement selection.

- Epsilon-Greedy with decaying epsilon with epsilon = 1/t
- Thompson Sampling with known precision

## Experiment setup
- Bandit rewards: [1, 2, 3, 4]
- Number of trials: 20000

## Outputs
- Learning process plots
- Cumulative reward comparison
- Cumulative regret comparison
- CSV file with rewards

## Run
```bash
pip install -r requirements.txt
python Bandit_solution.py


## Bonus: Better Implementation Plan
A better implementation plan would separate the reward environment, the experiment runner, the algorithm classes, and the visualization logic into independent reusable modules. This would reduce duplicated code, improve readability, and make it easier to add more methods such as UCB or Optimistic Initial Values.