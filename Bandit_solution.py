"""
Run this file at first, in order to see what is it printng.
Instead of the print() use the respective log level
"""

############################### LOGGER
from abc import ABC, abstractmethod
from loguru import logger

import csv
import numpy as np
import matplotlib.pyplot as plt


# ============================== CONSTANTS ==============================
BANDIT_REWARD = [1, 2, 3, 4]
NUMBER_OF_TRIALS = 20000

# Epsilon-Greedy uses epsilon(t) = 1 / t
# Thompson Sampling: Gaussian rewards with known precision
KNOWN_PRECISION = 1.0
PRIOR_MEAN = 0.0
PRIOR_PRECISION = 1.0

CSV_FILENAME = "bandit_rewards.csv"
LEARNING_PLOT_FILENAME = "learning_process.png"
COMPARISON_PLOT_FILENAME = "algorithm_comparison.png"


# ============================== BASE CLASS ==============================
class Bandit(ABC):
    ##==== DO NOT REMOVE ANYTHING FROM THIS CLASS ====##

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        # store data in csv
        # print average reward (use f strings to make it informative)
        # print average regret (use f strings to make it informative)
        pass


#Visualizations
class Visualization:
    def __init__(self, eg_results, ts_results):
        self.eg_results = eg_results
        self.ts_results = ts_results

    def plot1(self):

        trials_eg = np.arange(1, len(self.eg_results["avg_reward"]) + 1)
        trials_ts = np.arange(1, len(self.ts_results["avg_reward"]) + 1)

        plt.figure(figsize=(12, 8))

        # Epsilon-Greedy linear
        plt.subplot(2, 2, 1)
        plt.plot(trials_eg, self.eg_results["avg_reward"], label="Epsilon-Greedy Avg Reward")
        plt.axhline(
            y=max(BANDIT_REWARD),
            linestyle="--",
            label="Optimal Mean Reward",
        )
        plt.title("Epsilon-Greedy Learning Process (Linear)")
        plt.xlabel("Number of Trials")
        plt.ylabel("Average Reward")
        plt.legend()

        #Epsilon-Greedy log
        plt.subplot(2, 2, 2)
        plt.plot(trials_eg, self.eg_results["avg_reward"], label="Epsilon-Greedy Avg Reward")
        plt.axhline(
            y=max(BANDIT_REWARD),
            linestyle="--",
            label="Optimal Mean Reward",
        )
        plt.xscale("log")
        plt.title("Epsilon-Greedy Learning Process (Log)")
        plt.xlabel("Number of Trials")
        plt.ylabel("Average Reward")
        plt.legend()

        #Thompson Sampling linear
        plt.subplot(2, 2, 3)
        plt.plot(trials_ts, self.ts_results["avg_reward"], label="Thompson Sampling Avg Reward")
        plt.axhline(
            y=max(BANDIT_REWARD),
            linestyle="--",
            label="Optimal Mean Reward",
        )
        plt.title("Thompson Sampling Learning Process (Linear)")
        plt.xlabel("Number of Trials")
        plt.ylabel("Average Reward")
        plt.legend()

        #Thompson Sampling log
        plt.subplot(2, 2, 4)
        plt.plot(trials_ts, self.ts_results["avg_reward"], label="Thompson Sampling Avg Reward")
        plt.axhline(
            y=max(BANDIT_REWARD),
            linestyle="--",
            label="Optimal Mean Reward",
        )
        plt.xscale("log")
        plt.title("Thompson Sampling Learning Process (Log)")
        plt.xlabel("Number of Trials")
        plt.ylabel("Average Reward")
        plt.legend()

        plt.tight_layout()
        plt.savefig(LEARNING_PLOT_FILENAME, dpi=300, bbox_inches="tight")
        plt.show()

    def plot2(self):

        trials_eg = np.arange(1, len(self.eg_results["cumulative_reward"]) + 1)
        trials_ts = np.arange(1, len(self.ts_results["cumulative_reward"]) + 1)

        plt.figure(figsize=(12, 5))

        # Cumulative rewards
        plt.subplot(1, 2, 1)
        plt.plot(trials_eg, self.eg_results["cumulative_reward"], label="Epsilon-Greedy")
        plt.plot(trials_ts, self.ts_results["cumulative_reward"], label="Thompson Sampling")
        plt.title("Cumulative Reward Comparison")
        plt.xlabel("Number of Trials")
        plt.ylabel("Cumulative Reward")
        plt.legend()

        #Cumulative regrets
        plt.subplot(1, 2, 2)
        plt.plot(trials_eg, self.eg_results["cumulative_regret"], label="Epsilon-Greedy")
        plt.plot(trials_ts, self.ts_results["cumulative_regret"], label="Thompson Sampling")
        plt.title("Cumulative Regret Comparison")
        plt.xlabel("Number of Trials")
        plt.ylabel("Cumulative Regret")
        plt.legend()

        plt.tight_layout()
        plt.savefig(COMPARISON_PLOT_FILENAME, dpi=300, bbox_inches="tight")
        plt.show()


#Epsilon Greedy
class EpsilonGreedy(Bandit):
    def __init__(self, p):

        self.true_means = np.array(p, dtype=float)
        self.n_bandits = len(self.true_means)

        #Estimated mean reward of each bandit
        self.estimates = np.zeros(self.n_bandits, dtype=float)

        #Number of times each bandit was selected
        self.counts = np.zeros(self.n_bandits, dtype=int)

        #Logs
        self.selected_bandits = []
        self.rewards = []
        self.regrets = []

        self.results = None

    def __repr__(self):
        return (
            f"EpsilonGreedy(true_means={self.true_means.tolist()}, "
            f"counts={self.counts.tolist()}, "
            f"estimates={self.estimates.tolist()})"
        )

    def pull(self, bandit_index):

        true_mean = self.true_means[bandit_index]
        return np.random.normal(loc=true_mean, scale=1.0)

    def update(self, bandit_index, reward):

        self.counts[bandit_index] += 1
        n = self.counts[bandit_index]
        self.estimates[bandit_index] += (reward - self.estimates[bandit_index]) / n

    def experiment(self, num_trials=NUMBER_OF_TRIALS):

        optimal_mean = np.max(self.true_means)

        for t in range(1, num_trials + 1):
            epsilon = 1.0 / t

            if np.random.rand() < epsilon:
                chosen_bandit = np.random.randint(self.n_bandits)
            else:
                chosen_bandit = int(np.argmax(self.estimates))

            reward = self.pull(chosen_bandit)
            self.update(chosen_bandit, reward)

            regret = optimal_mean - self.true_means[chosen_bandit]

            self.selected_bandits.append(chosen_bandit)
            self.rewards.append(reward)
            self.regrets.append(regret)

        rewards_arr = np.array(self.rewards)
        regrets_arr = np.array(self.regrets)

        self.results = {
            "algorithm": "EpsilonGreedy",
            "selected_bandits": np.array(self.selected_bandits),
            "rewards": rewards_arr,
            "regrets": regrets_arr,
            "cumulative_reward": np.cumsum(rewards_arr),
            "cumulative_regret": np.cumsum(regrets_arr),
            "avg_reward": np.cumsum(rewards_arr) / np.arange(1, len(rewards_arr) + 1),
            "final_estimates": self.estimates.copy(),
            "counts": self.counts.copy(),
        }

        return self.results

    def report(self):

        if self.results is None:
            raise ValueError("Run experiment() before report().")

        cumulative_reward = self.results["cumulative_reward"][-1]
        cumulative_regret = self.results["cumulative_regret"][-1]
        average_reward = np.mean(self.results["rewards"])

        logger.info("Epsilon-Greedy Report")
        logger.info(f"Final estimated means: {self.results['final_estimates']}")
        logger.info(f"Bandit selection counts: {self.results['counts']}")
        logger.info(f"Average reward: {average_reward:.4f}")
        logger.info(f"Cumulative reward: {cumulative_reward:.4f}")
        logger.info(f"Cumulative regret: {cumulative_regret:.4f}")

        self._write_csv()

    def _write_csv(self):

        write_header = False
        try:
            with open(CSV_FILENAME, "r", newline="", encoding="utf-8"):
                pass
        except FileNotFoundError:
            write_header = True

        with open(CSV_FILENAME, "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            if write_header:
                writer.writerow(["Bandit", "Reward", "Algorithm"])

            for bandit, reward in zip(self.selected_bandits, self.rewards):
                writer.writerow([bandit, reward, "EpsilonGreedy"])


#Thompson Sampling
class ThompsonSampling(Bandit):
    def __init__(self, p):

        self.true_means = np.array(p, dtype=float)
        self.n_bandits = len(self.true_means)

        #Posterior parameters for Gaussian mean with known precision
        self.prior_mean = PRIOR_MEAN
        self.prior_precision = PRIOR_PRECISION
        self.observation_precision = KNOWN_PRECISION

        #Per bandit sufficient statistics
        self.counts = np.zeros(self.n_bandits, dtype=int)
        self.sum_rewards = np.zeros(self.n_bandits, dtype=float)

        #Posterior mean and precision
        self.posterior_means = np.full(self.n_bandits, self.prior_mean, dtype=float)
        self.posterior_precisions = np.full(self.n_bandits, self.prior_precision, dtype=float)

        #Logs
        self.selected_bandits = []
        self.rewards = []
        self.regrets = []

        self.results = None

    def __repr__(self):
        return (
            f"ThompsonSampling(true_means={self.true_means.tolist()}, "
            f"counts={self.counts.tolist()}, "
            f"posterior_means={self.posterior_means.tolist()}, "
            f"posterior_precisions={self.posterior_precisions.tolist()})"
        )

    def pull(self, bandit_index):

        true_mean = self.true_means[bandit_index]
        return np.random.normal(loc=true_mean, scale=1.0)

    def update(self, bandit_index, reward):

        self.counts[bandit_index] += 1
        self.sum_rewards[bandit_index] += reward

        n = self.counts[bandit_index]
        lambda_n = self.prior_precision + n * self.observation_precision
        m_n = (
            self.prior_precision * self.prior_mean
            + self.observation_precision * self.sum_rewards[bandit_index]
        ) / lambda_n

        self.posterior_precisions[bandit_index] = lambda_n
        self.posterior_means[bandit_index] = m_n

    def experiment(self, num_trials=NUMBER_OF_TRIALS):
        optimal_mean = np.max(self.true_means)

        for _ in range(num_trials):
            sampled_means = np.random.normal(
                loc=self.posterior_means,
                scale=np.sqrt(1.0 / self.posterior_precisions),
            )
            chosen_bandit = int(np.argmax(sampled_means))

            reward = self.pull(chosen_bandit)
            self.update(chosen_bandit, reward)

            regret = optimal_mean - self.true_means[chosen_bandit]

            self.selected_bandits.append(chosen_bandit)
            self.rewards.append(reward)
            self.regrets.append(regret)

        rewards_arr = np.array(self.rewards)
        regrets_arr = np.array(self.regrets)

        self.results = {
            "algorithm": "ThompsonSampling",
            "selected_bandits": np.array(self.selected_bandits),
            "rewards": rewards_arr,
            "regrets": regrets_arr,
            "cumulative_reward": np.cumsum(rewards_arr),
            "cumulative_regret": np.cumsum(regrets_arr),
            "avg_reward": np.cumsum(rewards_arr) / np.arange(1, len(rewards_arr) + 1),
            "final_estimates": self.posterior_means.copy(),
            "counts": self.counts.copy(),
        }

        return self.results

    def report(self):
        if self.results is None:
            raise ValueError("Run experiment() before report().")

        cumulative_reward = self.results["cumulative_reward"][-1]
        cumulative_regret = self.results["cumulative_regret"][-1]
        average_reward = np.mean(self.results["rewards"])

        logger.info("Thompson Sampling Report")
        logger.info(f"Final posterior means: {self.results['final_estimates']}")
        logger.info(f"Bandit selection counts: {self.results['counts']}")
        logger.info(f"Average reward: {average_reward:.4f}")
        logger.info(f"Cumulative reward: {cumulative_reward:.4f}")
        logger.info(f"Cumulative regret: {cumulative_regret:.4f}")

        self._write_csv()

    def _write_csv(self):

        write_header = False
        try:
            with open(CSV_FILENAME, "r", newline="", encoding="utf-8"):
                pass
        except FileNotFoundError:
            write_header = True

        with open(CSV_FILENAME, "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            if write_header:
                writer.writerow(["Bandit", "Reward", "Algorithm"])

            for bandit, reward in zip(self.selected_bandits, self.rewards):
                writer.writerow([bandit, reward, "ThompsonSampling"])


#Comparison
def comparison():
    with open(CSV_FILENAME, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Bandit", "Reward", "Algorithm"])

    eg = EpsilonGreedy(BANDIT_REWARD)
    ts = ThompsonSampling(BANDIT_REWARD)

    eg_results = eg.experiment()
    ts_results = ts.experiment()

    eg.report()
    ts.report()

    viz = Visualization(eg_results, ts_results)
    viz.plot1()
    viz.plot2()

    logger.info("Final Comparison")
    logger.info(
        f"Epsilon-Greedy cumulative reward: "
        f"{eg_results['cumulative_reward'][-1]:.4f}"
    )
    logger.info(
        f"Thompson Sampling cumulative reward: "
        f"{ts_results['cumulative_reward'][-1]:.4f}"
    )
    logger.info(
        f"Epsilon-Greedy cumulative regret: "
        f"{eg_results['cumulative_regret'][-1]:.4f}"
    )
    logger.info(
        f"Thompson Sampling cumulative regret: "
        f"{ts_results['cumulative_regret'][-1]:.4f}"
    )


if __name__ == '__main__':
    comparison()