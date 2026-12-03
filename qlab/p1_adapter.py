"""P1 finite-action adapter for causal forecasting and execution accounting.

This stdlib-only module is importable by P1 on Python 3.11/3.12. It uses a
seeded synthetic market, so no private research snapshot needs to cross runtimes.
"""
import math
import random
import statistics


def group(split, seed):
    return f"synthetic-ar1-{split}-{seed}"


def family(split, seed):
    return "causal-deviation-and-execution"


class Episode:
    def __init__(self, spec):
        self.group = group(spec["split"], spec["seed"])
        rng = random.Random(self.group)
        self.prices = [100.0]
        # Known stationary log deviation with an autoregressive coefficient of .6.
        deviation = 0.0
        for _ in range(8):
            deviation = 0.6 * deviation + rng.gauss(0., 0.012)
            self.prices.append(round(100 * math.exp(deviation), 5))
        self.q = rng.randrange(3, 12)
        self.depth = rng.randrange(1, self.q)
        self.fee = rng.choice((1, 3, 5))
        self.ask = round(self.prices[-1] * 1.002, 4)
        self.mark = round(self.ask * rng.uniform(0.99, 1.01), 4)
        self.answers = []
        # Choices are ledger/feature outputs. Verify selected *values*.
        history = list(map(math.log, self.prices[-6:-1]))
        self.z = (math.log(self.prices[-1]) - statistics.mean(history)) / statistics.stdev(history)
        cost = self.depth * self.ask * self.fee / 10000
        self.pnl = self.depth * (self.mark - self.ask) - cost
        causal = f"{self.z:.8f}"
        profit = f"{self.pnl:.8f}"
        self.options = [[causal, f"{-self.z:.8f}", f"{self.z * math.sqrt(5/4):.8f}"],
                        [profit, f"{self.q*(self.mark-self.ask-self.ask*self.fee/10000):.8f}",
                         f"{self.depth*(self.mark-self.ask):.8f}"]]
        # Ensure all distractors differ even on degenerate rounded inputs.
        for values in self.options:
            for index in range(1, len(values)):
                while values[index] in values[:index]:
                    values[index] = f"{float(values[index])+0.0001:.8f}"
            rng.shuffle(values)
        self.done = False

    def observe(self):
        if self.done:
            return {"instruction": "Episode complete.", "context": self.group, "actions": []}
        stage = len(self.answers)
        if stage == 0:
            instruction = "Select the current causal standardized log-price deviation."
            context = (f"Available prices in event order: {self.prices}. Use the last rate and "
                       "the five preceding log rates, with sample standard deviation.")
        else:
            instruction = "Select the marked net P&L in USD after the buy order."
            context = (f"An IOC buy for {self.q} units encounters {self.depth} units at the "
                       f"first eligible ask of {self.ask}. Mark at {self.mark}. Charge "
                       f"{self.fee} bp of executed notional. Initial position is zero.")
        return {"instruction": instruction, "context": context, "actions": self.options[stage][:]}

    def step(self, index):
        if self.done or type(index) is not int or not 0 <= index < 3:
            raise ValueError("invalid research action")
        self.answers.append(float(self.options[len(self.answers)][index]))
        self.done = len(self.answers) == 2

    def reference(self):
        stage = len(self.answers)
        return self.options[stage].index(f"{(self.z, self.pnl)[stage]:.8f}")

    def verify(self):
        # Direct sums and a cash-plus-inventory formula independent of the
        # answer-generator's statistics and gain calculations.
        h = [math.log(p) for p in self.prices[-6:-1]]
        avg = sum(h) / len(h)
        sd = math.sqrt(sum((x-avg)**2 for x in h) / (len(h)-1))
        z = (math.log(self.prices[-1])-avg) / sd
        cash = -self.ask * self.depth * (1 + self.fee/10000)
        pnl = cash + self.depth * self.mark
        flags = {name: len(self.answers) > i and abs(self.answers[i]-value) < 6.e-9
                 for i, (name, value) in enumerate([("causal_feature", z), ("financial_accounting", pnl)])}
        return {"success": self.done and all(flags.values()), "reward": sum(flags.values())/2,
                "components": {k: float(v) for k, v in flags.items()},
                "violations": [k for k, v in flags.items() if not v]}


build = Episode
