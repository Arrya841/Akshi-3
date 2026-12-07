import math


def probability_to_log_odds(p):
    if not 0 <= p <= 1:
        raise ValueError("probability must be between 0 and 1")
    if p == 0:
        return -math.inf
    if p == 1:
        return math.inf
    return math.log(p) - math.log1p(-p)

def log_odds_to_probability(l):
    if l >= 0:
        return 1 / (1 + math.exp(-l))
    exp_l = math.exp(l)
    return exp_l / (1 + exp_l)


class BayesianCell:
    def __init__(self, prior=0.5):
        self.log_odds = probability_to_log_odds(prior)
        self.l_occupied = probability_to_log_odds(0.7)
        self.l_free = probability_to_log_odds(0.3)

    def update(self, hit):
        if hit:
            self.log_odds += self.l_occupied
        else:
            self.log_odds += self.l_free
        self.log_odds = max(-5, min(5, self.log_odds))
        return self.log_odds
        
    def probability(self):
        return log_odds_to_probability(self.log_odds)


if __name__ == "__main__":

    for p in [0.1, 0.3, 0.5, 0.7, 0.9]:

        l = probability_to_log_odds(p)
        recovered_p = log_odds_to_probability(l)

        print(p, l, recovered_p)
    cell = BayesianCell()

    print("Initial:", cell.probability())

    cell.update(True)
    print("After hit 1:", cell.probability())

    cell.update(True)
    print("After hit 2:", cell.probability())

    cell.update(True)
    print("After hit 3:", cell.probability())

    cell.update(False)
    print("After free:", cell.probability())