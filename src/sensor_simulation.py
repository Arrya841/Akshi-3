
import random


class Sensor:
    def __init__(self, noise_std=0.1, seed=None):
        if noise_std < 0:
            raise ValueError("Noise standard deviation must be >= 0")

        self.noise_std = noise_std
        self.rng = random.Random(seed)

    def measure(self, true_value):
        noise = self.rng.gauss(0, self.noise_std)
        return true_value + noise


if __name__ == "__main__":
    sensor = Sensor(noise_std=0.1, seed=42)

    for i in range(10):
        print(sensor.measure(5.0))
