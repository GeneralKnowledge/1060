"""Seat rotation: each deck is played once per rotation so every agent holds every hand from every seat."""


def rotations(n: int) -> list[list[int]]:
    """rotations(n)[r][seat] = index of the agent sitting in `seat` for rotation r."""
    return [[(seat + r) % n for seat in range(n)] for r in range(n)]
