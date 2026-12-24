"""Shared slide-to-canvas geometry in level-zero coordinates."""
from dataclasses import dataclass

SIZE = 1024
PATCH = 224


@dataclass(frozen=True)
class Frame:
    width: int
    height: int

    def __post_init__(self):
        if min(self.width, self.height) <= 0:
            raise ValueError("Slide dimensions must be positive")

    @property
    def box(self):
        """Return left, top, resized width and resized height."""
        scale = SIZE / max(self.width, self.height)
        w, h = (max(1, int(n * scale)) for n in (self.width, self.height))
        return (SIZE - w) // 2, (SIZE - h) // 2, w, h

    def patches(self):
        for y in range(0, self.height - PATCH + 1, PATCH):
            for x in range(0, self.width - PATCH + 1, PATCH):
                yield x, y

    def sample(self, u, v):
        """Nearest-neighbour source coordinate for an unpadded output pixel."""
        _, _, w, h = self.box
        return u * self.width // w, v * self.height // h
