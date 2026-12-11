"""Lookup at an optical station, including explicitly shared vertical apertures."""

from collections import defaultdict


class SpatialIndex:
    def __init__(self, entries):
        self.exact = {}
        self.spanning = defaultdict(list)
        for x, y, optic in entries:
            key = (x, y, optic.z)
            if key in self.exact:
                raise ValueError(f"Two optics occupy {key}")
            self.exact[key] = optic
            if optic.params.get("span_z") or optic.params.get("span_z_levels"):
                self.spanning[x, y].append(optic)

    def get(self, x, y, z):
        if (x, y, z) in self.exact:
            return self.exact[x, y, z]
        matches = [
            c
            for c in self.spanning.get((x, y), ())
            if c.params.get("span_z") or z in c.params.get("span_z_levels", ())
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous aperture at {(x, y, z)}")
        return matches[0] if matches else None
