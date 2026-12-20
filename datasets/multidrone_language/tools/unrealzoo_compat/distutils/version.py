"""Compatibility implementation for the legacy distutils.version import."""
from pip._vendor.packaging.version import Version


class LooseVersion:
    def __init__(self, value):
        self.vstring = str(value)
        self._version = Version(self.vstring)

    def __str__(self):
        return self.vstring

    def __repr__(self):
        return f"LooseVersion({self.vstring!r})"

    def _coerce(self, other):
        return other._version if isinstance(other, LooseVersion) else Version(str(other))

    def __eq__(self, other):
        try:
            return self._version == self._coerce(other)
        except Exception:
            return NotImplemented

    def __lt__(self, other):
        return self._version < self._coerce(other)

    def __le__(self, other):
        return self._version <= self._coerce(other)

    def __gt__(self, other):
        return self._version > self._coerce(other)

    def __ge__(self, other):
        return self._version >= self._coerce(other)
