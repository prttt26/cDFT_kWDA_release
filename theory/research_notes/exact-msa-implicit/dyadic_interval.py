"""Outward dyadic arithmetic for the Exact MSA branch certificates."""

from dataclasses import dataclass
from fractions import Fraction
from math import factorial


BITS = 80
UNIT = 1 << BITS


def ceil_div(numerator, denominator):
    return -((-numerator) // denominator)


@dataclass(frozen=True, slots=True)
class Interval:
    lo: int
    hi: int

    @classmethod
    def exact(cls, value):
        scaled = Fraction(value) * UNIT
        return cls(scaled.numerator // scaled.denominator,
                   ceil_div(scaled.numerator, scaled.denominator))

    @classmethod
    def bounds(cls, lo, hi):
        assert lo <= hi
        return cls(cls.exact(lo).lo, cls.exact(hi).hi)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        other = as_interval(other)
        if other is NotImplemented:
            return NotImplemented
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = as_interval(other)
        if other is NotImplemented:
            return NotImplemented
        values = (self.lo * other.lo, self.lo * other.hi,
                  self.hi * other.lo, self.hi * other.hi)
        return Interval(min(values) // UNIT, ceil_div(max(values), UNIT))

    __rmul__ = __mul__

    def reciprocal(self):
        assert self.lo * self.hi > 0, "division interval contains zero"
        return Interval(UNIT**2 // self.hi, ceil_div(UNIT**2, self.lo))

    def __truediv__(self, other):
        other = as_interval(other)
        if other is NotImplemented:
            return NotImplemented
        return self * other.reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal() * other

    def abs_upper(self):
        return max(abs(self.lo), abs(self.hi))

    def midpoint(self):
        return (self.lo + self.hi) / (2 * UNIT)


ZERO = Interval(0, 0)
ONE = Interval(UNIT, UNIT)


def as_interval(value):
    if isinstance(value, Interval):
        return value
    if isinstance(value, int):
        return Interval(UNIT * value, UNIT * value)
    return NotImplemented


def arctan_bounds(denominator):
    """The 32-term alternating series and the next upper partial sum."""
    lower = sum(Fraction((-1)**k, (2*k + 1) * denominator**(2*k + 1)) for k in range(32))
    return Interval.bounds(lower, lower + Fraction(1, 65 * denominator**65))


PI = 16 * arctan_bounds(5) - 4 * arctan_bounds(239)
EXP_ORDER = 30
EXP_REMAINDER_UNITS = ceil_div(2 * UNIT, 2**(EXP_ORDER + 1) * factorial(EXP_ORDER + 1))


def exp(value):
    """After range reduction, bound the Taylor remainder by 2 |x|^31 / 31!."""
    reductions = 0
    while value.abs_upper() > UNIT // 2:
        value = Interval(value.lo // 2, ceil_div(value.hi, 2))
        reductions += 1
    polynomial = ONE
    for power in range(EXP_ORDER, 0, -1):
        polynomial = ONE + value * polynomial / power
    error = EXP_REMAINDER_UNITS
    result = polynomial + Interval(-error, error)
    assert result.lo > 0
    for _ in range(reductions):
        result = result * result
    return result


@dataclass(frozen=True, slots=True)
class Dual:
    """First derivatives in interval arithmetic. None denotes a constant."""
    value: Interval
    gradient: tuple | None = None

    @classmethod
    def variable(cls, value, axis, dimensions):
        return cls(value, (ZERO,) * axis + (ONE,) + (ZERO,) * (dimensions - axis - 1))

    def __neg__(self):
        return Dual(-self.value, None if self.gradient is None else tuple(-g for g in self.gradient))

    def __add__(self, other):
        if not isinstance(other, Dual):
            return Dual(self.value + other, self.gradient)
        if other.gradient is None:
            return self + other.value
        if self.gradient is None:
            return other + self.value
        return Dual(self.value + other.value, tuple(a + b for a, b in zip(self.gradient, other.gradient)))

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, Dual):
            gradient = None if self.gradient is None else tuple(a * other for a in self.gradient)
            return Dual(self.value * other, gradient)
        if other.gradient is None:
            return self * other.value
        if self.gradient is None:
            return other * self.value
        gradient = tuple(a * other.value + self.value * b
                         for a, b in zip(self.gradient, other.gradient))
        return Dual(self.value * other.value, gradient)

    __rmul__ = __mul__

    def reciprocal(self):
        inverse = self.value.reciprocal()
        gradient = None if self.gradient is None else tuple(-a * inverse * inverse for a in self.gradient)
        return Dual(inverse, gradient)

    def __truediv__(self, other):
        if isinstance(other, Dual):
            return self * other.reciprocal()
        return self * as_interval(other).reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal() * other
