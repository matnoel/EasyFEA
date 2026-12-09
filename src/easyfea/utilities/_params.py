# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from abc import ABC, abstractmethod
from typing import Iterable, Callable
from functools import partialmethod
import numpy as np
import copy

from . import _types


def _check_is_bool(value: bool) -> None:
    """Checks whether the value is a boolean"""
    assert isinstance(value, bool), "Must be a boolean."


def _check_is_string(value: str) -> None:
    """Checks whether the value is a string"""
    assert isinstance(value, str), "Must be a string."


def _check_is_scalar(value: _types.Number | _types.Numbers) -> None:
    """Checks whether the value is positive"""
    assert isinstance(value, (int, float)), "must be a scalar value"


def _check_is_scalar_or_field(value: _types.Number | _types.Numbers) -> None:
    """Checks whether the value is a scalar, one value per element, or one per integration point."""
    if isinstance(value, (int, float)):
        return
    assert isinstance(value, np.ndarray) and value.ndim in (
        1,
        2,
    ), "must be a scalar, an (ne,) array or an (ne, nq) array"


def _check_is_positive(value: _types.Number | _types.Numbers) -> None:
    """Checks whether the value is positive"""
    error_text = "Must be >= 0!"
    if isinstance(value, (int, float)):
        assert value >= 0.0, error_text
    elif isinstance(value, Iterable):
        assert np.all(np.asarray(value) >= 0.0), error_text
    else:
        raise TypeError("Unknown type.")


def _check_is_strictly_positive(value: _types.Number | _types.Numbers) -> None:
    """Checks whether the value is strictly positive"""
    error_text = "Must be > 0!"
    if isinstance(value, (int, float)):
        assert value > 0.0, error_text
    elif isinstance(value, Iterable):
        assert np.all(np.asarray(value) > 0.0), error_text
    else:
        raise TypeError("Unknown type.")


def _check_is_negative(value: float | Iterable) -> None:
    """Checks whether the value is negative"""
    error_text = "Must be <= 0!"
    if isinstance(value, (int, float)):
        assert value <= 0.0, error_text
    elif isinstance(value, Iterable):
        assert np.all(np.asarray(value) <= 0.0), error_text
    else:
        raise TypeError("Unknown type.")


def _check_is_in_intervaloo(value: float | Iterable, inf, sup) -> None:
    """Checks whether the value is in ]inf, sup["""
    assert inf < sup
    error_text = f"Must be in ]{inf}, {sup}["
    if isinstance(value, (int, float)):
        assert inf < value < sup, error_text
    elif isinstance(value, Iterable):
        values = np.asarray(value)
        tests = (inf < values) & (values < sup)
        assert np.all(tests), error_text
    else:
        raise TypeError("Unknown type.")


def _check_is_in_intervalcc(value: float | Iterable, inf, sup) -> None:
    """Checks whether the value is in [inf, sup]"""
    assert inf < sup
    error_text = f"Must be in [{inf}, {sup}]"
    if isinstance(value, (int, float)):
        assert inf <= value <= sup, error_text
    elif isinstance(value, Iterable):
        values = np.asarray(value)
        tests = (inf <= values) & (values <= sup)
        assert np.all(tests), error_text
    else:
        raise TypeError("Unknown type.")


def _check_is_in_intervalco(value: float | Iterable, inf, sup) -> None:
    """Checks whether the value is in [inf, sup["""
    assert inf < sup
    error_text = f"Must be in [{inf}, {sup}["
    values = np.asarray(value)
    assert np.all((inf <= values) & (values < sup)), error_text


def _check_is_in_intervaloc(value: float | Iterable, inf, sup) -> None:
    """Checks whether the value is in ]inf, sup]"""
    assert inf < sup
    error_text = f"Must be in ]{inf}, {sup}]"
    values = np.asarray(value)
    assert np.all((inf < values) & (values <= sup)), error_text


def _check_is_int_above(value: int, inf: int) -> None:
    """Checks whether the value is an int > inf"""
    assert isinstance(value, (int, np.integer)) and not isinstance(value, bool), (
        "Must be an int."
    )
    assert value > inf, f"Must be > {inf}!"


def _check_is_in_values(value, values: Iterable) -> None:
    """Checks whether the value is in [inf, sup]"""
    error_text = f"{value} Must be in {values}"
    assert value in values, error_text


def _check_is_vector(value) -> None:
    """Checks whether the value is a (..., 3) numpy array."""
    error_text = "value must be a (3,), (ne, 3) or (ne, nq, 3) array"
    assert isinstance(value, np.ndarray) and value.shape[-1] == 3 and value.ndim <= 3, (
        error_text
    )


class Updatable(ABC):
    @abstractmethod
    def request_update(self, value=True) -> None:
        """Indicates whether the object needs to be updated."""
        self.__needs_update = value

    @property
    def needs_update(self) -> bool:
        """The object needs to be updated."""
        try:
            return self.__needs_update
        except AttributeError:
            self.__needs_update = True
            return self.__needs_update


class _Parameter:
    def __set_name__(self, owner, name):
        self.__name = name

    def __get__(self, instance, owner):
        return copy.copy(instance.__dict__[self.__name])

    def __set__(self, instance, value):
        self._check_value(value)
        instance.__dict__[self.__name] = value
        if isinstance(instance, Updatable):
            instance.request_update()

    def _check_value(self, value):
        raise NotImplementedError(f"Checker not implemented on {type(self)}")


class BoolParameter(_Parameter):
    def _check_value(self, value):
        _check_is_bool(value)


class StringParameter(_Parameter):
    def _check_value(self, value):
        _check_is_string(value)


class ScalarParameter(_Parameter):
    def _check_value(self, value):
        _check_is_scalar(value)


class ScalarOrFieldParameter(_Parameter):
    """A scalar, or one value per element and integration point — an ``(ne, nq)`` array."""

    def _check_value(self, value):
        _check_is_scalar_or_field(value)


class PositiveParameter(_Parameter):
    def _check_value(self, value):
        _check_is_positive(value)


class PositiveScalarParameter(_Parameter):
    def _check_value(self, value):
        _check_is_scalar(value)
        _check_is_positive(value)


class StrictlyPositiveParameter(_Parameter):
    def _check_value(self, value):
        _check_is_strictly_positive(value)


class StrictlyPositiveScalarParameter(_Parameter):
    def _check_value(self, value):
        _check_is_scalar(value)
        _check_is_strictly_positive(value)


class NegativeParameter(_Parameter):
    def _check_value(self, value):
        _check_is_negative(value)


class IntAboveParameter(_Parameter):
    def __init__(self, inf: int):
        self.__inf = inf

    def _check_value(self, value):
        _check_is_int_above(value, self.__inf)


class ParameterInValues(_Parameter):
    def __init__(self, values):
        self.__values = values

    def _check_value(self, value):
        _check_is_in_values(value, self.__values)


class IntervalooParameter(_Parameter):
    def __init__(self, inf: float, sup: float):
        self.__inf = inf
        self.__sup = sup

    def _check_value(self, value):
        _check_is_in_intervaloo(value, inf=self.__inf, sup=self.__sup)


class IntervalooScalarParameter(IntervalooParameter):
    def _check_value(self, value):
        _check_is_scalar(value)
        super()._check_value(value)


class IntervalccParameter(_Parameter):
    def __init__(self, inf: float, sup: float):
        self.__inf = inf
        self.__sup = sup

    def _check_value(self, value):
        _check_is_in_intervalcc(value, inf=self.__inf, sup=self.__sup)


class IntervalccScalarParameter(IntervalccParameter):
    def _check_value(self, value):
        _check_is_scalar(value)
        super()._check_value(value)


class IntervalcoParameter(_Parameter):
    def __init__(self, inf: float, sup: float):
        self.__inf = inf
        self.__sup = sup

    def _check_value(self, value):
        _check_is_in_intervalco(value, inf=self.__inf, sup=self.__sup)


class IntervalcoScalarParameter(IntervalcoParameter):
    def _check_value(self, value):
        _check_is_scalar(value)
        super()._check_value(value)


class IntervalocParameter(_Parameter):
    def __init__(self, inf: float, sup: float):
        self.__inf = inf
        self.__sup = sup

    def _check_value(self, value):
        _check_is_in_intervaloc(value, inf=self.__inf, sup=self.__sup)


class IntervalocScalarParameter(IntervalocParameter):
    def _check_value(self, value):
        _check_is_scalar(value)
        super()._check_value(value)


class VectorParameter(_Parameter):
    def _check_value(self, value):
        _check_is_vector(value)


class InstanceParameter(_Parameter):
    def __init__(self, check_functions: list[Callable | partialmethod] | None = None):
        if check_functions is None:
            check_functions = []
        error = "check_functions must be a list of function."
        assert isinstance(check_functions, Iterable), error
        for function in check_functions:
            # fmt: off
            assert (
                callable(function) or
                isinstance(function, partialmethod)
            ), error
            # fmt: on
        self.__check_functions = check_functions

    def __set__(self, instance, value):
        self.__instance = instance
        return super().__set__(instance, value)

    def _check_value(self, value):
        instance = self.__instance
        for function in self.__check_functions:
            if isinstance(function, partialmethod):
                function = function.__get__(instance, type(instance))
                function(value)
            else:
                function(value)
