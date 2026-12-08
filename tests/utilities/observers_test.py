# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea.utilities import Observable, _IObserver


class Recorder(_IObserver):
    def __init__(self):
        self.events: list[tuple[Observable, str]] = []

    def _update(self, observable: Observable, event: str) -> None:
        self.events.append((observable, event))


def test_observable_starts_without_observers():
    assert Observable().observers == []


def test_observable_observers_is_a_copy():
    observable = Observable()
    observable.observers.append(Recorder())
    assert observable.observers == []


def test_observable__add_observer_adds_an_observer_once():
    observable, observer = Observable(), Recorder()
    observable._add_observer(observer)
    observable._add_observer(observer)
    assert observable.observers == [observer]


def test_observable__add_observer_rejects_a_non_observer(capsys):
    observable = Observable()
    observable._add_observer(object())
    assert observable.observers == []
    assert "observer must be an _IObserver" in capsys.readouterr().out


def test_observable__remove_observer_removes_it():
    observable, observer = Observable(), Recorder()
    observable._add_observer(observer)
    observable._remove_observer(observer)
    assert observable.observers == []


def test_observable__remove_observer_ignores_an_unknown_observer():
    observable, observer = Observable(), Recorder()
    observable._add_observer(observer)
    observable._remove_observer(Recorder())
    assert observable.observers == [observer]


def test_observable__notify_sends_the_event_to_every_observer():
    observable, first, second = Observable(), Recorder(), Recorder()
    observable._add_observer(first)
    observable._add_observer(second)
    observable._notify("meshChanged")
    assert first.events == second.events == [(observable, "meshChanged")]


def test_i_observer_cannot_be_instantiated_without__update():
    with pytest.raises(TypeError):
        _IObserver()  # type: ignore[abstract]


def test_i_observer__update_is_called_on_each_notification():
    observable, observer = Observable(), Recorder()
    observable._add_observer(observer)
    observable._notify("first")
    observable._notify("second")
    assert observer.events == [(observable, "first"), (observable, "second")]
