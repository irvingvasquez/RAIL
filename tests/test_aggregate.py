"""Offline unit tests for deterministic aggregation."""

from __future__ import annotations

from rail.aggregate import clamp, finalize, minimum_rule, rho


def test_rho_regulated_uncertified():
    assert rho(True, False) == 7


def test_rho_otherwise_neutral():
    assert rho(False, False) == 9
    assert rho(True, True) == 9
    assert rho(False, True) == 9


def test_real_data_poc():
    l_star, binding = minimum_rule(5, [9, 9, 9, 9, 9, 9], False, False)
    assert l_star == 5
    assert binding == []


def test_legal_gap():
    caps = [9, 9, 9, 4, 9, 9]
    l_star, binding = minimum_rule(5, caps, False, False)
    assert l_star == 4
    assert binding == ["D4"]


def test_regulated_no_cert():
    l_star, binding = minimum_rule(9, [9, 9, 9, 9, 9, 9], True, False)
    assert l_star == 7
    assert binding == ["R9"]


def test_monitored_production():
    l_star, binding = minimum_rule(9, [9, 9, 9, 9, 9, 9], False, False)
    assert l_star == 9
    assert binding == []


def test_two_caps():
    caps = [6, 9, 9, 4, 9, 9]
    l_star, binding = minimum_rule(8, caps, False, False)
    assert l_star == 4
    assert binding == ["D4"]


def test_non_binding_cap():
    caps = [9, 6, 9, 9, 9, 9]
    l_star, binding = minimum_rule(3, caps, False, False)
    assert l_star == 3
    assert binding == []


def test_chief_confirms():
    final, l_star, applied = finalize(5, [9, 9, 9, 4, 9, 9], False, False, 4)
    assert final == 4
    assert l_star == 4
    assert "CHIEF" not in applied
    assert applied == ["D4"]


def test_chief_lowers():
    final, l_star, applied = finalize(5, [9, 9, 9, 4, 9, 9], False, False, 3)
    assert final == 3
    assert l_star == 4
    assert "CHIEF" in applied


def test_chief_cannot_raise():
    final, l_star, applied = finalize(5, [9, 9, 9, 4, 9, 9], False, False, 8)
    assert final == 4
    assert l_star == 4
    assert "CHIEF" not in applied


def test_clamp():
    assert clamp(8, 4) == 4
    assert clamp(3, 4) == 3
    assert clamp(0, 4) == 1
