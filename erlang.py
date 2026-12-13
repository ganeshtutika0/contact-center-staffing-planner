"""Erlang C: how many agents are needed so that the service level target is met.

Erlang C assumes that callers never hang up while waiting and that all agents are equal.
Real planning tools often use Erlang A or simulation; this is the classic basic model.
"""
import math


def erlang_c(agents, traffic):
    """Probability that a call has to wait (agents = number of agents, traffic in erlangs)."""
    if agents <= traffic:
        return 1.0
    b = 1.0                                   # Erlang B by recursion (numerically stable)
    for k in range(1, agents + 1):
        b = traffic * b / (k + traffic * b)
    return b / (1 - (traffic / agents) * (1 - b))


def service_level(agents, calls, aht, threshold=20, interval=1800):
    """Share of calls answered within `threshold` seconds."""
    if calls <= 0:
        return 1.0
    traffic = calls * aht / interval
    if agents <= traffic:
        return 0.0
    wait_prob = erlang_c(agents, traffic)
    return 1 - wait_prob * math.exp(-(agents - traffic) * threshold / aht)


def occupancy(agents, calls, aht, interval=1800):
    if agents <= 0:
        return 0.0
    return calls * aht / interval / agents


def required_agents(calls, aht, target=0.8, threshold=20, interval=1800, max_occupancy=0.9):
    """Smallest number of agents on the phone that meets the target and the occupancy limit."""
    if calls <= 0:
        return 0
    traffic = calls * aht / interval
    n = max(1, math.ceil(traffic))
    while True:
        if (service_level(n, calls, aht, threshold, interval) >= target
                and traffic / n <= max_occupancy):
            return n
        n += 1


def scheduled_agents(required, shrinkage=0.25):
    """Agents that have to be rostered so that `required` are available after shrinkage."""
    if required <= 0:
        return 0
    return math.ceil(required / (1 - shrinkage))
