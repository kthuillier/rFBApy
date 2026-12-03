# ==============================================================================
# Import
# ==============================================================================
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from math import exp, floor, inf, isnan, log, log10
from pathlib import Path

import copy

import pandas as pd  # type: ignore

# ~ Custom modules
from rFBApy.rfba import (
    update_biomass,
    update_kinetics,
    load_networks,
    init_regulatory_network,
)

from rFBApy.fba import DEFAULT_SOLVER, FluxBalanceAnalysis
from rFBApy.metabolic_network import MetabolicNetwork
from rFBApy.regulatory_network import RegulatoryNetwork

# ~ Custom type
PendingEvents = dict[str, list[tuple[int, float]]]
    # Les listes sont supposées triées dans l'ordre croissant selon le float.

# ==============================================================================
# Global
# ==============================================================================
TAG_METABOLITE: str = "(met)"
TAG_REACTION: str = "(reaction)"
TAG_REGULATION: str = "(state)"

TIME_TOLERANCE: float = 1e-8
METABOLITE_TOLERANCE: float = 1e-8
FLUX_TOLERANCE: float = 1e-8
ACCURACY: float = 1e-8

BIOMASS: float = 1e-2
REGULATORY_DELAY: float = 0.25

def schedule_regulatory_transitions(
    mn: MetabolicNetwork,
    x: dict[str, int | None],
    desired_x: dict[str, int | None],
    pending_events: PendingEvents,
    current_time: float,
) -> PendingEvents:
    pending_events_: PendingEvents = copy.deepcopy(pending_events)

    for key, value in desired_x.items():
        if value is None or key in mn.metabolites(True, False):
            continue

        events = pending_events_.get(key, [])
        projected_state = events[-1][0] if events else x.get(key)

        # Si l'état "actuel" en current_time + delay est encore `value`, on ignore
        # l'actualisation car on sera forcément encore sur `value`.
        if projected_state == value:
            continue

        pending_events_.setdefault(key, []).append(
            (value, current_time + REGULATORY_DELAY)
        )

    return pending_events_

def initialize_simulation(
    mn: MetabolicNetwork,
    bn: RegulatoryNetwork| None,
    fba: FluxBalanceAnalysis, 
    obj: str,
    concentrations: dict[str, float],  # noqa: B006
    state: dict[str, int],  # noqa: B006
    mutations: dict[str, int],  # noqa: B006
    settings: dict[str, bool | int | float],  # noqa: B006
    biomass: float,
    time_tolerance: float,
    lpeps: float,
    pfba: bool = True,
) -> tuple[dict[str, float], dict[str, float], dict[str, int | None], float, float, PendingEvents]:
    v: dict[str, float] = {r: 0.0 for r in mn.reactions()}
    w: dict[str, float] = {
        m: concentrations.get(m, 0.0) for m in mn.metabolites(True, False)
    }

    x: dict[str, int | None] = state.copy()
    x.update({
        m: int(concentrations.get(m, 0.0) > METABOLITE_TOLERANCE)
        for m in mn.metabolites(True, False)
    })
    pending_events = {}
    if (bn is not None):
        desired_x: dict[str, int | None] = bn(
            {n: None for n in bn if n not in mn.metabolites(True, False)}
            | {n: None for n in mn.reactions()}
            | x
            | mutations
            | settings
        )
        pending_events = schedule_regulatory_transitions(
            mn,
            x,
            desired_x,
            pending_events,
            0.0,
        )

        x |= {n: None for n in bn if n in mn.reactions() and n not in state}

    bounds: dict[str, tuple[float, float]] = update_metabolic_bounds(mn, w)
    if bn is not None:
        bounds |= {
            n: (0.0, 0.0)
            for n in bn
            if n in mn.reactions() and x[n] is not None and x[n] == 0
        }
    
    opt, v = fba.solve(bounds, pfba=pfba)
    if opt is None or opt < 0:  # FIXME
        opt = 0.0
        v = {r: 0.0 for r in mn.reactions()}
    else:
        opt = opt if abs(opt) > lpeps else 0.0
        v = {
            r: vr if abs(vr) > lpeps else 0.0
            for r, vr in v.items()
        }

    thresholds = bn.thresholds if bn is not None else set()
    elapsed_time = estimate_next_event(
        mn,
        thresholds,
        obj,
        biomass,
        w,
        v,
        pending_events,
        0.0,
        time_tolerance,
    ) 

    return (
        v,
        w,
        x,
        biomass,
        elapsed_time,
        pending_events,
    )

# ------------------------------------------------------------------------------
# Time Controller
# ------------------------------------------------------------------------------
def estimate_metabolite_threshold_crossing_time(
    mn: MetabolicNetwork,
    obj: str,
    m: str,
    biomass: float,
    b: float,
    w: dict[str, float],
    v: dict[str, float],
    time_tolerance: float,
) -> float:
    if abs(w[m] - b) <= METABOLITE_TOLERANCE:
        return inf  # type: ignore  # déjà sur la borne

    r: str | None = mn.exchange(m)
    assert r is not None
    s_mr: float = mn.stoichiometry()[(m, r)]

    if abs(v[r]) <= FLUX_TOLERANCE or abs(v[obj]) <= FLUX_TOLERANCE:
        return inf  # type: ignore  # flux ou croissance nul -> pas de croisement

    direction = s_mr * v[r]  # signe de dW/dt (à un facteur biomass>0 près)

    if w[m] < b and direction <= 0:
        return inf  # type: ignore  # ne montera jamais au-dessus de b
    if w[m] > b and direction >= 0:
        return inf  # type: ignore  # ne descendra jamais sous b

    arg = 1 + ((b - w[m]) * v[obj]) / (s_mr * v[r] * biomass)
    if arg <= 0:
        return inf  # type: ignore  # asymptote : borne jamais atteinte

    dt = log(arg) / v[obj]

    if dt < -time_tolerance:
        return inf

    return max(0.0, dt)

def estimate_next_metabolic_event(
    mn: MetabolicNetwork,
    thresholds: set[tuple[str, float]],
    obj: str,
    biomass: float,
    w: dict[str, float],
    v: dict[str, float],
    time_tolerance: float,
) -> float:
    metabolites: set[str] = mn.metabolites(True, False)
    thresholds = thresholds.union((m, 0.0) for m in metabolites)
    return min(
        (
            estimate_metabolite_threshold_crossing_time(mn, obj, m, biomass, b, w, v, time_tolerance)
            for m, b in thresholds
            if m in metabolites
        ),
        default=inf,
    )

def estimate_next_regulatory_event(
    pending_events: PendingEvents,
    current_time: float,
) -> float:
    return min(
        (
            max(0.0, event_time - current_time)
            for events_fixed_key in pending_events.values()
            for _, event_time in events_fixed_key
        ),
        default=inf,
    )

def estimate_next_event(
    mn: MetabolicNetwork,
    thresholds: set[tuple[str, float]],
    obj: str,
    biomass: float,
    w: dict[str, float],
    v: dict[str, float],
    pending_events: PendingEvents,
    current_time: float,
    time_tolerance: float,
) -> float:

    metabolic_event_time = estimate_next_metabolic_event(
        mn,
        thresholds,
        obj,
        biomass,
        w,
        v,
        time_tolerance,
    )

    regulatory_event_time = estimate_next_regulatory_event(
        pending_events,
        current_time,
    )

    return min(metabolic_event_time, regulatory_event_time)
    # Retourne le temps écoulé (pas le temps absolu)

# ------------------------------------------------------------------------------
# Update Functions
# ------------------------------------------------------------------------------
# Plus de mention de w, je met à jour x manuellement au début et à la fin de chaque période
def update_regulatory_state(
    mn: MetabolicNetwork,
    bn: RegulatoryNetwork,
    w: dict[str, float],
    v: dict[str, float],
    x: dict[str, int | None],
    settings: dict[str, int | bool | float] = {},
    appearing_metabolites: set[str] | None = None,
) -> dict[str, int | None]:
    
    mext_state = {
        m: w.get(m, 0.0)
        for m in mn.metabolites(True, False)
    }
    # Les metabolites qui apparaissent à partir de current_time sont mise à une
    # valeur > 0 pour déclencher les événements [m > 0] à current_time.
    for m in appearing_metabolites or ():
        if m in mext_state:
            mext_state[m] = 2 * METABOLITE_TOLERANCE

    r_state = {
        r: v.get(r, 0)
        for r in mn.reactions()
    }

    return bn(x | mext_state | r_state | settings)

# update_biomass et update_kinetics importée depuis rfba.py 
# Elles sont réutilisées telles quelles car la fonction désirée :
# update_biomass(dt, biomass, growth) est égale à
# update_biomass(tau=dt, biomass, growth, k=1)
# On devra plus tard réimplémenter ces deux fonctions pour garder la cohérence.

def newly_appearing_metabolites(
    w: dict[str, float],
    next_w: dict[str, float],
) -> set[str]:
    return {
        m
        for m in w
        if w[m] <= METABOLITE_TOLERANCE
        and next_w[m] > METABOLITE_TOLERANCE
    }

def apply_due_regulatory_events(
    x: dict[str, int | None],
    pending_events: PendingEvents,
    current_time: float,
    time_tolerance: float,
) -> tuple[dict[str, int | None], PendingEvents]:
    x_: dict[str, int | None] = x.copy()
    pending_events_: PendingEvents = {}

    for key, events in pending_events.items():
        remaining_events = []

        for desired_state, event_time in events:
            if event_time <= current_time + time_tolerance:
                x_[key] = desired_state
            else:
                remaining_events.append((desired_state, event_time))

        if remaining_events:
            pending_events_[key] = remaining_events

    return x_, pending_events_

def update_metabolic_bounds(
    mn: MetabolicNetwork,
    w: dict[str, float],
) -> dict[str, tuple[float, float]]:
    updated_bounds: dict[str, tuple[float, float]] = {}

    for m in mn.metabolites(external=True, internal=False):
        r: str | None = mn.exchange(m)
        assert r is not None
        if w[m] < -METABOLITE_TOLERANCE:
            raise ValueError(
                f"Metabolite {m} has a negative concentration: {w[m]}"
            ) # À voir si on le garde si l'erreur n'est jamais levée.

        s_mr: float = mn.stoichiometry()[(m, r)]
        lb, ub = mn.bound(r)

        if w[m] <= METABOLITE_TOLERANCE:
            if s_mr < 0:
                # Positive flux consumes the metabolite.
                ub = min(ub, 0.0)
            else:
                # Negative flux consumes the metabolite.
                lb = max(lb, 0.0)

        if lb > ub:
            raise ValueError(
                f"Depleted metabolite '{m}' requires incompatible "
                f"bounds for exchange reaction '{r}': ({lb}, {ub}). "
                "Check the original reaction bounds."
            ) # À voir si on le garde si l'erreur n'est jamais levée.
        
        updated_bounds[r] = (lb, ub)
    return updated_bounds

# ==============================================================================
# Main Functions
# ==============================================================================
def advance_to_next_event(
    mn: MetabolicNetwork,
    bn: RegulatoryNetwork | None,
    fba: FluxBalanceAnalysis,
    obj: str,
    v: dict[str, float],
    w: dict[str, float],
    x: dict[str, int | None],
    biomass: float,
    current_time: float,
    elapsed_time: float,
    pending_events: PendingEvents,
    settings: dict[str, bool | int | float],  # noqa: B006,
    lpeps: float = ACCURACY,
    pfba: bool = True,
    time_tolerance: float = TIME_TOLERANCE,
) -> tuple[dict[str, float], dict[str, float], dict[str, int | None], float, float, PendingEvents]:
    next_time = current_time + elapsed_time # temps auquel l'event étudié arrive
    next_biomass: float = update_biomass(elapsed_time, biomass, v[obj], k=1)

    next_w: dict[str, float] = update_kinetics(
        mn,
        elapsed_time,
        biomass,
        v[obj],
        w,
        v,
        k=1,
    )
    for m in next_w:
        if abs(next_w[m]) <= METABOLITE_TOLERANCE:
            next_w[m] = 0.0
    
    bounds: dict[str, tuple[float, float]] = update_metabolic_bounds(mn, next_w)

    initial_x: dict[str, int | None] = x.copy()
    initial_pending_events: PendingEvents = pending_events.copy()

    updated_x, updated_pending_events = apply_due_regulatory_events(
        initial_x,
        initial_pending_events,
        current_time,
        time_tolerance
    )

    # Les apparitions de métabolites sont immédiatement ajoutées à `x` car elles sont
    # détectées dès le début de la période entre `current_time` et `next_time`
    appearing_metabolites = newly_appearing_metabolites(w, next_w)
    metabolite_overrides = {m: 1 for m in appearing_metabolites}
    updated_x.update(metabolite_overrides)

    if bn is not None:
        desired_updated_x = update_regulatory_state(
            mn,
            bn,
            w,
            v,
            updated_x,
            settings,
            appearing_metabolites,
        )
        updated_pending_events = schedule_regulatory_transitions(
            mn,
            updated_x,
            desired_updated_x,
            updated_pending_events,
            current_time,
        )

    next_x = updated_x.copy()
    for m in mn.metabolites(True, False):
        if (w[m] > METABOLITE_TOLERANCE
        and next_w[m] <= METABOLITE_TOLERANCE):
            next_w[m] = 0
            next_x[m] = 0

    # Apply regulatory events occurring at next_time.
    next_x, next_pending_events = apply_due_regulatory_events(
        next_x,
        updated_pending_events,
        next_time,
        time_tolerance
    )

    if bn is not None:
        bounds |= {
            n: (0.0, 0.0)
            for n in bn
            if n in mn.reactions() and next_x[n] is not None and next_x[n] == 0
        }
    
    opt, next_v = fba.solve(bounds, pfba=pfba)
    if opt is None or opt < 0:  # FIXME
        opt = 0.0
        next_v = {r: 0.0 for r in mn.reactions()}
    else:
        opt = opt if abs(opt) > lpeps else 0.0
        next_v = {
            r: vr if abs(vr) > lpeps else 0.0
            for r, vr in next_v.items()
        }

    if bn is not None:
        desired_next_x = update_regulatory_state(
            mn,
            bn,
            next_w,
            next_v,
            next_x,
            settings,
        )
        next_pending_events = schedule_regulatory_transitions(
            mn,
            next_x,
            desired_next_x,
            next_pending_events,
            next_time,
        )

    thresholds = bn.thresholds if bn is not None else set()
    next_elapsed_time = estimate_next_event(
        mn,
        thresholds,
        obj,
        next_biomass,
        next_w,
        next_v,
        next_pending_events,
        next_time,
        time_tolerance,
    )

    return (next_v, next_w, next_x, next_biomass, next_elapsed_time, next_pending_events)
    
def simulate_timed_rfba(
    sbml: str | MetabolicNetwork,
    obj: str,
    bnet: str | RegulatoryNetwork | None = None,
    sbmlqual: str | RegulatoryNetwork | None = None,
    concentrations: dict[str, float] = {},  # noqa: B006
    state: dict[str, int] = {},  # noqa: B006
    bounds: dict[str, tuple[float, float]] = {},  # noqa: B006
    mutations: dict[str, int] = {},  # noqa: B006
    settings: dict[str, bool | int | float] = {},  # noqa: B006
    biomass: float = BIOMASS,
    end_time: float = 1.0,
    lpsolver: str = DEFAULT_SOLVER,
    lpeps: float = ACCURACY,
    pfba: bool = True,
    time_tolerance: float = TIME_TOLERANCE
) -> pd.DataFrame:
    mn, bn = load_networks(sbml, bnet, sbmlqual)
    for r, (lb, ub) in bounds.items():
        if r in mn.reactions():
            mn.set_bound(r, lb, ub)

    fba: FluxBalanceAnalysis = mn.instantiate_fba(obj, lpsolver=lpsolver)

    bn = init_regulatory_network(mn, bn, mutations, settings)
    
    v, w, x, biomass, elapsed_time, pending_events = initialize_simulation(
        mn,
        bn,
        fba,
        obj,
        concentrations,
        state,
        mutations,
        settings,
        biomass,
        time_tolerance,
        lpeps,
        pfba,
    )

    simulation_states = [(v, w, x, biomass, elapsed_time, pending_events)]
    simulation_times = [0.0]
    current_time = 0.0
    while current_time < end_time - time_tolerance:
        v, w, x, biomass, elapsed_time, pending_events = simulation_states[-1]
        elapsed_time = min(
            elapsed_time,
            end_time - current_time,
        )

        next_simulation_state = advance_to_next_event(
            mn,
            bn,
            fba,
            obj,
            v,
            w,
            x,
            biomass,
            current_time,
            elapsed_time,
            pending_events,
            settings=settings,
            lpeps=lpeps,
            pfba=pfba,
            time_tolerance=time_tolerance,
        )

        if elapsed_time <= time_tolerance:
            raise RuntimeError(
                f"Simulation did not advance in time (current_time={current_time}) (elapsed_time={elapsed_time})."
            )

        current_time += elapsed_time

        simulation_states.append(next_simulation_state)
        simulation_times.append(current_time)

    # --------------------------------------------------------------------------
    # Post-processing
    # --------------------------------------------------------------------------
    met_cols: dict[str, str] = {
        m: f"{m} {TAG_METABOLITE}" for m in mn.metabolites(True, False)
    }
    react_cols: dict[str, str] = {r: f"{r} {TAG_REACTION}" for r in mn.reactions()}
    reg_cols: dict[str, str] = {}

    if bn is not None:
        reg_cols |= {
            n: f"{n} {TAG_REGULATION}" for n in bn if n not in mn.metabolites()
        }

    sim: list[dict[str, float | int | None]] = []

    for time, simulation_state in zip(simulation_times, simulation_states):
        v_0, w_0, x_0, biomass_0, _, _ = simulation_state

        state_i: dict[str, float | int | None] = (
            {
                "Time": time,
                "biomass": biomass_0,
            }
            | {met_cols[m]: w_0[m] for m in w_0}
            | {react_cols[r]: v_0[r] for r in v_0}
        )

        if bn is not None:
            state_i |= {
                reg_cols[n]: x_0[n]
                for n in x_0
                if n not in mn.metabolites()
            }

        sim.append(state_i)

    cols: list[str] = [
        "Time",
        *sorted(met_cols.values()),
        *sorted(react_cols.values()),
        *(sorted(reg_cols.values()) if bn is not None else []),
        "biomass",
    ]

    sim_df: pd.DataFrame = pd.DataFrame(sim, columns=cols)

    return sim_df