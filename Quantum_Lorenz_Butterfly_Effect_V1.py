# Quantum_Lorenz_Butterfly_Effect 



# =============================================================================
# Quantum_Lorenz_Butterfly_Effect_V1.py
# =============================================================================
#
# Quantum Lorenz Butterfly Effect V1
#
# Edward Lorenz
# Sensitive Dependence on Initial Conditions
# Twin Lorenz Trajectories
# Initial Separation 1e-5
# Fourth-Order Runge-Kutta Integration
# First Opposite-Wing Passage
# Coherent Quantum Trajectory Comparison
# Six Quantum Transition Operators
# Exact Seven-Vertex Path Distribution
# Exact Constrained Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re
import heapq

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7
N_TRANSITIONS = DRAW_SIZE - 1

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 150

DETAILS = False

EPS = 1.0e-14

TOTAL_QUBITS = 4
LOCAL_QUBITS = 3

LOCAL_DIM = 8
HILBERT_DIM = 16

NUMBER_INDICES = np.arange(
    N_NUMBERS,
    dtype=np.int64,
)


# =============================================================================
# LORENZ SYSTEM
# =============================================================================
#
# dx/dt = sigma * (y - x)
#
# dy/dt = x * (rho - z) - y
#
# dz/dt = x * y - beta * z
#
# =============================================================================

SIGMA = 10.0
RHO = 28.0
BETA = 8.0 / 3.0

INITIAL_SEPARATION = 1.0e-5

DT = 0.01

SNAPSHOT_STEPS = (
    1200,
    1600,
    2000,
    2400,
)

N_SNAPSHOTS = len(
    SNAPSHOT_STEPS
)

TOTAL_STEPS = max(
    SNAPSHOT_STEPS
)

MAX_INTERVAL = 24

STATE_BASE = MAX_INTERVAL + 2

INTEGRATION_BATCH = 4096

EVALUATION_BATCH = 96


# =============================================================================
# QUANTUM PARAMETERS
# =============================================================================

PHASE_STRENGTHS = (
    0.50,
    1.00,
    1.50,
)

INTERFERENCE_STRENGTHS = (
    0.010,
    0.025,
    0.050,
    0.100,
    0.200,
    0.400,
    0.800,
    1.200,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    phase_strength: float
    interference_strength: float


@dataclass
class TemporalState:

    codes: np.ndarray
    ages: np.ndarray
    last_seen: np.ndarray
    slow_memory: np.ndarray


@dataclass
class LorenzDynamics:

    first: np.ndarray
    second: np.ndarray
    divergence: np.ndarray
    passage: np.ndarray
    final_distance: np.ndarray


@dataclass
class LorenzHistory:

    inverse: np.ndarray
    order: np.ndarray
    dynamics: LorenzDynamics
    state_count: int


@dataclass
class QuantumModel:

    phases: np.ndarray
    operators: np.ndarray
    comparison_blocks: np.ndarray
    circuits: tuple
    transitions: int


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    next_order: np.ndarray
    next_scores: np.ndarray
    quantum_phases: np.ndarray
    next_passage: np.ndarray
    history: np.ndarray
    next_log_probability: float
    unconstrained_next: tuple


# =============================================================================
# NUMERICAL CHECKS
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(values, name):

    require(
        np.all(np.isfinite(values)),
        f"{name}: neispravne numericke vrednosti.",
    )


def check_unitary(matrix, name):

    require(
        matrix.ndim == 2
        and matrix.shape[0] == matrix.shape[1],
        f"{name}: neispravan oblik operatora.",
    )

    identity = np.eye(
        matrix.shape[0],
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T @ matrix
                - identity
            )
        )
    )

    require(
        np.isfinite(error)
        and error < 1.0e-9,
        f"{name}: greska unitarnosti {error}",
    )


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    line,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"pronadjeno {len(fields)} brojeva."
                )

            try:

                numbers = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan numericki zapis."
                ) from error

            if len(set(numbers)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(numbers))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljna istorija.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: neispravan oblik podataka.",
    )

    return draws


def encode_draws(draws):

    occupation = np.zeros(
        (len(draws), N_NUMBERS),
        dtype=np.int64,
    )

    occupation[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1

    require(
        np.all(
            occupation.sum(axis=1) == DRAW_SIZE
        ),
        "Neispravna reprezentacija kombinacija.",
    )

    return occupation


# =============================================================================
# TEMPORAL INITIAL CONDITIONS
# =============================================================================
#
# Za svaki broj postoje tri istorijske koordinate:
#
# A = trenutno čekanje od poslednjeg pojavljivanja
# B = poslednji završeni interval
# C = pretposlednji završeni interval
#
# Nepoznati završeni interval ima poseban kod.
#
# Na osnovu njih određuje se početna tačka Lorenzovog
# sistema.
#
# Sve istorijske tranzicije koriste se prilikom učenja
# kvantnih operatora.
#
# =============================================================================

def build_temporal_state(occupation):

    n = len(occupation)

    codes = np.zeros(
        (n, N_NUMBERS),
        dtype=np.int64,
    )

    ages = np.zeros_like(
        codes
    )

    last_seen_history = np.zeros_like(
        codes
    )

    slow_memory = np.zeros(
        (n, N_NUMBERS),
        dtype=np.float64,
    )

    last_seen = np.full(
        N_NUMBERS,
        -1,
        dtype=np.int64,
    )

    recent_gap = np.full(
        N_NUMBERS,
        MAX_INTERVAL + 1,
        dtype=np.int64,
    )

    previous_gap = np.full(
        N_NUMBERS,
        MAX_INTERVAL + 1,
        dtype=np.int64,
    )

    accumulated = np.zeros(
        N_NUMBERS,
        dtype=np.float64,
    )

    for t in range(n):

        selected = np.flatnonzero(
            occupation[t]
        )

        for number in selected:

            previous = int(
                last_seen[number]
            )

            if previous >= 0:

                interval = (
                    t - previous
                )

                previous_gap[number] = (
                    recent_gap[number]
                )

                recent_gap[number] = min(
                    interval,
                    MAX_INTERVAL,
                )

            last_seen[number] = t

        age = np.where(
            last_seen >= 0,
            t - last_seen,
            t + 1,
        )

        clipped_age = np.minimum(
            age,
            MAX_INTERVAL,
        )

        codes[t] = (
            clipped_age * STATE_BASE * STATE_BASE
            + recent_gap * STATE_BASE
            + previous_gap
        )

        ages[t] = age

        last_seen_history[t] = last_seen

        # Dodatna istorijska informacija služi samo za
        # razrešavanje jednakih Lorenzovih stanja.
        #
        # Ne predstavlja samostalni prediktivni skor.

        accumulated = (
            0.9375 * accumulated
            + occupation[t]
        )

        slow_memory[t] = accumulated

    return TemporalState(
        codes=codes,
        ages=ages,
        last_seen=last_seen_history,
        slow_memory=slow_memory,
    )


# =============================================================================
# INITIAL LORENZ COORDINATES
# =============================================================================

def decode_initial_conditions(codes):

    codes = np.asarray(
        codes,
        dtype=np.int64,
    )

    age = (
        codes // (STATE_BASE * STATE_BASE)
    ).astype(np.float64)

    recent = (
        (codes // STATE_BASE) % STATE_BASE
    ).astype(np.float64)

    previous = (
        codes % STATE_BASE
    ).astype(np.float64)

    # Ograničeno determinističko preslikavanje.
    #
    # Nijedna koordinata ne koristi buduće rezultate.

    x = (
        9.0
        * np.tanh(
            (6.0 - age) / 5.0
        )
        + 1.25
        * np.sin(
            0.31 * recent
        )
    )

    y = (
        11.0
        * np.tanh(
            (recent - previous) / 6.0
        )
        + 2.0
        * np.cos(
            0.23 * age
        )
    )

    z = (
        23.0
        + 7.0
        * np.tanh(
            (age + recent - 10.0) / 9.0
        )
        + 1.5
        * np.sin(
            0.19 * previous
        )
    )

    return np.column_stack(
        (x, y, z)
    ).astype(np.float64)


# =============================================================================
# LORENZ DIFFERENTIAL EQUATIONS
# =============================================================================

def lorenz_derivative(state):

    x = state[:, 0]
    y = state[:, 1]
    z = state[:, 2]

    derivative = np.empty_like(
        state
    )

    derivative[:, 0] = (
        SIGMA * (y - x)
    )

    derivative[:, 1] = (
        x * (RHO - z) - y
    )

    derivative[:, 2] = (
        x * y - BETA * z
    )

    return derivative


# =============================================================================
# FOURTH-ORDER RUNGE-KUTTA
# =============================================================================

def rk4_step(state, dt):

    k1 = lorenz_derivative(
        state
    )

    k2 = lorenz_derivative(
        state + 0.5 * dt * k1
    )

    k3 = lorenz_derivative(
        state + 0.5 * dt * k2
    )

    k4 = lorenz_derivative(
        state + dt * k3
    )

    return (
        state
        + (dt / 6.0)
        * (
            k1
            + 2.0 * k2
            + 2.0 * k3
            + k4
        )
    )


# =============================================================================
# TWIN TRAJECTORIES
# =============================================================================
#
# A(0) = (x, y, z)
#
# B(0) = (x + 10^-5, y, z)
#
# Prati se:
#
# 1. Euklidsko rastojanje.
# 2. Logaritamska divergencija.
# 3. Prvi prelazak na suprotna krila.
# 4. Četiri vremenska preseka obe putanje.
#
# =============================================================================

def simulate_lorenz_batch(initial):

    size = len(initial)

    state = np.empty(
        (2 * size, 3),
        dtype=np.float64,
    )

    state[:size] = initial

    state[size:] = initial

    state[size:, 0] += (
        INITIAL_SEPARATION
    )

    first = np.empty(
        (
            size,
            N_SNAPSHOTS,
            3,
        ),
        dtype=np.float64,
    )

    second = np.empty_like(
        first
    )

    divergence = np.empty(
        (
            size,
            N_SNAPSHOTS,
        ),
        dtype=np.float64,
    )

    passage = np.full(
        size,
        TOTAL_STEPS + 1,
        dtype=np.int64,
    )

    snapshot_map = {
        step: index
        for index, step
        in enumerate(SNAPSHOT_STEPS)
    }

    for step in range(
        1,
        TOTAL_STEPS + 1,
    ):

        state = rk4_step(
            state,
            DT,
        )

        first_x = state[
            :size,
            0,
        ]

        second_x = state[
            size:,
            0,
        ]

        # Suprotna krila sa minimalnim razdvajanjem.
        # Time se izbegava registrovanje skoro identičnih
        # prolazaka neposredno oko x = 0.

        opposite = (
            (first_x * second_x < 0.0)
            & (
                np.abs(
                    first_x - second_x
                ) >= 1.0
            )
        )

        newly_separated = (
            opposite
            & (passage > TOTAL_STEPS)
        )

        passage[
            newly_separated
        ] = step

        if step in snapshot_map:

            index = snapshot_map[
                step
            ]

            a = state[:size]

            b = state[size:]

            distance = np.linalg.norm(
                a - b,
                axis=1,
            )

            first[
                :,
                index,
            ] = a

            second[
                :,
                index,
            ] = b

            divergence[
                :,
                index,
            ] = np.log1p(
                distance
                / INITIAL_SEPARATION
            )

            check_finite(
                state,
                "Lorenz RK4 integration",
            )

    final_distance = np.linalg.norm(
        first[:, -1]
        - second[:, -1],
        axis=1,
    )

    check_finite(
        final_distance,
        "Lorenz final distance",
    )

    return LorenzDynamics(
        first=first,
        second=second,
        divergence=divergence,
        passage=passage,
        final_distance=final_distance,
    )


# =============================================================================
# CACHE OF UNIQUE INITIAL STATES
# =============================================================================
#
# Jednaka istorijska stanja imaju jednaku determinističku
# Lorenzovu evoluciju.
#
# Simulacija se zato izvršava jednom po jedinstvenom stanju.
#
# =============================================================================

def simulate_unique_states(unique_codes):

    size = len(unique_codes)

    first = np.empty(
        (
            size,
            N_SNAPSHOTS,
            3,
        ),
        dtype=np.float64,
    )

    second = np.empty_like(
        first
    )

    divergence = np.empty(
        (
            size,
            N_SNAPSHOTS,
        ),
        dtype=np.float64,
    )

    passage = np.empty(
        size,
        dtype=np.int64,
    )

    final_distance = np.empty(
        size,
        dtype=np.float64,
    )

    for start in range(
        0,
        size,
        INTEGRATION_BATCH,
    ):

        end = min(
            start + INTEGRATION_BATCH,
            size,
        )

        initial = decode_initial_conditions(
            unique_codes[start:end]
        )

        dynamics = simulate_lorenz_batch(
            initial
        )

        first[start:end] = dynamics.first

        second[start:end] = dynamics.second

        divergence[start:end] = dynamics.divergence

        passage[start:end] = dynamics.passage

        final_distance[start:end] = (
            dynamics.final_distance
        )

    return LorenzDynamics(
        first=first,
        second=second,
        divergence=divergence,
        passage=passage,
        final_distance=final_distance,
    )


def build_lorenz_history(temporal):

    unique_codes, inverse = np.unique(
        temporal.codes.reshape(-1),
        return_inverse=True,
    )

    inverse = inverse.reshape(
        temporal.codes.shape
    )

    dynamics = simulate_unique_states(
        unique_codes
    )

    passage = dynamics.passage[
        inverse
    ]

    distance = dynamics.final_distance[
        inverse
    ]

    n = len(inverse)

    order = np.empty(
        (
            n,
            N_NUMBERS,
        ),
        dtype=np.int64,
    )

    for t in range(n):

        # Prvo se posmatra vreme prvog razdvajanja.
        # Zatim završna udaljenost putanja.
        # Istorijski podaci razrešavaju jednaka stanja.

        order[t] = np.lexsort(
            (
                NUMBER_INDICES,
                temporal.slow_memory[t],
                temporal.ages[t],
                -distance[t],
                passage[t],
            )
        )

    require(
        np.all(
            np.sort(order, axis=1)
            == NUMBER_INDICES[None, :]
        ),
        "Neispravan Lorenzov redosled.",
    )

    return LorenzHistory(
        inverse=inverse,
        order=order,
        dynamics=dynamics,
        state_count=len(unique_codes),
    )


# =============================================================================
# QUANTUM LORENZ TRAJECTORY ENCODING
# =============================================================================
#
# Lokalni registar:
#
# q0 = prva ili druga Lorenzova putanja
# q1, q2 = četiri vremenska preseka
#
# Relativne faze zavise od:
#
# - položaja na atraktoru
# - vertikalne koordinate
# - divergencije putanja
# - vremena prelaska na suprotna krila
#
# =============================================================================

def encode_lorenz_amplitudes(
    dynamics,
    phase_strength,
):

    first = dynamics.first

    second = dynamics.second

    divergence = dynamics.divergence

    first_angle = np.arctan2(
        first[:, :, 1],
        first[:, :, 0],
    )

    second_angle = np.arctan2(
        second[:, :, 1],
        second[:, :, 0],
    )

    first_vertical = np.arctan(
        (
            first[:, :, 2] - 24.0
        ) / 10.0
    )

    second_vertical = np.arctan(
        (
            second[:, :, 2] - 24.0
        ) / 10.0
    )

    divergence_angle = np.arctan(
        divergence / 10.0
    )

    passage_ratio = (
        dynamics.passage.astype(np.float64)
        / (TOTAL_STEPS + 1.0)
    )

    passage_angle = (
        math.pi
        * passage_ratio[:, None]
    )

    first_phase = (
        phase_strength
        * (
            first_angle
            + 0.5 * first_vertical
            + 0.5 * divergence_angle
        )
    )

    second_phase = (
        phase_strength
        * (
            second_angle
            + 0.5 * second_vertical
            - 0.5 * divergence_angle
            + passage_angle
        )
    )

    # Modul amplitude zavisi od stvarne divergencije.

    magnitude = np.sqrt(
        1.0 + divergence
    )

    amplitudes = np.empty(
        (
            len(first),
            LOCAL_DIM,
        ),
        dtype=np.complex128,
    )

    amplitudes[:, 0::2] = (
        magnitude
        * np.exp(
            1j * first_phase
        )
    )

    amplitudes[:, 1::2] = (
        magnitude
        * np.exp(
            1j * second_phase
        )
    )

    norms = np.linalg.norm(
        amplitudes,
        axis=1,
        keepdims=True,
    )

    require(
        np.all(norms > EPS),
        "Nulta norma Lorenzovog kvantnog stanja.",
    )

    amplitudes /= norms

    check_finite(
        amplitudes,
        "Lorenz quantum amplitudes",
    )

    require(
        np.allclose(
            np.sum(
                np.abs(amplitudes) ** 2,
                axis=1,
            ),
            1.0,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Lorenzove amplitude nisu normalizovane.",
    )

    return amplitudes


# =============================================================================
# QISKIT DIFFERENCE CHANNEL
# =============================================================================
#
# H na registru putanje omogućava izdvajanje:
#
# (A + B) / sqrt(2)
# (A - B) / sqrt(2)
#
# Drugi kanal direktno sadrži razliku između putanja.
#
# =============================================================================

def difference_channel(amplitudes):

    circuit = QuantumCircuit(
        LOCAL_QUBITS
    )

    circuit.h(0)

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    check_unitary(
        operator,
        "Lorenz difference channel",
    )

    evolved = (
        amplitudes @ operator.T
    )

    return evolved[
        :,
        1::2,
    ].copy()


# =============================================================================
# COMBINATORIAL TRANSITION EXPOSURE
# =============================================================================
#
# Za dve uređene pozicije i < j:
#
# broj sedmorki u kojima su one susedni članovi
# na mestima r i r+1 jednak je:
#
# C(i,r) * C(38-j,5-r)
#
# Ova mera uklanja različitu kombinatornu dostupnost
# pojedinih prelaza u Lorenzovom redosledu.
#
# =============================================================================

def safe_comb(n, k):

    if n < 0 or k < 0 or k > n:
        return 0

    return math.comb(
        n,
        k,
    )


def transition_exposure(
    size=N_NUMBERS,
    required=DRAW_SIZE,
):

    exposure = np.zeros(
        (
            required - 1,
            size,
            size,
        ),
        dtype=np.float64,
    )

    denominator = float(
        math.comb(
            size,
            required,
        )
    )

    for rank in range(required - 1):

        for i in range(size):

            left = safe_comb(
                i,
                rank,
            )

            if left == 0:
                continue

            for j in range(
                i + 1,
                size,
            ):

                right = safe_comb(
                    size - 1 - j,
                    required - 2 - rank,
                )

                if right == 0:
                    continue

                exposure[
                    rank,
                    i,
                    j,
                ] = (
                    left * right
                    / denominator
                )

    require(
        np.allclose(
            exposure.sum(axis=(1, 2)),
            1.0,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Neispravna kombinatorna izlozenost.",
    )

    return exposure


# =============================================================================
# ORDERED HISTORICAL TARGETS
# =============================================================================

def ordered_target_positions(
    occupation,
    order,
    start,
    end,
):

    ordered_targets = np.take_along_axis(
        occupation[start:end],
        order[start - 1:end - 1],
        axis=1,
    )

    require(
        np.all(
            ordered_targets.sum(axis=1) == DRAW_SIZE
        ),
        "Ciljna kombinacija nema sedam clanova.",
    )

    positions = np.nonzero(
        ordered_targets
    )[1].reshape(
        end - start,
        DRAW_SIZE,
    )

    return positions


# =============================================================================
# QUANTUM PHASE LEARNING
# =============================================================================
#
# Svaka sedmorka ima šest usmerenih prelaza.
#
# Za svaki prelaz uči se kompleksni fazni odnos između
# kanala razdvajanja susednih Lorenzovih putanja.
#
# Oduzima se kombinatorno očekivani odnos koji potiče
# iz raspoloživih kandidata.
#
# Nema klasičnog regresora niti matrice 7 x 39.
#
# =============================================================================

def learn_transition_phases(
    lorenz_history,
    occupation,
    amplitudes,
    history_end,
    exposure,
):

    require(
        2 <= history_end <= len(occupation),
        "Neispravna granica ucenja.",
    )

    differences = difference_channel(
        amplitudes
    )

    targets = ordered_target_positions(
        occupation,
        lorenz_history.order,
        1,
        history_end,
    )

    state_indices = np.take_along_axis(
        lorenz_history.inverse[
            :history_end - 1
        ],
        lorenz_history.order[
            :history_end - 1
        ],
        axis=1,
    )

    channels = differences[
        state_indices
    ]

    n = len(channels)

    require(
        n == history_end - 1,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    rows = np.arange(
        n
    )[:, None]

    selected = channels[
        rows,
        targets,
    ]

    # Kompleksne korelacije stvarnih susednih članova.

    observed = np.mean(
        np.conjugate(
            selected[:, :-1, :]
        )
        * selected[:, 1:, :],
        axis=0,
    )

    expected = np.zeros(
        (
            N_TRANSITIONS,
            N_SNAPSHOTS,
        ),
        dtype=np.complex128,
    )

    for snapshot in range(N_SNAPSHOTS):

        current = channels[
            :,
            :,
            snapshot,
        ]

        gram = (
            current.conj().T @ current
        ) / n

        expected[
            :,
            snapshot,
        ] = np.einsum(
            "rij,ij->r",
            exposure,
            gram,
            optimize=True,
        )

    difference = (
        observed - expected
    )

    check_finite(
        difference,
        "Learned Lorenz coherences",
    )

    # Za kompleksni odnos z bira se faza phi kojom
    # se maksimizuje Re(exp(i*phi)*z).

    phases = -np.angle(
        difference
    )

    phases[
        np.abs(difference) < EPS
    ] = 0.0

    return phases


# =============================================================================
# QISKIT FOUR-QUBIT COMPARISON CIRCUIT
# =============================================================================
#
# q0     : Lorenzova putanja A ili B
# q1,q2  : četiri vremenska preseka
# q3     : prvi ili drugi kandidat prelaza
#
# Početno stanje:
#
# (|0>|psi_i> + |1>|psi_j>) / sqrt(2)
#
# H(q0) izdvaja divergenciju Lorenzovih putanja.
#
# Naučene faze se primenjuju na kanal razdvajanja
# drugog kandidata.
#
# H(q3) stvara interferenciju između kandidata.
#
# =============================================================================

def build_comparison_circuit(phases):

    require(
        len(phases) == N_SNAPSHOTS,
        "Pogresan broj naucenih faza.",
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    circuit.h(0)

    diagonal = np.ones(
        HILBERT_DIM,
        dtype=np.complex128,
    )

    for snapshot in range(N_SNAPSHOTS):

        index = (
            LOCAL_DIM
            + 2 * snapshot
            + 1
        )

        diagonal[index] = np.exp(
            1j * phases[snapshot]
        )

    circuit.append(
        UnitaryGate(
            np.diag(diagonal),
            label="LorenzPhase",
        ),
        [0, 1, 2, 3],
    )

    circuit.h(3)

    return circuit


def measurement_observable():

    diagonal = np.zeros(
        HILBERT_DIM,
        dtype=np.float64,
    )

    for index in range(HILBERT_DIM):

        trajectory_difference = (
            index & 1
        )

        candidate = (
            (index >> 3) & 1
        )

        if trajectory_difference:

            diagonal[index] = (
                1.0
                if candidate == 0
                else -1.0
            )

    return np.diag(
        diagonal
    ).astype(np.complex128)


def compile_quantum_model(
    phases,
    transitions,
):

    observable = measurement_observable()

    operators = np.empty(
        (
            N_TRANSITIONS,
            HILBERT_DIM,
            HILBERT_DIM,
        ),
        dtype=np.complex128,
    )

    comparison_blocks = np.empty(
        (
            N_TRANSITIONS,
            LOCAL_DIM,
            LOCAL_DIM,
        ),
        dtype=np.complex128,
    )

    circuits = []

    for rank in range(N_TRANSITIONS):

        circuit = build_comparison_circuit(
            phases[rank]
        )

        unitary = np.asarray(
            Operator(circuit).data,
            dtype=np.complex128,
        )

        check_unitary(
            unitary,
            f"Lorenz quantum transition {rank}",
        )

        # Qiskit operator prediktivnog merenja.
        #
        # M = U† O U

        measured = (
            unitary.conj().T
            @ observable
            @ unitary
        )

        require(
            np.allclose(
                measured,
                measured.conj().T,
                atol=1.0e-10,
                rtol=1.0e-10,
            ),
            "Prediktivni operator nije hermitski.",
        )

        require(
            np.max(
                np.abs(
                    measured[
                        :LOCAL_DIM,
                        :LOCAL_DIM,
                    ]
                )
            ) < 1.0e-9,
            "Neispravan prvi dijagonalni blok.",
        )

        require(
            np.max(
                np.abs(
                    measured[
                        LOCAL_DIM:,
                        LOCAL_DIM:,
                    ]
                )
            ) < 1.0e-9,
            "Neispravan drugi dijagonalni blok.",
        )

        operators[rank] = measured

        comparison_blocks[rank] = measured[
            :LOCAL_DIM,
            LOCAL_DIM:,
        ]

        circuits.append(
            circuit
        )

    return QuantumModel(
        phases=phases.copy(),
        operators=operators,
        comparison_blocks=comparison_blocks,
        circuits=tuple(circuits),
        transitions=transitions,
    )


def fit_quantum_model(
    lorenz_history,
    occupation,
    amplitudes,
    history_end,
    exposure,
):

    phases = learn_transition_phases(
        lorenz_history,
        occupation,
        amplitudes,
        history_end,
        exposure,
    )

    return compile_quantum_model(
        phases,
        history_end - 1,
    )


# =============================================================================
# DIRECT QISKIT TRANSITION PREDICTION
# =============================================================================

def direct_quantum_transition(
    first,
    second,
    circuit,
):

    initial = np.concatenate(
        (
            first,
            second,
        )
    ) / math.sqrt(2.0)

    require(
        abs(
            float(
                np.vdot(
                    initial,
                    initial,
                ).real
            ) - 1.0
        ) < 1.0e-9,
        "Neispravna pocetna superpozicija.",
    )

    state = Statevector(
        initial
    ).evolve(
        circuit
    )

    probabilities = np.abs(
        state.data
    ) ** 2

    require(
        abs(
            float(probabilities.sum()) - 1.0
        ) < 1.0e-9,
        "Qiskit tranzicija nije normalizovana.",
    )

    constructive = float(
        probabilities[
            1:LOCAL_DIM:2
        ].sum()
    )

    destructive = float(
        probabilities[
            LOCAL_DIM + 1:
            HILBERT_DIM:
            2
        ].sum()
    )

    return (
        constructive - destructive
    )


# =============================================================================
# VECTORIZED QUANTUM EXPECTATION VALUES
# =============================================================================
#
# Za prediktivni Qiskit operator M sa vandijagonalnim
# blokom B:
#
# <Psi_ij|M|Psi_ij> = Re(<psi_i|B|psi_j>)
#
# Izraz omogućava obradu svih 741 parova po uzorku
# bez zasebne simulacije identičnog Qiskit kola.
#
# =============================================================================

def quantum_transition_scores(
    ordered_amplitudes,
    model,
):

    batch, size, dimension = (
        ordered_amplitudes.shape
    )

    require(
        dimension == LOCAL_DIM,
        "Neispravna dimenzija lokalnog stanja.",
    )

    result = np.empty(
        (
            batch,
            N_TRANSITIONS,
            size,
            size,
        ),
        dtype=np.float64,
    )

    conjugated = np.conjugate(
        ordered_amplitudes
    )

    transposed = np.swapaxes(
        ordered_amplitudes,
        1,
        2,
    )

    for rank in range(N_TRANSITIONS):

        block = model.comparison_blocks[
            rank
        ]

        left = (
            conjugated @ block
        )

        scores = (
            left @ transposed
        ).real

        result[
            :,
            rank,
        ] = scores

    check_finite(
        result,
        "Quantum Lorenz transition scores",
    )

    require(
        float(
            np.max(
                np.abs(result)
            )
        ) <= 1.0 + 1.0e-8,
        "Kvantno ocekivanje je izvan opsega.",
    )

    return result


# =============================================================================
# ORDERED QUANTUM AMPLITUDES
# =============================================================================

def ordered_amplitudes_batch(
    history,
    amplitudes,
    start,
    end,
):

    indices = np.take_along_axis(
        history.inverse[
            start:end
        ],
        history.order[
            start:end
        ],
        axis=1,
    )

    return amplitudes[
        indices
    ]


# =============================================================================
# EXACT SEVEN-VERTEX PATH DISTRIBUTION
# =============================================================================
#
# Svaka kombinacija ima jedinstven redosled:
#
# i1 < i2 < ... < i7
#
# prema vremenu Lorenzovog razdvajanja.
#
# Masa kombinacije:
#
# exp(lambda * sum_r Q_r(i_r, i_(r+1)))
#
# Q_r predstavlja očekivanje odgovarajućeg
# Qiskit operatora prelaza.
#
# Svaka sedmorka se računa tačno jednom.
#
# =============================================================================

def quantum_path_weights(
    scores,
    strength,
):

    weights = np.exp(
        strength * scores
    )

    size = scores.shape[-1]

    upper = np.triu(
        np.ones(
            (size, size),
            dtype=np.float64,
        ),
        k=1,
    )

    weights *= upper

    check_finite(
        weights,
        "Quantum path weights",
    )

    return weights


def exact_partition_batch(weights):

    require(
        weights.ndim == 4,
        "Neispravan oblik particionih tranzicija.",
    )

    batch, transitions, size, size2 = (
        weights.shape
    )

    require(
        size == size2,
        "Nekvadratna tranziciona matrica.",
    )

    require(
        size >= transitions + 1,
        "Premalo kandidata za zadatu putanju.",
    )

    # Svaka početna pozicija predstavlja putanju
    # sa jednim izabranim brojem.

    dp = np.ones(
        (batch, size),
        dtype=np.float64,
    )

    for rank in range(transitions):

        dp = np.einsum(
            "bi,bij->bj",
            dp,
            weights[:, rank],
            optimize=True,
        )

    partition = dp.sum(
        axis=1
    )

    require(
        np.all(partition > 0.0),
        "Nulta particija Lorenzove putanje.",
    )

    check_finite(
        partition,
        "Lorenz exact partition",
    )

    return partition


# =============================================================================
# INDEPENDENT BACKWARD NORMALIZATION
# =============================================================================

def independent_partition(
    scores,
    strength,
):

    transitions, size, size2 = (
        scores.shape
    )

    require(
        size == size2,
        "Neispravan oblik nezavisne particije.",
    )

    continuation = np.ones(
        size,
        dtype=np.float64,
    )

    for rank in range(
        transitions - 1,
        -1,
        -1,
    ):

        previous = np.zeros(
            size,
            dtype=np.float64,
        )

        for i in range(size):

            total = 0.0

            for j in range(
                i + 1,
                size,
            ):

                total += (
                    math.exp(
                        strength
                        * scores[
                            rank,
                            i,
                            j,
                        ]
                    )
                    * continuation[j]
                )

            previous[i] = total

        continuation = previous

    return float(
        continuation.sum()
    )


# =============================================================================
# NEGATIVE LOG LIKELIHOOD
# =============================================================================

def evaluate_strengths(
    lorenz_history,
    occupation,
    amplitudes,
    model,
    target_start,
    target_end,
    strengths,
):

    require(
        1 <= target_start < target_end <= len(occupation),
        "Neispravne granice evaluacije.",
    )

    strengths = tuple(
        strengths
    )

    totals = {
        strength: 0.0
        for strength in strengths
    }

    target_positions = ordered_target_positions(
        occupation,
        lorenz_history.order,
        target_start,
        target_end,
    )

    count = (
        target_end - target_start
    )

    for offset in range(
        0,
        count,
        EVALUATION_BATCH,
    ):

        stop = min(
            offset + EVALUATION_BATCH,
            count,
        )

        start_index = (
            target_start - 1 + offset
        )

        end_index = (
            target_start - 1 + stop
        )

        ordered = ordered_amplitudes_batch(
            lorenz_history,
            amplitudes,
            start_index,
            end_index,
        )

        scores = quantum_transition_scores(
            ordered,
            model,
        )

        positions = target_positions[
            offset:stop
        ]

        batch = len(positions)

        target_scores = np.zeros(
            batch,
            dtype=np.float64,
        )

        rows = np.arange(
            batch
        )

        for rank in range(N_TRANSITIONS):

            target_scores += scores[
                rows,
                rank,
                positions[:, rank],
                positions[:, rank + 1],
            ]

        for strength in strengths:

            weights = quantum_path_weights(
                scores,
                strength,
            )

            partition = exact_partition_batch(
                weights
            )

            log_probability = (
                strength * target_scores
                - np.log(partition)
            )

            require(
                np.all(
                    np.isfinite(log_probability)
                ),
                "Neispravna log-verovatnoca.",
            )

            require(
                np.all(
                    log_probability <= 1.0e-8
                ),
                "Verovatnoca kombinacije je veca od jedan.",
            )

            totals[strength] -= float(
                log_probability.sum()
            )

    return {
        strength: float(
            totals[strength] / count
        )
        for strength in strengths
    }


# =============================================================================
# CHRONOLOGICAL VALIDATION
# =============================================================================

def select_parameters(
    lorenz_history,
    occupation,
    train_end,
    validation_end,
    exposure,
):

    best_nll = float("inf")
    best_parameters = None

    for phase_strength in PHASE_STRENGTHS:

        amplitudes = encode_lorenz_amplitudes(
            lorenz_history.dynamics,
            phase_strength,
        )

        model = fit_quantum_model(
            lorenz_history,
            occupation,
            amplitudes,
            train_end,
            exposure,
        )

        results = evaluate_strengths(
            lorenz_history,
            occupation,
            amplitudes,
            model,
            train_end,
            validation_end,
            INTERFERENCE_STRENGTHS,
        )

        for strength, nll in results.items():

            if nll < best_nll:

                best_nll = nll

                best_parameters = Parameters(
                    phase_strength=phase_strength,
                    interference_strength=strength,
                )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravan model.",
    )

    return (
        best_parameters,
        best_nll,
    )


# =============================================================================
# MAXIMUM SUFFIX VALUES
# =============================================================================
#
# Suffix[rank,i] predstavlja najbolju preostalu
# log-masu kada se putanja nalazi u poziciji i.
#
# Vrednosti se računaju od poslednjeg prelaza
# prema početku.
#
# =============================================================================

def maximum_suffix(log_edges):

    transitions, size, size2 = (
        log_edges.shape
    )

    require(
        size == size2,
        "Neispravna matrica putanja.",
    )

    suffix = np.full(
        (
            transitions + 1,
            size,
        ),
        -np.inf,
        dtype=np.float64,
    )

    suffix[
        transitions,
        :,
    ] = 0.0

    for rank in range(
        transitions - 1,
        -1,
        -1,
    ):

        for i in range(
            size - 1
        ):

            candidates = (
                log_edges[
                    rank,
                    i,
                    i + 1:,
                ]
                + suffix[
                    rank + 1,
                    i + 1:,
                ]
            )

            suffix[
                rank,
                i,
            ] = float(
                np.max(candidates)
            )

    return suffix


# =============================================================================
# INDEPENDENT FORWARD MAP
# =============================================================================

def forward_unconstrained_map(log_edges):

    transitions, size, size2 = (
        log_edges.shape
    )

    dp = np.zeros(
        size,
        dtype=np.float64,
    )

    parents = np.full(
        (
            transitions,
            size,
        ),
        -1,
        dtype=np.int64,
    )

    for rank in range(transitions):

        updated = np.full(
            size,
            -np.inf,
            dtype=np.float64,
        )

        for j in range(
            1,
            size,
        ):

            candidates = (
                dp[:j]
                + log_edges[
                    rank,
                    :j,
                    j,
                ]
            )

            i = int(
                np.argmax(candidates)
            )

            if np.isfinite(
                candidates[i]
            ):

                updated[j] = float(
                    candidates[i]
                )

                parents[
                    rank,
                    j,
                ] = i

        dp = updated

    last = int(
        np.argmax(dp)
    )

    score = float(
        dp[last]
    )

    require(
        np.isfinite(score),
        "Neograniceni MAP nije pronadjen.",
    )

    indices = [
        last
    ]

    for rank in range(
        transitions - 1,
        -1,
        -1,
    ):

        last = int(
            parents[
                rank,
                last,
            ]
        )

        require(
            last >= 0,
            "Neispravna rekonstrukcija putanje.",
        )

        indices.append(
            last
        )

    indices.reverse()

    return (
        tuple(indices),
        score,
    )


# =============================================================================
# CONSECUTIVE NUMBERS
# =============================================================================

def has_forbidden_run(
    numbers,
    max_run=MAX_CONSECUTIVE,
):

    if len(numbers) <= max_run:
        return False

    ordered = sorted(
        numbers
    )

    current = 1

    for previous, following in zip(
        ordered,
        ordered[1:],
    ):

        if following == previous + 1:

            current += 1

            if current > max_run:
                return True

        else:

            current = 1

    return False


# =============================================================================
# EXACT GLOBAL MAP WITH ADMISSIBLE SUFFIX BOUNDS
# =============================================================================
#
# Prioritetni red čuva delimične putanje prema najvećoj
# mogućoj završnoj log-masi.
#
# Granica se dobija iz egzaktnog neograničenog suffix DP.
#
# Kada delimična kombinacija već sadrži pet uzastopnih
# brojeva, nijedno njeno proširenje ne može biti dozvoljeno.
#
# Prva završena putanja skinuta sa prioritetnog reda
# predstavlja globalni maksimum dozvoljenog prostora.
#
# =============================================================================

def exact_global_map(
    scores,
    order,
    strength,
    max_run=MAX_CONSECUTIVE,
):

    transitions, size, size2 = (
        scores.shape
    )

    required = transitions + 1

    require(
        size == size2
        and len(order) == size,
        "Neispravan oblik globalnog MAP problema.",
    )

    log_edges = (
        strength * scores
    )

    suffix = maximum_suffix(
        log_edges
    )

    free_indices, free_score = (
        forward_unconstrained_map(
            log_edges
        )
    )

    backward_score = float(
        np.max(
            suffix[0]
        )
    )

    require(
        math.isclose(
            free_score,
            backward_score,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Forward i backward MAP se ne slazu.",
    )

    free_numbers = tuple(
        sorted(
            int(order[index]) + 1
            for index in free_indices
        )
    )

    if not has_forbidden_run(
        free_numbers,
        max_run,
    ):

        return (
            free_numbers,
            free_score,
            free_numbers,
            free_score,
        )

    queue = []

    for first in range(
        size - required + 1
    ):

        bound = float(
            suffix[
                0,
                first,
            ]
        )

        if not np.isfinite(bound):
            continue

        number = int(
            order[first]
        ) + 1

        heapq.heappush(
            queue,
            (
                -bound,
                -1,
                (first,),
                (number,),
                0.0,
            ),
        )

    while queue:

        (
            negative_bound,
            negative_length,
            indices,
            numbers,
            score,
        ) = heapq.heappop(
            queue
        )

        length = len(
            indices
        )

        if length == required:

            return (
                tuple(sorted(numbers)),
                float(score),
                free_numbers,
                free_score,
            )

        current = indices[-1]

        rank = length - 1

        remaining = (
            required - length - 1
        )

        upper = (
            size - remaining
        )

        for following in range(
            current + 1,
            upper,
        ):

            number = int(
                order[following]
            ) + 1

            new_numbers = (
                numbers + (number,)
            )

            if has_forbidden_run(
                new_numbers,
                max_run,
            ):
                continue

            new_score = float(
                score
                + log_edges[
                    rank,
                    current,
                    following,
                ]
            )

            continuation = float(
                suffix[
                    rank + 1,
                    following,
                ]
            )

            if not np.isfinite(
                continuation
            ):
                continue

            bound = (
                new_score + continuation
            )

            heapq.heappush(
                queue,
                (
                    -bound,
                    -(length + 1),
                    indices + (following,),
                    new_numbers,
                    new_score,
                ),
            )

    raise RuntimeError(
        "Ne postoji dozvoljena Lorenzova MAP putanja."
    )


# =============================================================================
# DIRECT PATH SCORE
# =============================================================================

def positions_of_numbers(
    numbers,
    order,
):

    inverse = np.empty(
        len(order),
        dtype=np.int64,
    )

    inverse[order] = np.arange(
        len(order),
        dtype=np.int64,
    )

    positions = sorted(
        int(
            inverse[number - 1]
        )
        for number in numbers
    )

    return tuple(
        positions
    )


def direct_path_score(
    numbers,
    order,
    scores,
    strength,
):

    positions = positions_of_numbers(
        numbers,
        order,
    )

    score = 0.0

    for rank in range(
        len(positions) - 1
    ):

        score += (
            strength
            * scores[
                rank,
                positions[rank],
                positions[rank + 1],
            ]
        )

    return float(score)


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    lorenz_history,
    amplitudes,
    model,
    parameters,
):

    ordered = ordered_amplitudes_batch(
        lorenz_history,
        amplitudes,
        len(lorenz_history.order) - 1,
        len(lorenz_history.order),
    )

    order = lorenz_history.order[
        -1
    ].copy()

    # Direktna Qiskit simulacija svih potrebnih
    # prelaza za završnu NEXT raspodelu.

    scores = np.zeros(
        (
            N_TRANSITIONS,
            N_NUMBERS,
            N_NUMBERS,
        ),
        dtype=np.float64,
    )

    for rank in range(N_TRANSITIONS):

        circuit = model.circuits[
            rank
        ]

        for i in range(N_NUMBERS):

            for j in range(
                i + 1,
                N_NUMBERS,
            ):

                scores[
                    rank,
                    i,
                    j,
                ] = direct_quantum_transition(
                    ordered[0, i],
                    ordered[0, j],
                    circuit,
                )

    # Nezavisna provera kompilovanog Qiskit operatora.

    compiled_scores = quantum_transition_scores(
        ordered,
        model,
    )[0]

    upper = np.triu_indices(
        N_NUMBERS,
        k=1,
    )

    require(
        np.allclose(
            scores[
                :,
                upper[0],
                upper[1],
            ],
            compiled_scores[
                :,
                upper[0],
                upper[1],
            ],
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Direktne i kompilovane Qiskit amplitude se razlikuju.",
    )

    strength = (
        parameters.interference_strength
    )

    weights = quantum_path_weights(
        scores[None, :, :, :],
        strength,
    )

    partition = float(
        exact_partition_batch(
            weights
        )[0]
    )

    independent = independent_partition(
        scores,
        strength,
    )

    require(
        math.isclose(
            partition,
            independent,
            rel_tol=1.0e-9,
            abs_tol=1.0e-8,
        ),
        "Nezavisne Lorenzove normalizacije se ne slazu.",
    )

    (
        numbers,
        score,
        free_numbers,
        free_score,
    ) = exact_global_map(
        scores,
        order,
        strength,
    )

    require(
        len(numbers) == DRAW_SIZE,
        "NEXT nema sedam brojeva.",
    )

    require(
        len(set(numbers)) == DRAW_SIZE,
        "NEXT sadrzi duplikate.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT je izvan opsega.",
    )

    require(
        not has_forbidden_run(numbers),
        "NEXT ima vise od cetiri uzastopna broja.",
    )

    require(
        score <= free_score + 1.0e-9,
        "Ograniceni maksimum je veci od neogranicenog.",
    )

    direct_score = direct_path_score(
        numbers,
        order,
        scores,
        strength,
    )

    require(
        math.isclose(
            score,
            direct_score,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Direktna i MAP log-masa se razlikuju.",
    )

    log_probability = (
        score - math.log(partition)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    return (
        numbers,
        scores,
        order,
        log_probability,
        free_numbers,
    )


# =============================================================================
# CHRONOLOGICAL SPLIT
# =============================================================================

def chronological_boundaries(n):

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        2 < train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    return (
        train_end,
        validation_end,
    )


# =============================================================================
# PROCESS SINGLE CSV
# =============================================================================

def process_file(
    path,
    exposure,
):

    draws = load_csv(
        path
    )

    occupation = encode_draws(
        draws
    )

    n = len(draws)

    train_end, validation_end = (
        chronological_boundaries(
            n
        )
    )

    # -------------------------------------------------------------------------
    # Deterministička konstrukcija istorijskih početnih uslova.
    # -------------------------------------------------------------------------

    temporal = build_temporal_state(
        occupation
    )

    lorenz_history = build_lorenz_history(
        temporal
    )

    # -------------------------------------------------------------------------
    # 1. Hronološka validacija.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        lorenz_history,
        occupation,
        train_end,
        validation_end,
        exposure,
    )

    amplitudes = encode_lorenz_amplitudes(
        lorenz_history.dynamics,
        parameters.phase_strength,
    )

    # -------------------------------------------------------------------------
    # 2. Nezavisni test.
    #
    # Test ne učestvuje u izboru parametara.
    # -------------------------------------------------------------------------

    test_model = fit_quantum_model(
        lorenz_history,
        occupation,
        amplitudes,
        validation_end,
        exposure,
    )

    test_results = evaluate_strengths(
        lorenz_history,
        occupation,
        amplitudes,
        test_model,
        validation_end,
        n,
        (
            parameters.interference_strength,
        ),
    )

    test_nll = test_results[
        parameters.interference_strength
    ]

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 3. Završno učenje na celoj istoriji.
    # -------------------------------------------------------------------------

    final_model = fit_quantum_model(
        lorenz_history,
        occupation,
        amplitudes,
        n,
        exposure,
    )

    require(
        final_model.transitions == n - 1,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    # -------------------------------------------------------------------------
    # 4. NEXT.
    # -------------------------------------------------------------------------

    (
        numbers,
        next_scores,
        next_order,
        log_probability,
        free_numbers,
    ) = predict_next(
        lorenz_history,
        amplitudes,
        final_model,
        parameters,
    )

    next_passage = (
        lorenz_history.dynamics.passage[
            lorenz_history.inverse[-1]
        ].copy()
    )

    if DETAILS:

        print()
        print(path.name)
        print("Kola:", n)
        print("Trening:", train_end)
        print("Validacija:", validation_end - train_end)
        print("Test:", n - validation_end)
        print("Istorijski prelazi:", final_model.transitions)

        print(
            "Unique Lorenz states:",
            lorenz_history.state_count,
        )

        print(
            "Phase strength:",
            parameters.phase_strength,
        )

        print(
            "Interference strength:",
            parameters.interference_strength,
        )

        print(
            "Separated trajectories:",
            int(
                np.sum(
                    next_passage <= TOTAL_STEPS
                )
            ),
        )

        print(
            "NEXT log P:",
            log_probability,
        )

        print(
            "Unconstrained MAP:",
            format_numbers(free_numbers),
        )

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        next_order=next_order,
        next_scores=next_scores,
        quantum_phases=final_model.phases.copy(),
        next_passage=next_passage,
        history=draws.copy(),
        next_log_probability=log_probability,
        unconstrained_next=free_numbers,
    )


# =============================================================================
# INTERNAL CHECK: LORENZ EQUILIBRIA
# =============================================================================

def check_lorenz_equilibria():

    coordinate = math.sqrt(
        BETA * (RHO - 1.0)
    )

    equilibria = np.array(
        [
            [0.0, 0.0, 0.0],
            [
                coordinate,
                coordinate,
                RHO - 1.0,
            ],
            [
                -coordinate,
                -coordinate,
                RHO - 1.0,
            ],
        ],
        dtype=np.float64,
    )

    derivative = lorenz_derivative(
        equilibria
    )

    require(
        float(
            np.max(
                np.abs(derivative)
            )
        ) < 1.0e-10,
        "Lorenzove ravnotezne tacke nisu ispravne.",
    )

    evolved = rk4_step(
        equilibria,
        DT,
    )

    require(
        np.allclose(
            evolved,
            equilibria,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "RK4 ne cuva ravnotezne tacke.",
    )


# =============================================================================
# INTERNAL CHECK: RK4 LOCAL CONSISTENCY
# =============================================================================

def check_rk4_consistency():

    initial = np.array(
        [
            [1.0, 1.0, 1.0],
            [-3.0, 7.0, 21.0],
            [5.0, -4.0, 25.0],
        ],
        dtype=np.float64,
    )

    full = rk4_step(
        initial,
        DT,
    )

    half = rk4_step(
        initial,
        DT / 2.0,
    )

    half = rk4_step(
        half,
        DT / 2.0,
    )

    quarter = initial.copy()

    for _ in range(4):

        quarter = rk4_step(
            quarter,
            DT / 4.0,
        )

    first_error = float(
        np.linalg.norm(
            full - half
        )
    )

    second_error = float(
        np.linalg.norm(
            half - quarter
        )
    )

    require(
        first_error > 0.0
        and second_error < first_error,
        "RK4 lokalna provera konvergencije nije uspela.",
    )

    require(
        second_error < 1.0e-4,
        "RK4 lokalna greska je previsoka.",
    )


# =============================================================================
# INTERNAL CHECK: TEMPORAL CAUSALITY
# =============================================================================

def check_temporal_causality():

    occupation = np.zeros(
        (
            80,
            N_NUMBERS,
        ),
        dtype=np.int64,
    )

    for t in range(len(occupation)):

        indices = (
            7 * t
            + 5 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1

    full = build_temporal_state(
        occupation
    )

    for cutoff in (
        1,
        7,
        15,
        29,
        50,
        73,
    ):

        partial = build_temporal_state(
            occupation[:cutoff]
        )

        for name in (
            "codes",
            "ages",
            "last_seen",
            "slow_memory",
        ):

            require(
                np.allclose(
                    getattr(partial, name),
                    getattr(full, name)[:cutoff],
                    atol=1.0e-12,
                    rtol=1.0e-12,
                ),
                "Buduci podaci menjaju ranije Lorenzovo stanje.",
            )


# =============================================================================
# INTERNAL CHECK: QUANTUM DIFFERENCE CHANNEL
# =============================================================================

def check_quantum_difference_channel():

    equal = np.ones(
        (
            1,
            LOCAL_DIM,
        ),
        dtype=np.complex128,
    )

    equal /= math.sqrt(
        LOCAL_DIM
    )

    difference = difference_channel(
        equal
    )

    require(
        float(
            np.max(
                np.abs(difference)
            )
        ) < 1.0e-10,
        "Identicne putanje nisu ponistene.",
    )

    opposite = equal.copy()

    opposite[
        :,
        1::2,
    ] *= -1.0

    difference = difference_channel(
        opposite
    )

    probability = float(
        np.sum(
            np.abs(difference) ** 2
        )
    )

    require(
        math.isclose(
            probability,
            1.0,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Suprotne putanje nisu pravilno izdvojene.",
    )


# =============================================================================
# INTERNAL CHECK: QISKIT PREDICTIVE OPERATORS
# =============================================================================

def check_quantum_operators():

    phases = np.arange(
        N_TRANSITIONS * N_SNAPSHOTS,
        dtype=np.float64,
    ).reshape(
        N_TRANSITIONS,
        N_SNAPSHOTS,
    ) * 0.17

    model = compile_quantum_model(
        phases,
        transitions=12,
    )

    values = np.arange(
        1,
        5 * LOCAL_DIM + 1,
        dtype=np.float64,
    ).reshape(
        5,
        LOCAL_DIM,
    )

    amplitudes = (
        np.sin(values * 0.31)
        + 1j * np.cos(values * 0.47)
    )

    amplitudes /= np.linalg.norm(
        amplitudes,
        axis=1,
        keepdims=True,
    )

    compiled = quantum_transition_scores(
        amplitudes[None, :, :],
        model,
    )[0]

    for rank in range(N_TRANSITIONS):

        for i in range(5):

            for j in range(
                i + 1,
                5,
            ):

                actual = direct_quantum_transition(
                    amplitudes[i],
                    amplitudes[j],
                    model.circuits[rank],
                )

                expected = compiled[
                    rank,
                    i,
                    j,
                ]

                require(
                    math.isclose(
                        actual,
                        expected,
                        rel_tol=1.0e-9,
                        abs_tol=1.0e-9,
                    ),
                    "Qiskit i kompilovani operator se razlikuju.",
                )


# =============================================================================
# INTERNAL CHECK: EXACT ENUMERATION
# =============================================================================

def check_exact_distribution():

    size = 12

    order = np.array(
        [
            5, 1, 8, 3, 0, 11,
            6, 9, 4, 7, 2, 10,
        ],
        dtype=np.int64,
    )

    scores = np.empty(
        (
            N_TRANSITIONS,
            size,
            size,
        ),
        dtype=np.float64,
    )

    i = np.arange(
        size,
        dtype=np.float64,
    )[:, None]

    j = np.arange(
        size,
        dtype=np.float64,
    )[None, :]

    for rank in range(N_TRANSITIONS):

        scores[rank] = (
            0.55
            * np.sin(
                0.37 * i
                + 0.29 * j
                + rank * 0.17
            )
            + 0.25
            * np.cos(
                0.11 * i
                - 0.31 * j
            )
        )

    strength = 0.73

    weights = quantum_path_weights(
        scores[None, :, :, :],
        strength,
    )

    partition = float(
        exact_partition_batch(
            weights
        )[0]
    )

    independent = independent_partition(
        scores,
        strength,
    )

    brute_partition = 0.0

    brute_free = -np.inf

    brute_constrained = -np.inf

    for numbers in combinations(
        range(1, size + 1),
        DRAW_SIZE,
    ):

        score = direct_path_score(
            numbers,
            order,
            scores,
            strength,
        )

        brute_partition += math.exp(
            score
        )

        brute_free = max(
            brute_free,
            score,
        )

        if not has_forbidden_run(
            numbers
        ):

            brute_constrained = max(
                brute_constrained,
                score,
            )

    require(
        math.isclose(
            partition,
            brute_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Lorenzova particija nije jednaka enumeraciji.",
    )

    require(
        math.isclose(
            independent,
            brute_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Nezavisna Lorenzova normalizacija nije ispravna.",
    )

    (
        numbers,
        score,
        free_numbers,
        free_score,
    ) = exact_global_map(
        scores,
        order,
        strength,
    )

    require(
        math.isclose(
            score,
            brute_constrained,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Ograniceni Lorenz MAP nije ispravan.",
    )

    require(
        math.isclose(
            free_score,
            brute_free,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Neograniceni Lorenz MAP nije ispravan.",
    )


# =============================================================================
# INTERNAL CHECK: BOUNDARY CASES
# =============================================================================

def check_boundary_cases():

    size = 12

    order = np.arange(
        size,
        dtype=np.int64,
    )

    scores = np.zeros(
        (
            N_TRANSITIONS,
            size,
            size,
        ),
        dtype=np.float64,
    )

    weights = quantum_path_weights(
        scores[None, :, :, :],
        1.0,
    )

    partition = float(
        exact_partition_batch(
            weights
        )[0]
    )

    require(
        math.isclose(
            partition,
            float(
                math.comb(
                    size,
                    DRAW_SIZE,
                )
            ),
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Neispravna granicna normalizacija.",
    )

    # Namerno favorizovana nedozvoljena putanja.

    for rank in range(N_TRANSITIONS):

        scores[
            rank,
            rank,
            rank + 1,
        ] = 1.0

    (
        numbers,
        score,
        free_numbers,
        free_score,
    ) = exact_global_map(
        scores,
        order,
        1.0,
    )

    require(
        free_numbers == (
            1, 2, 3, 4, 5, 6, 7
        ),
        "Pogresan granicni neograniceni maksimum.",
    )

    require(
        not has_forbidden_run(
            numbers
        ),
        "Nije postovano ogranicenje uzastopnih brojeva.",
    )

    brute = -np.inf

    for candidate in combinations(
        range(1, size + 1),
        DRAW_SIZE,
    ):

        if has_forbidden_run(
            candidate
        ):
            continue

        candidate_score = direct_path_score(
            candidate,
            order,
            scores,
            1.0,
        )

        brute = max(
            brute,
            candidate_score,
        )

    require(
        math.isclose(
            score,
            brute,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Grananje nije pronaslo globalni maksimum.",
    )


def run_internal_checks():

    check_lorenz_equilibria()

    check_rk4_consistency()

    check_temporal_causality()

    check_quantum_difference_channel()

    check_quantum_operators()

    check_exact_distribution()

    check_boundary_cases()


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        same_order = np.array_equal(
            first.next_order,
            second.next_order,
        )

        phase_difference = float(
            np.max(
                np.abs(
                    np.exp(
                        1j * first.quantum_phases
                    )
                    - np.exp(
                        1j * second.quantum_phases
                    )
                )
            )
        )

        score_difference = float(
            np.max(
                np.abs(
                    first.next_scores
                    * first.parameters.interference_strength
                    - second.next_scores
                    * second.parameters.interference_strength
                )
            )
        )

        same_passage = np.array_equal(
            first.next_passage,
            second.next_passage,
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif (
            same_order
            and same_passage
            and phase_difference < 1.0e-11
            and score_difference < 1.0e-11
        ):

            print("Razlicite istorije daju isti model.")
            print("Proveriti degeneraciju Lorenzove dinamike.")

        elif (
            same_order
            and score_difference < 1.0e-11
        ):

            print("Razlicite istorije daju iste izlazne mase.")

        else:

            print("Razlicite Lorenzove ili kvantne putanje.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Phase difference:",
                phase_difference,
            )

            print(
                "Score difference:",
                score_difference,
            )

            print(
                "Same temporal order:",
                same_order,
            )

            print(
                "Same wing passage:",
                same_passage,
            )


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Lorenz Butterfly Effect V1")
    print("Twin Trajectories | Initial Separation 1e-5")
    print("Qiskit 4 Qubits | Six Quantum Transition Operators")
    print("First Wing Separation | Exact Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    run_internal_checks()

    exposure = transition_exposure()

    results = []

    for path in FILES:

        result = process_file(
            path,
            exposure,
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla.",
    )

    check_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Lorenz Butterfly Effect V1
Twin Trajectories | Initial Separation 1e-5
Qiskit 4 Qubits | Six Quantum Transition Operators
First Wing Separation | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54771238
TEST       | NLL 16.55163271
NEXT       | 03 05 06 11 15 16 38

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54875697
TEST       | NLL 16.54873268
NEXT       | 07 11 31 33 34 38 39

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54662706
TEST       | NLL 16.54739625
NEXT       | 03 06 08 16 18 30 34

==================================================================
"""



"""
Lorenzov efekat leptira — osetljivost predikcije na male promene početnih uslova.

Za moj NEXT:
- Svaki od 39 brojeva dobija trodimenzionalno Lorenzovo stanje iz istorije.
- Formiraju se dve bliske putanje sa početnom razlikom \(10^{-5}\).
- Merim njihovu divergenciju i trenutak prelaska na suprotna krila atraktora.
- Qiskit koherentno povezuje obe putanje.
- Interferencija njihovih amplituda određuje prediktivnu raspodelu sedmorke.
Osnovni mehanizam je razdvajanje bliskih putanja i gubitak prediktivne stabilnosti.


- Dve Lorenzove putanje sa početnom razlikom (10^{-5}).
- Runge-Kutta integracija četvrtog reda.
- Divergencija putanja i prvi prelazak na suprotna krila atraktora.
- Qiskit sa 4 kubita i interferencijom dve putanje.
- Šest naučenih kvantnih operatora prelaza unutar sedmorke.
- Egzaktna zajednička raspodela i globalni MAP.

Lorenzove jednačine se numerički integrišu klasično. 
Prediktivni deo koristi kompleksne amplitude Qiskit kola, bez klasičnog ML regresora.


Konačna predikcija zavisi od šest kvantnih interferencija između sedam izabranih Lorenzovih stanja. 
Za NEXT se direktno simulira svih 4.446 Qiskit poređenja po CSV-u.

Ugrađene su provere Lorenzovih ravnotežnih tačaka, lokalne RK4 konvergencije, kvantne interferencije, hronologije, normalizacije i globalnog maksimuma.

Granica istorijskih intervala od 24 kola i integracioni horizont predstavljaju projektne odluke ove verzije. 
Osetljivost Lorenzovih putanja na numeričku preciznost ostaje ograničenje modela.
"""
