from .state import State
from ..utils import (
    LineShape,
    evaluate_lineshape,
    KappaMode,
    validate_real_or_1darray,
    validate_nonnegative_float,
    require_type,
)
from ..utils import decay_constant, lineshape_integral
from ..utils.constants import G0  # in 1/Vs
from typing import Optional, Sequence, Callable
import numpy as np
from numbers import Real


class System:
    """
    Class to define a physical system for creating a transition matrix
    """

    def __init__(
        self,
        name: Optional[str] = None,
        states: Optional[Sequence] = None,
        hwhm: float = 0.0,
        lineshape: LineShape | Callable = LineShape.GAUSS,
        workfunction: float = 5.0,
        reorg_shift: float = 0.0,
        kappa_mode: KappaMode = KappaMode.FULL,
        spin_selection_rule: bool = True,
    ):
        """Initialize System.

        Parameters
        ----------
        name : str, optional
            Name of System, by default "GenericSystem"
        states : _type_, optional
            List of States, by default None
        hwhm : float, optional
            Half width at half maximum of energy dependent transition rate in eV, by default 0.0
        lineshape : str, optional
            Lineshape of transition rate derivative: 'gaussian', 'lorentzian', 'dirac',
            or a custom callable f(x: np.ndarray) -> np.ndarray, by default 'gaussian'
        workfunction : float, optional
            Workfunction of System in eV, by default 5.0
        reorg_shift : float, optional
            Shift of ion resonances, due to reorganization energy, in eV, by default 0.0
        kappa_mode : str, optional
            Flag to handle decay of wavefunction into vacuum:"
            - '10' : decay by a factor of 0.1 per Angstrom
            - 'constant' : decay through rectangular potential barrier with height given by workfunction
            - 'full' (default) : decay through rectangular potential barrier depending on workfunction, bias voltage and energy of states
        spin_selection_rule: bool, optional
            Consider only charge transitions with multiplicity change of ΔM=±1, by default True.
        """
        self.name = name if name is not None else self.__class__.__name__

        self.states = list(states) if states is not None else []

        self.hwhm = hwhm
        self.lineshape = lineshape
        self.workfunction = workfunction
        self.reorg_shift = reorg_shift
        self.kappa_mode = kappa_mode
        self.spin_selection_rule = spin_selection_rule

    @property
    def states(self) -> list[State]:
        """List containing states in system."""
        return self._states

    @states.setter
    def states(self, new_states: list[State]):
        if not isinstance(new_states, Sequence):
            new_states = [new_states]
        else:
            new_states = list(new_states)

        self._states = []
        for state in new_states:
            self.add_state(state)

    @property
    def hwhm(self) -> float:
        """Half width at half maximum of energy dependent transition rate in eV."""
        return self._hwhm

    @hwhm.setter
    def hwhm(self, hwhm: float):
        self._hwhm = validate_nonnegative_float(hwhm, "hwhm")

    @property
    def lineshape(self) -> str:
        """Lineshape of transition rate derivative: 'gaussian', 'lorentzian', 'dirac',
        or a custom callable f(x: np.ndarray) -> np.ndarray."""
        if callable(self._lineshape):
            return self._lineshape
        return self._lineshape.value

    @lineshape.setter
    def lineshape(self, lineshape: LineShape | str | Callable):
        if callable(lineshape):
            self._lineshape = lineshape
        else:
            self._lineshape = LineShape(lineshape)

    @property
    def workfunction(self) -> float:
        """Workfunction of System in eV."""
        return self._workfunction

    @workfunction.setter
    def workfunction(self, workfunction: float):
        self._workfunction = validate_nonnegative_float(workfunction, "workfunction")

    @property
    def reorg_shift(self) -> float:
        """Shift of ion resonances, due to reorganization energy, in eV."""
        return self._reorg_shift

    @reorg_shift.setter
    def reorg_shift(self, reorg_shift: float):
        self._reorg_shift = validate_nonnegative_float(reorg_shift, "reorg_shift")

    @property
    def kappa_mode(self) -> str:
        """Flag to handle decay of wavefunction into vacuum:
        - '10' : decay by a factor of 0.1 per Angstrom
        - 'constant' : decay through rectangular potential barrier with height given by workfunction
        - 'full' : decay through rectangular potential barrier depending on workfunction, bias voltage and energy of states
        """
        return self._kappa_mode.value

    @kappa_mode.setter
    def kappa_mode(self, kappa_mode: str):
        self._kappa_mode = KappaMode(kappa_mode)

    def add_state(self, state: State):
        """Add state to system.

        Parameters
        ----------
        state : State
            New state to be added to system. If state with same label already exists, it will be overwritten inplace.

        Raises
        ------
        TypeError
            If state is not instance of State class.
        """
        require_type(state, State, "state")
        try:
            position = self.get_index(state.label)
        except ValueError:
            self._states.append(state)
        else:
            self._states.pop(position)
            self._states.insert(position, state)

    @property
    def spin_selection_rule(self) -> bool:
        """Consider only charge transitions with ΔM=±1."""
        return self._spin_selection_rule

    @spin_selection_rule.setter
    def spin_selection_rule(self, spin_selection_rule: bool):
        require_type(spin_selection_rule, bool, "spin_selection_rule")
        self._spin_selection_rule = spin_selection_rule

    def get_state(self, label: str | int) -> State:
        """Get State object for given label or index.

        Parameters
        ----------
        label : str | int
            Label or or index of state in System.

        Returns
        -------
        State
            State object.

        Raises
        ------
        ValueError
            If given label cannot be be found in system.
        """
        label = self._resolve_index(label, "label")
        return self.states[label]

    def get_index(self, label: str) -> int:
        """Get index of state for given label.

        Parameters
        ----------
        label : str
            Label of state in system.

        Returns
        -------
        int
            Index of state in system.

        Raises
        ------
        ValueError
            If given label cannot be be found in system.
        """
        for i, state in enumerate(self.states):
            if state.label == label:
                return i
        raise ValueError(f"State with label {label} not found in the system.")

    def _resolve_index(self, state: int | str, name: str) -> int:
        """Convert a state label to an index, or validate an integer index."""
        if not isinstance(state, int):
            return self.get_index(state)
        if state < 0 or state >= self.num_states:
            raise IndexError(f"Index {state} for {name} state out of range.")
        return state

    def _resolve_kappa_mode(self, kappa_mode: str | None) -> KappaMode:
        """Return a :class:`KappaMode`, falling back to the instance default.

        Parameters
        ----------
        kappa_mode : str | None
            Name of the kappa mode to resolve. If ``None``, the instance
            attribute ``_kappa_mode`` is returned unchanged.

        Returns
        -------
        KappaMode
            Resolved kappa mode.
        """
        return KappaMode(kappa_mode) if kappa_mode is not None else self._kappa_mode

    @property
    def num_states(self) -> int:
        """Number of states in system"""
        return len(self.states)

    @property
    def shape(self) -> tuple[int]:
        return (self.num_states, self.num_states)

    @property
    def energies(self) -> np.ndarray:
        """Energies of all states in system

        Returns
        -------
        energies : (N,) np.ndarray
            Vector containing energies of all states in system.
        """
        return np.array([state.energy for state in self.states])

    @property
    def charges(self) -> np.ndarray:
        """Charges of all states in system

        Returns
        -------
        charges : (N,) np.ndarray
            Vector containing charges of all states in system.
        """
        return np.array([state.charge for state in self.states])

    @property
    def multiplicities(self) -> np.ndarray:
        """Multiplicities of all states in system

        Returns
        -------
        spins : (N,) np.ndarray
            Vector containing multiplicities of all states in system.
        """
        return np.array([state.multiplicity for state in self.states])

    @property
    def dE(self) -> np.ndarray:
        """Energy difference matrix of states in system.

        Returns
        -------
        dE : (N,N) np.ndarray
            2d Matrix containing energy differences of all states
            with dE[f,i] = E_f - E_i
        """
        return self.energies[:, None] - self.energies[None, :]

    @property
    def dQ(self) -> np.ndarray:
        """Charge state difference matrix of states in system.

        Returns
        -------
        dQ : (N,N) np.ndarray
            2d Matrix containing charge differences of all states
            with dQ[f,i] = Q_f - Q_i
        """
        return self.charges[:, None] - self.charges[None, :]

    @property
    def dM(self) -> np.ndarray:
        """Multiplicity difference matrix of states in system.

        Returns
        -------
        dM : (N,N) np.ndarray
            2d Matrix containing multiplicity differences of all states
            with dM[f,i] = M_f - M_i
        """
        return self.multiplicities[:, None] - self.multiplicities[None, :]

    @property
    def zeros(self) -> np.ndarray:
        """Return square numpy array, filled with zeros.

        Returns
        -------
        (N,N) np.ndarray
            Square array of with shape (n,n)
            and n being number of states in system.
        """
        return np.zeros((self.num_states, self.num_states))

    @property
    def ones(self) -> np.ndarray:
        """Return square numpy array, filled with ones.

        Returns
        -------
        (N,N) np.ndarray
            Square array of with shape (n,n)
            and n being number of states in system.
        """
        return np.ones((self.num_states, self.num_states))

    def matrix_by_states(
        self, initial: int | str, final: int | str, symmetric: bool = False
    ) -> np.ndarray:
        """Return array for normalized transition from initial to final state.

        Parameters
        ----------
        initial : int | str
            Label or index of initial state.
        final : int | str
            Label or index of final state.
        symmetric : bool, optional
            Make array symmetric, by default False

        Returns
        -------
        matrix : (N,N) np.ndarray
            Matrix of shape (n,n) with
            - n being number of states in system
            - all entries are zero
            - matrix[final,inital] = 1
            - matrix[initial,final] = 1, if symmetric is True

        Raises
        ------
        IndexError
            If `initial` or `final` parameter are out of range.
        """
        initial = self._resolve_index(initial, "initial")
        final = self._resolve_index(final, "final")

        mat = self.zeros
        mat[final, initial] = 1.0
        if symmetric:
            mat[initial, final] = 1.0
        return mat

    def rescale_by_states(
        self,
        initial: int | str,
        final: int | str,
        value: float,
        symmetric: bool = False,
    ) -> np.ndarray:
        """Return array for rescaling a single entry in the hopping matrix.

        Parameters
        ----------
        initial : int | str
            Label or index of initial state.
        final : int | str
            Label or index of final state.
        value: float
            Rescaling value for that transition
        symmetric : bool, optional
            Make array symmetric, by default False

        Returns
        -------
        matrix : (N,N) np.ndarray
            Matrix of shape (n,n) with
            - n being number of states in system
            - all entries are 1
            - matrix[final,inital] = value
            - matrix[initial,final] = value, if symmetric is True

        Raises
        ------
        IndexError
            If `initial` or `final` parameter are out of range.
        """
        initial = self._resolve_index(initial, "initial")
        final = self._resolve_index(final, "final")

        require_type(value, Real)

        mat = self.ones
        mat[final, initial] = value
        if symmetric:
            mat[initial, final] = value
        return mat

    def normalized_charging_transitions(
        self,
        bias: float | np.ndarray,
        squeeze: bool = True,
    ) -> np.ndarray:
        """Calculate normalized charging transition rates between all states for given bias voltage(s).

        Parameters
        ----------
        bias : float | (M,) np.ndarray
            Bias voltage(s) in V.
        squeeze : bool, optional
                The returned array is squeezed to remove any dimensions of size 1, default is `True`.

        Returns
        -------
        W_charging : (M,N,N) np.ndarray
            Normalized charging transition rates matrix/matrices, with N being number of states in system.
            The returned array is squeezed to remove any dimensions of size 1 if `squeeze` is `True`.
        """

        # make sure V is array of shape (M,)
        bias = validate_real_or_1darray(bias, "bias")

        # offset voltages by energies of ion resonances --> shape (M,N,N)
        energy_arg = -self.dE[None, ...] - self.dQ[None, ...] * bias[:, None, None]

        # apply reorganization shift
        energy_arg += -self.reorg_shift

        if callable(self._lineshape):
            W_charging = evaluate_lineshape(self._lineshape, energy_arg)
        else:
             # voltage dependend transition probability for charging
            W_charging = lineshape_integral(self._lineshape, energy_arg, self.hwhm)

        # assert only charging transitions with dQ == +1 or -1 are non-zero
        W_charging *= np.abs(self.dQ) == 1

        # assert only charging transitions with dM == +1 or -1 are non-zero
        if self.spin_selection_rule:
            W_charging *= np.abs(self.dM) == 1

        if squeeze:
            W_charging = np.squeeze(W_charging)

        return W_charging

    @property
    def clebsch_gordan_factors(self) -> np.ndarray:
        """Return matrix with Clebsch-Gordan factors for all state transitions in system.

        Returns
        -------
        cg_factors : (N,N) np.ndarray
            Clebsch-Gordan factors matrix.

        Notes
        -----
        The Clebsch-Gordan factor for a transition from state i to state f is calculated as:
            cg_factor(f,i) = max(mf,mi)/mi
        with mi and mf being the multiplicities of the initial and final states, respectively.
        """

        multiplicities = self.multiplicities.astype(float)

        mf = multiplicities[:, None]
        mi = multiplicities[None, :]

        return np.maximum(mf, mi) / mi

    def charging_rates(
        self,
        z: float | np.ndarray,
        bias: float | np.ndarray = 0.0,
        kappa_mode: str = None,
        squeeze: bool = True,
    ) -> np.ndarray:
        """Get transition rates by charging of system:
        transition rate = coupling strength * normalized charging transition * Clebsch-Gordan factors

        Parameters
        ----------
        z : float | (K,) np.ndarray
            Distance between System and lead in Angstrom.
        bias : float | (M,) np.ndarray, optional
            Bias voltage(s) between system and lead in V, by default 0.0. Only used in case of kappa_mode='full'.
        kappa_mode : str
            Optional parameter to temporarily overwrite kappa_mode. If None (default), `self.kappa_mode` will be used.
        squeeze : bool, optional
            The returned array is squeezed to remove any dimensions of size 1, default is `True`.

        Returns
        -------
        charging_rates : (K,M,N,N) np.ndarray
            Array containing transition rates by charging, with N being number of states in system.
            The returned array is squeezed to remove any dimensions of size 1 if `squeeze` is `True`.

        Notes
        -----
        This method is a simple wrapper for combining:
            * `self.coupling_strength`
            * `self.normalized_charging_transitions`
            * `self.clebsch_gordan_factors`
        """

        charging_rates = self.coupling_strength(
            z, bias, kappa_mode=kappa_mode, squeeze=False
        )
        charging_rates *= self.normalized_charging_transitions(bias, squeeze=False)
        charging_rates *= self.clebsch_gordan_factors

        if squeeze:
            charging_rates = np.squeeze(charging_rates)

        return charging_rates

    def coupling_strength(
        self,
        z: float | np.ndarray,
        bias: float | np.ndarray = 0.0,
        kappa_mode: str = None,
        squeeze: bool = True,
    ) -> np.ndarray:
        """Calculate coupling strength between System and lead (e.g. sample or tip), assuming planar wave approximation:
        - coupling strength = exp[ -2 * kappa * z] * G0, with G0 being conductance quantum rate e/h

        Parameters
        ----------
        z : float | (K,) np.ndarray
            Distance between System and lead in Angstrom.
        bias : float | (M,) np.ndarray, optional
            Bias voltage(s) between system and lead in V, by default 0.0. Only used in case of kappa_mode='full'.
        kappa_mode : str
            Optional parameter to temporarily overwrite kappa_mode. If None (default), `self.kappa_mode` will be used.
        squeeze : bool, optional
                The returned array is squeezed to remove any dimensions of size 1, default is `True`.

        Returns
        -------
        coupling_strength : (K,M,N,N) np.ndarray
            Array containing coupling strength, with N being number of states in system.
            The returned array is squeezed to remove any dimensions of size 1 if `squeeze` is `True`.

        Notes
        -----
        The decay constant kappa is calculated based on the selected kappa_mode:
            - '10': kappa = log(10)/2.0
            - 'constant': kappa = sqrt( 2 * ELECTRON_MASS * ELEMENTARY_CHARGE * (workfunction) / HBAR^2 ) * 1e-10
            - 'full': kappa = sqrt( 2 * ELECTRON_MASS * ELEMENTARY_CHARGE * ( workfunction - delta + bias/2 )  / HBAR^2 ) * 1e-10
                delta = -(deltaE + reorg_shift) * dQ
        """

        z = validate_real_or_1darray(z, "z")
        kappa_mat = self.kappa(bias, kappa_mode=kappa_mode, squeeze=False)
        coupling_strength = G0 * np.exp(-2 * np.multiply.outer(z, kappa_mat))

        if squeeze:
            coupling_strength = np.squeeze(coupling_strength)

        return coupling_strength

    def kappa(
        self,
        bias: float | np.ndarray,
        kappa_mode: str = None,
        squeeze: bool = True,
    ) -> np.ndarray:
        """Calculate decay constant kappa for given energy difference(s) and bias voltage(s).

        Parameters
        ----------
        bias : float | (M,) np.ndarray
            Bias voltage or 1d array of bias voltages, in V. Only used in case of kappa_mode='full'.
        kappa_mode: str
            Optional parameter to temporarily overwrite kappa_mode. If None (default), `self.kappa_mode` will be used.
        squeeze: bool
            The returned array is squeezed to remove any dimensions of size 1, default is `True`.

        Returns
        -------
        kappa : (M,N,N) np.ndarray
            Array containing kappa for each voltage and each pair of states, in 1/Angstrom, with N being number of states.
            If bias is float, it is converted to arrays of length 1 for broadcasting.
            The returned array is squeezed to remove any dimensions of size 1 if `squeeze` is `True`.

        Notes
        -----
        The decay constant kappa is calculated based on the selected kappa_mode:
            - '10': kappa = log(10)/2.0
            - 'constant': kappa = sqrt(2 * ELECTRON_MASS * ELEMENTARY_CHARGE * (workfunction) / HBAR^2)*1e-10
            - 'full': kappa = sqrt(2 * ELECTRON_MASS * ELEMENTARY_CHARGE * (workfunction - delta + bias/2) / HBAR^2)*1e-10
                delta = -(deltaE + reorg_shift) * dQ
        """

        kappa_mode = self._resolve_kappa_mode(kappa_mode)

        bias = validate_real_or_1darray(bias, "bias")

        delta = -(self.dE + self.reorg_shift) * self.dQ

        kappa = decay_constant(kappa_mode, bias, delta, self.workfunction)

        if squeeze:
            kappa = np.squeeze(kappa)

        return kappa

    def __repr__(self):
        return f"System(name={self.name}, states={self.states})"

    # ------------------------------------------------------------------
    # To be used in child classes, e.g. Molecule or Lattice
    # ------------------------------------------------------------------

    def _state_tuple(
        self, a: str | int, b: str | int, sort: bool = True
    ) -> tuple[str, str]:
        """Return a ``(label_a, label_b)`` key, validating that both states exist.

        Integer inputs are converted to their corresponding state labels;
        string inputs are validated against the existing state registry.

        Parameters
        ----------
        a : str | int
            Label or index of the first state.
        b : str | int
            Label or index of the second state.
        sorted : bool
            Sort labels in tuple, default is True.

        Returns
        -------
        tuple[str, str]
            Tuple of state labels ``(label_a, label_b)``.

        Raises
        ------
        KeyError
            If a string label does not correspond to any known state.
        IndexError
            If an integer index is out of range.
        """
        a = self.states[self._resolve_index(a, "a")].label
        b = self.states[self._resolve_index(b, "b")].label

        return tuple(sorted((a, b))) if sort else (a, b)

    def _valid_charging_pair(
        self, a: str | int, b: str | int, no_error: bool = False
    ) -> bool:
        """Check if two given states differ in charge by exactly 1.
        If spin_selection_rule is True, check if ΔM=±1 as well.

        Parameters
        ----------
        a : str | int
            Label or index of first state.
        b : str | int
            Label or index of second state.

        Returns
        -------
        bool
            True if the two states differ in charge (and multiplicity) by exactly 1.
        """
        dQ = self.get_state(a).charge - self.get_state(b).charge
        is_valid = abs(dQ) == 1

        if self.spin_selection_rule:
            dM = self.get_state(a).multiplicity - self.get_state(b).multiplicity
            is_valid *= abs(dM) == 1

        if not no_error and not is_valid:
            raise ValueError(
                f"States must differ in charge {'and multiplicity ' * self.spin_selection_rule}by 1."
            )

        return is_valid
