"""Durable physical optimizer-step reservations, independent of model checkpoints.

The caller holds the run's exclusive worker lock for this object's lifetime.
Reserve before starting an update and settle only when its actual step count is
known. After a restart, unfinished reservations remain charged in full; their
actual work is unknown and must never be reported as measured optimizer steps.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import uuid

from benchmarks.lmarena_stream.checkpoint import atomic_json


def _integer(value, name, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError(f'{name} must be a {"positive" if positive else "nonnegative"} integer')
    return value


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('step budget identity must be finite JSON') from exc


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('duplicate step budget JSON key')
        value[key] = item
    return value


class StepBudget:
    """One persistent budget per physical run, not per restored checkpoint."""

    def __init__(self, path, binding, limit):
        self.path = Path(path)
        self.limit = _integer(limit, 'limit')
        self._binding = _canonical(binding)
        self._failed = False
        if self.path.exists():
            try:
                envelope = json.loads(self.path.read_text(), object_pairs_hook=_unique_object)
                if not isinstance(envelope, dict) or set(envelope) != {'payload', 'sha256'}:
                    raise ValueError('invalid step budget envelope')
                state = envelope['payload']
                checksum = hashlib.sha256(_canonical(state).encode()).hexdigest()
                if envelope['sha256'] != checksum:
                    raise ValueError('step budget checksum mismatch')
                self._validate(state)
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f'invalid step budget ledger: {self.path}: {exc}') from exc
            self._state = state
            self.recover_unsettled()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write({'schema_version': 1, 'binding': json.loads(self._binding),
                         'limit': self.limit, 'reservations': {}})

    def _validate(self, state):
        if not isinstance(state, dict) or set(state) != {'schema_version', 'binding', 'limit', 'reservations'}:
            raise ValueError('invalid step budget schema')
        if type(state['schema_version']) is not int or state['schema_version'] != 1:
            raise ValueError('unsupported step budget schema version')
        if _integer(state['limit'], 'stored limit') != self.limit or _canonical(state['binding']) != self._binding:
            raise ValueError('step budget binding or limit mismatch')
        reservations = state['reservations']
        if not isinstance(reservations, dict):
            raise ValueError('invalid step budget reservations')
        charged = 0
        for token, item in reservations.items():
            if not isinstance(token, str) or not token or not isinstance(item, dict) or \
                    set(item) != {'reserved_steps', 'actual_steps', 'status'}:
                raise ValueError('invalid step budget reservation')
            maximum = _integer(item['reserved_steps'], 'reserved_steps', positive=True)
            if item['status'] == 'settled':
                actual = _integer(item['actual_steps'], 'actual_steps')
                if actual > maximum:
                    raise ValueError('actual steps exceed reservation')
                charged += actual
            elif item['status'] in {'reserved', 'recovered_unknown'} and item['actual_steps'] is None:
                charged += maximum
            else:
                raise ValueError('invalid step budget reservation status')
        if charged > self.limit:
            raise ValueError('step budget ledger exceeds limit')

    def _usable(self):
        if self._failed:
            raise RuntimeError('step budget persistence failed; reopen ledger before continuing')

    def _write(self, state):
        self._validate(state)
        # A failed replace/fsync can have reached disk. Do not let this object
        # continue from a potentially stale in-memory state after such a failure.
        self._failed = True
        atomic_json(self.path, {'payload': state,
                               'sha256': hashlib.sha256(_canonical(state).encode()).hexdigest()})
        self._state = state
        self._failed = False

    @property
    def charged_steps(self):
        self._usable()
        return sum(item['actual_steps'] if item['status'] == 'settled' else item['reserved_steps']
                   for item in self._state['reservations'].values())

    @property
    def remaining(self):
        return self.limit - self.charged_steps

    def reserve(self, max_steps):
        """Durably charge an update's maximum work before any optimizer step."""
        self._usable()
        _integer(max_steps, 'max_steps', positive=True)
        if max_steps > self.remaining:
            raise ValueError('optimizer-step budget exhausted or reservation exceeds remaining steps')
        token = uuid.uuid4().hex
        state = deepcopy(self._state)
        state['reservations'][token] = {'reserved_steps': max_steps, 'actual_steps': None, 'status': 'reserved'}
        self._write(state)
        return token

    def settle(self, token, actual_steps):
        """Replace an active reservation with measured work, exactly once."""
        self._usable()
        _integer(actual_steps, 'actual_steps')
        if not isinstance(token, str) or token not in self._state['reservations']:
            raise ValueError('unknown optimizer-step reservation')
        item = self._state['reservations'][token]
        if item['status'] != 'reserved':
            raise ValueError('optimizer-step reservation already settled or recovered as unknown')
        if actual_steps > item['reserved_steps']:
            raise ValueError('actual steps exceed reservation')
        state = deepcopy(self._state)
        state['reservations'][token].update(actual_steps=actual_steps, status='settled')
        self._write(state)

    def recover_unsettled(self):
        """Forfeit unfinished reservations without inventing actual step counts."""
        self._usable()
        state = deepcopy(self._state)
        count = 0
        for item in state['reservations'].values():
            if item['status'] == 'reserved':
                item['status'] = 'recovered_unknown'
                count += 1
        if count:
            self._write(state)
        return count

    def summary(self):
        self._usable()
        items = list(self._state['reservations'].values())
        unresolved = [item for item in items if item['status'] != 'settled']
        recovered = [item for item in items if item['status'] == 'recovered_unknown']
        return {'limit': self.limit, 'charged_steps': self.charged_steps, 'remaining': self.remaining,
                'known_actual_steps': sum(item['actual_steps'] for item in items if item['status'] == 'settled'),
                'unknown_reserved_steps': sum(item['reserved_steps'] for item in unresolved),
                'unsettled_reservations': sum(item['status'] == 'reserved' for item in items),
                'recovered_unknown_reservations': len(recovered),
                'accounting_complete': not unresolved}
