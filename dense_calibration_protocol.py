"""Outcome-free donor partition for within-stratum Dense pairing calibration."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from dense_pairing import PAIRING_REFERENCE_SIZE, _patient_key


def read_pairing_strata(path):
    """Read an explicit patient-ID to stratum map, independent of outcomes."""
    strata = {}
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != 2 or set(fields) != {'patient_id', 'stratum'}:
                raise ValueError('Pairing strata CSV requires exactly patient_id and stratum columns')
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f'Invalid pairing strata row at line {reader.line_num}')
                identity, stratum = row['patient_id'].strip(), row['stratum'].strip()
                if not identity or not stratum or identity in strata:
                    raise ValueError(f'Pairing strata require distinct patient IDs and nonempty strata at line {reader.line_num}')
                strata[identity] = stratum
    except csv.Error as exc:
        raise ValueError('Invalid pairing strata CSV') from exc
    if not strata:
        raise ValueError('Pairing strata CSV must contain patient rows')
    return strata


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _validate_settings(seed, donors_per_stratum):
    if type(seed) is not int:
        raise ValueError('Pairing split seed must be an integer')
    if type(donors_per_stratum) is not int or not 1 <= donors_per_stratum <= PAIRING_REFERENCE_SIZE:
        raise ValueError(f'Donors per stratum must be between 1 and {PAIRING_REFERENCE_SIZE}')


def _priority(purpose, seed, stratum, identity):
    return _digest((purpose, seed, stratum, identity)), identity


def split_pairing_reference(train_ids, val_ids, strata, *, seed, donors_per_stratum):
    """Reserve exactly K independent donors per eligible training stratum.

    A stratum needs at least 2K+1 training patients so the reservation leaves
    K+1 model-fit patients for a distinct within-training reference pool.
    Smaller and validation-only strata supply no independent donors.
    Returned row indices preserve training order.
    """
    _validate_settings(seed, donors_per_stratum)
    train_ids, val_ids = tuple(train_ids), tuple(val_ids)
    development = train_ids + val_ids
    if (not train_ids or not val_ids or any(not isinstance(i, str) or not i.strip() for i in development)
            or len(development) != len(set(development))):
        raise ValueError('Pairing calibration requires nonempty train and validation splits with distinct patient IDs')
    missing = [i for i in development if not isinstance(strata.get(i), str) or not strata[i].strip()]
    if missing:
        raise ValueError(f'Missing pairing stratum for {len(missing)} development patient(s)')

    groups = defaultdict(list)
    for identity in train_ids:
        groups[strata[identity]].append(identity)
    donors = set()
    for stratum, identities in groups.items():
        if len(identities) >= 2 * donors_per_stratum + 1:
            # A hash priority makes the membership stable under input row permutations.
            ordered = sorted(identities, key=lambda i: _priority('dense-pairing-donor-v1', seed, stratum, i))
            donors.update(ordered[:donors_per_stratum])
    donor_indices = [index for index, identity in enumerate(train_ids) if identity in donors]
    fit_indices = [index for index, identity in enumerate(train_ids) if identity not in donors]
    fit_ids = [train_ids[index] for index in fit_indices]

    patient_keys = sorted(_patient_key(i) for i in development)
    if len(set(patient_keys)) != len(development):
        raise ValueError('Duplicate pairing keys in development cohort')
    val_counts = Counter(strata[i] for i in val_ids)
    donor_counts = Counter(strata[i] for i in donors)
    group_counts = {}
    for stratum in sorted(set(groups) | set(val_counts)):
        train_count = len(groups.get(stratum, ()))
        donor_count = donor_counts[stratum]
        group_counts[stratum] = {'model_fit_patients': train_count - donor_count,
                                 'donor_patients': donor_count, 'validation_patients': val_counts[stratum]}
    protocol = {
        'version': 1,
        'model_fit_ids_sha256': _digest(sorted(fit_ids)),
        'donor_ids_sha256': _digest(sorted(donors)),
        'development_ids_sha256': _digest(sorted(development)),
        'strata_sha256': _digest(sorted((i, strata[i]) for i in development)),
        'donors_per_stratum': donors_per_stratum,
        'model_fit_patients': len(fit_ids),
        'donor_patients': len(donors),
        'development_patient_keys': patient_keys,
        'model_fit_patient_keys': sorted(_patient_key(i) for i in fit_ids),
        'donor_patient_keys': sorted(_patient_key(i) for i in donors),
        'stratum_counts': group_counts,
    }
    return fit_indices, donor_indices, protocol


def fit_reference_pool(fit_ids, donor_ids, strata, *, seed, donors_per_stratum):
    """Select K+1 optimization references from model-fit rows per supported stratum.

    The extra row preserves K candidates after excluding the current patient
    when that patient is also in the optimization reference pool.
    """
    _validate_settings(seed, donors_per_stratum)
    fit_ids, donor_ids = tuple(fit_ids), tuple(donor_ids)
    identities = fit_ids + donor_ids
    if (any(not isinstance(i, str) or not i.strip() for i in identities)
            or len(identities) != len(set(identities))):
        raise ValueError('Fit reference pool requires distinct nonempty model-fit and independent donor patient IDs')
    if any(not isinstance(strata.get(i), str) or not strata[i].strip() for i in identities):
        raise ValueError('Fit reference pool requires a stratum for every model-fit and donor patient')

    fit_groups = defaultdict(list)
    for index, identity in enumerate(fit_ids):
        fit_groups[strata[identity]].append(index)
    donor_counts = Counter(strata[i] for i in donor_ids)
    pool = []
    for stratum, donor_count in sorted(donor_counts.items()):
        rows = fit_groups.get(stratum, ())
        if donor_count != donors_per_stratum or len(rows) < donors_per_stratum + 1:
            raise ValueError('Fit reference pool requires K independent donors and at least K+1 model-fit patients per supported stratum')
        ordered = sorted(rows, key=lambda idx: _priority('dense-pairing-fit-reference-v1', seed, stratum, fit_ids[idx]))
        pool.extend(ordered[:donors_per_stratum + 1])
    return pool
