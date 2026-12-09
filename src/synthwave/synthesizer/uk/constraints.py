import numpy as np
import pandas as pd

from synthwave.synthesizer.abstract.constraints import CustomConstraint

TARGET_ORDER = (
    ("indicator_person_is_self_employed", 0),
    ("indicator_person_is_employed", 1),

    ("minutes_person_employment", 2),
    ("income_person_pay", 3),
    ("hours_person_overtime", 4),

    ("hours_person_self_employment", 5),
    ("income_person_self_employment", 6),

    ("category_person_job_nssec", 7),
    ("category_person_job_sic", 8),

    ("category_person_job_status", 9),

    ("income_person_second_job", 10)
)

def filler(_df, _column_list, _indicator_column: pd.Series):
    # NOT USED since 2026-11-29 (see fill_structural_zeros). Kept so that code importing it still works.
    # we pass a Series to be able to do unemployed; they are neither e not se
    typical_values = [round(_df[~_indicator_column][_c].median()) + 1 for _c in _column_list]
    _df.loc[_indicator_column, _column_list] = typical_values
    return _df


def _fill_from(out: pd.DataFrame, columns, real: pd.Series, target: pd.Series, rng) -> None:
    """set `columns` of the `target` rows to whole rows drawn from the `real` rows; 0 if there are no real rows"""
    n = int(target.sum())
    if n == 0:
        return
    if not real.any():
        out.loc[target, columns] = 0
        return
    donors = out.loc[real, columns].to_numpy()
    out.loc[target, columns] = donors[rng.integers(0, len(donors), size=n)]


def fill_structural_zeros(column_names, data: pd.DataFrame, has_second_job: bool = True) -> pd.DataFrame:
    """Replace structural zeros with values drawn from the people for whom the columns are real.

    Employment minutes, pay and overtime are real for employees; self-employment hours and income for the
    self-employed; second-job income for all workers. Everybody else gets the values of a random one of those
    people (the columns of a group drawn together, to keep their joint distribution), so each column has its real
    distribution. reverse_transform sets them back to 0. The draws use a fixed seed: the same data always gives
    the same result.

    FIXED 2026-11-29: filler() used the median + 1 over the people *outside* the group, mostly non-workers with 0,
    so the value was 1 for ~92% of rows. The model learnt self-employment income as almost always ~1 and generated
    that for the self-employed too (4-14% had more than 10; training 91-94%), and overtime piled up at 1 hour. A
    constant from inside the group (its median) failed the same way: the model generated the constant for nearly
    everybody. See docs/employment_job_code_repair.md.
    """
    _cn = list(column_names)
    out = data.copy()
    rng = np.random.default_rng(0)
    se, e = out[_cn[0]].astype(bool), out[_cn[1]].astype(bool)
    _fill_from(out, _cn[2:5], e, ~e, rng)
    _fill_from(out, _cn[5:7], se, ~se, rng)
    if has_second_job:
        _fill_from(out, [_cn[10]], se | e, ~(se | e), rng)
    return out


def _parameter_check(_columns, _order=TARGET_ORDER):
    if len(_columns) != len(_order):
        raise ValueError(f"Must be {len(_order)} but got"
                         f" {len(_columns)} instead")

    for _name, _index in _order:
        if _name not in _columns[_index]: # this less strict comparison allows for postfixes
            raise ValueError(f"Column {_index} must be {_name} but got"
                             f" {_columns[_index]}")


def validate(column_names: tuple[str, ...], _df: pd.DataFrame,
             has_second_job: bool = True) -> pd.Series:
    """ Validates all records in the table to make sure they follow a pattern.

    column_names is the list of column names to validate. Due to some external
    constraints the order of names must be fixed and exactly the same every
     time.

    The logic of this validation is as follows:
        - when a person is self-employed the corresponding flag is true, and the
         employment flag is false. That person must work at least some time
         meaning self-employment hours are always positive. At the same time the
         nature of this activity not always results with income, and sometimes
         can even incur some losses, so there is no income restriction.
         Also, being self-employed means a person can't be employed at all, so
         all corresponding employment attributes are zero. Finally, the job
         classes can't be zero, and the job status must not be 2 (employed). We
         don't care about their second job.

        - for an employed person the employment flag is true, and the
         self-employment one is false. This person must work a bit and earn
         some, but we disregard any potential overtime. All self-employment
         attributes are zero, job codes are not zero, and the job status is not
         1. Again, having another job is optional.

        - unemployed people must have both employment and self-employment flags
         set to false, all income and time attributes are zero, including second
         job income. Both job classes are zero, and the job status is not 1, 2.

    The output series is an XOR combination of all three checks. The data is
    designed and pre-processed in such a way that a simple OR should be enough,
    but we prefer to stay safe.

    Parameters
    ----------
    has_second_job
    column_names
    _df

    Returns
    -------

    """
    if has_second_job:
        _parameter_check(column_names)
    else:
        _parameter_check(column_names, TARGET_ORDER[:-1])

    _cn = list(column_names)

    _true_self_employed = (_df[_cn[:2]].isin([True, False]).all(axis=1) &
                           _df[_cn[2:5]].eq(0).all(axis=1) &
                           _df[_cn[5]].gt(0) &
                           _df[_cn[7:9]].ne(0).all(axis=1) &
                           _df[_cn[9]].ne(2)
                           )

    _true_employed = (_df[_cn[:2]].isin([False, True]).all(axis=1) &
                      _df[_cn[2:4]].gt(0).all(axis=1) &
                      _df[_cn[5:7]].eq(0).all(axis=1) &
                      _df[_cn[7:9]].ne(0).all(axis=1) &
                      _df[_cn[9]].ne(1)
                      )

    _unemployed = (~_df[_cn[:2]].any(axis=1) &
                   _df[_cn[2:5]].eq(0).all(axis=1) &
                   _df[_cn[5:7]].eq(0).all(axis=1) &
                   _df[_cn[7:9]].eq(0).all(axis=1) &
                   ~_df[_cn[9]].isin([1, 2])
                   )

    if has_second_job:
        _unemployed &= _df[_cn[10]].eq(0)

    return _true_self_employed ^ _true_employed ^ _unemployed


class MetaEmployment(CustomConstraint):
    @staticmethod
    def is_valid(column_names, data):
        return validate(column_names, data)

    @staticmethod
    def transform(column_names, data):
        """Replaces structural zeroes in income and time with corresponding medians (fill_structural_zeros)"""
        _parameter_check(column_names)

        return fill_structural_zeros(column_names, data)

    @staticmethod
    def reverse_transform(column_names, data):
        """Does the inverse transformation,
         pads corresponding time and income columns for non-(self)employed
         with zeroes"""

        _parameter_check(column_names)

        _cn = list(column_names)

        reversed_data = data.copy()

        # self-employed
        reversed_data.loc[reversed_data[column_names[0]], _cn[2:5]] = 0

        # employed
        reversed_data.loc[reversed_data[column_names[1]], _cn[5:7]] = 0

        # unemployed
        reversed_data.loc[~(reversed_data[column_names[0]] |
                            reversed_data[column_names[1]]),
        _cn[2:7] + [_cn[10]]] = 0

        return reversed_data

# TODO consolidate code
class MetaEmploymentNoSecondJob(CustomConstraint):
    @staticmethod
    def is_valid(column_names, data):
        return validate(column_names, data, False)

    @staticmethod
    def transform(column_names: tuple[str, ...] | list[str, ...],
                  data: pd.DataFrame) -> pd.DataFrame:
        """Replaces structural zeroes in income and time with corresponding medians (fill_structural_zeros)"""

        _parameter_check(column_names, TARGET_ORDER[:-1])

        return fill_structural_zeros(column_names, data, has_second_job=False)

    @staticmethod
    def reverse_transform(column_names: tuple[str, ...] | list[str, ...],
                          data: pd.DataFrame) -> pd.DataFrame:
        """Does the inverse transformation,
         pads corresponding time and income columns for non-(self)employed
         with zeroes"""

        _parameter_check(column_names, TARGET_ORDER[:-1])

        _cn = list(column_names)

        reversed_data = data.copy()

        # self-employed
        reversed_data.loc[reversed_data[column_names[0]], _cn[2:5]] = 0

        # employed
        reversed_data.loc[reversed_data[column_names[1]], _cn[5:7]] = 0

        # unemployed
        reversed_data.loc[~(reversed_data[column_names[0]] |
                            reversed_data[column_names[1]]), _cn[2:7]] = 0

        return reversed_data

class BenefitsIncome(CustomConstraint):
    @staticmethod
    def is_valid(column_names, data):
        # any benefit means non-zero income
        _mask = data[column_names[1:]].any(axis=1)
        return (data[_mask][column_names[0]].gt(0) |
                data[~_mask][column_names[0]].eq(0))

    @staticmethod
    def transform(column_names, data):
        """Replaces structural zeroes in income and time with corresponding medians"""
        transformed_data = data.copy()

        _mask = transformed_data[column_names[1:]].any(axis=1)
        typical_benefit = round(transformed_data[_mask][column_names[0]].median()) + 1

        transformed_data.loc[~_mask, column_names[0]] = typical_benefit
        return transformed_data

    @staticmethod
    def reverse_transform(column_names, data: pd.DataFrame):
        reversed_data = data.copy()

        _mask = reversed_data[column_names[1:]].any(axis=1)

        reversed_data.loc[~_mask, column_names[0]] = 0
        return reversed_data


# ---------------------------------------------------------------------------------------------------------------
# sdv.cag (SDV >= 1.2x) versions of the constraints above. SDV now ignores dictionary-style constraints
# (`get_schema()` / `load_custom_constraint_classes`), so models trained with those had no constraints at all.

from sdv.cag import SingleTableProgrammableConstraint
import numpy as np

_SE_STATUS, _E_STATUS = 1, 2  # category_person_job_status: 1 self-employed, 2 paid employment


def _draw(donor_values: pd.Series, n: int) -> np.ndarray:
    """n values drawn with replacement from donor_values (numpy's global random state)"""
    return donor_values.to_numpy()[np.random.randint(0, len(donor_values), size=n)]


def repair_job_codes(column_names, data: pd.DataFrame) -> pd.DataFrame:
    """Make the job codes of one adult agree with their employment flags, before sampling validation.

    CTGAN generates job_nssec, job_sic and job_status almost independently of the employed /
    self-employed flags, so ~75% of sampled adults break the employment rule (see `validate`) on
    the job codes alone. SDV then rejects the whole household and resamples; for 3-4 adult
    households only ~1 draw in 400-700 survives, which makes generation impractically slow.
    The flags (which the hours and income columns follow) are taken as the truth, and the job codes
    are repaired to match. In the training data the rule holds for every row: non-workers have
    nssec = sic = 0 and status not 1/2; workers have non-zero nssec and sic; status 1 occurs only for
    the self-employed and status 2 only for employees.

      - both flags set: self-employed if job status is 1, otherwise employed
      - not working: nssec and sic set to 0; status 1/2 replaced by the status of a random
        non-working person in the same batch
      - working with nssec or sic = 0: (nssec, sic) copied together from a random person of the
        same kind (employed / self-employed) in the batch who has both codes
      - working: status set to 1 (self-employed) or 2 (employed), whatever status the model drew
        (changed 2026-11-27; before, only a contradictory 1/2 was replaced and statuses 3-97 were kept)

    Donors are rows of the same sampled batch that are already consistent, i.e. the model's own
    joint distribution of the codes for that kind of worker (hot-deck imputation). If the batch has
    no donor for a case the row is left as it is and reject sampling discards it, so no codes are
    invented. Rows that are already valid are not changed, except that a worker with status 3-97 (valid under
    `validate`, which allows it as 4.5% of training workers have it) is given status 1/2. Draws use numpy's global random state, so
    seeding numpy makes the repair reproducible.

    Documented in docs/employment_job_code_repair.md.
    """
    se_c, e_c = column_names[0], column_names[1]
    nssec_c, sic_c, status_c = column_names[7], column_names[8], column_names[9]
    data = data.copy()

    se, e = data[se_c].astype(bool), data[e_c].astype(bool)
    both = se & e
    if both.any():
        to_se = data[status_c].eq(_SE_STATUS)
        data.loc[both, se_c] = to_se[both]
        data.loc[both, e_c] = ~to_se[both]
        se, e = data[se_c].astype(bool), data[e_c].astype(bool)
    working = se | e

    # not working: no job codes, and a non-working job status
    data.loc[~working, [nssec_c, sic_c]] = 0
    bad = ~working & data[status_c].isin([_SE_STATUS, _E_STATUS])
    donors = data.loc[~working & ~bad, status_c]
    if bad.any() and len(donors):
        data.loc[bad, status_c] = _draw(donors, int(bad.sum()))

    for kind in (se, e):
        has_codes = data[nssec_c].ne(0) & data[sic_c].ne(0)
        missing = kind & ~has_codes
        donors = data.loc[kind & has_codes, [nssec_c, sic_c]]
        if missing.any() and len(donors):
            picks = np.random.randint(0, len(donors), size=int(missing.sum()))
            data.loc[missing, [nssec_c, sic_c]] = donors.to_numpy()[picks]

    # FIXED 2026-11-27: workers get the working status of their flag. Before, only the contradictory status was
    # replaced, by one drawn from other sampled workers, and a non-working status (3-97) was kept. As the model
    # draws the status almost independently of the flags, only ~1 in 4 synthetic self-employed had status 1
    # (training data: 96%) and ~half of employees had status 2 (95%).
    data.loc[se, status_c] = _SE_STATUS
    data.loc[e, status_c] = _E_STATUS

    return data


# age bands for the job status of workers: lower edges, in years
STATUS_AGE_BANDS = (16, 18, 20, 22, 25, 30, 35, 40, 50, 60, 65, 70)


def _age_column(column_names, data):
    """the adult's age column (same postfix as the employment columns), or None"""
    _postfix = column_names[0][len(TARGET_ORDER[0][0]):]
    _c = "ordinal_person_age" + _postfix
    return _c if _c in data.columns else None


def _age_band(column_names, data) -> pd.Series:
    """age band index of each row (see STATUS_AGE_BANDS); -1 where the age is unknown"""
    _c = _age_column(column_names, data)
    if _c is None:
        return pd.Series(-1, index=data.index)
    _age = pd.to_numeric(data[_c], errors="coerce")
    _band = pd.Series(np.digitize(_age.fillna(-1), STATUS_AGE_BANDS) - 1, index=data.index)
    return _band.mask(_age.isna(), -1)


def learn_worker_status(column_names, data: pd.DataFrame) -> dict:
    """P(job status | employee or self-employed, age band) in the training data.

    Returns {(kind, band): (statuses, probabilities)} with kind "se" / "e"; band None holds all ages. Statuses that
    would break the employment rule (2 for the self-employed, 1 for employees) are left out; there are none in the
    training data.
    """
    se_c, e_c, status_c = column_names[0], column_names[1], column_names[9]
    se, e = data[se_c].astype(bool), data[e_c].astype(bool)
    band = _age_band(column_names, data)
    table = {}
    for kind, mask, forbidden in (("se", se & ~e, _E_STATUS), ("e", e & ~se, _SE_STATUS)):
        status = data.loc[mask, status_c].astype(int)
        keep = status.ne(forbidden)
        status, b = status[keep], band[mask][keep]
        groups = [(None, status)] + [(int(k), v) for k, v in status.groupby(b) if k >= 0]
        for k, v in groups:
            if len(v):
                p = v.value_counts(normalize=True).sort_index()
                table[(kind, k)] = (p.index.to_numpy(dtype=int), p.to_numpy(dtype=float))
    return table


def draw_worker_status(column_names, data: pd.DataFrame, table: dict) -> pd.DataFrame:
    """Give each worker a job status drawn from `table` (learn_worker_status) for their kind and age band.

    Falls back to all ages of the kind when the band is unknown or not in the table; leaves the status as it is
    when the kind is not in the table at all. Uses numpy's global random state.
    """
    se_c, e_c, status_c = column_names[0], column_names[1], column_names[9]
    se, e = data[se_c].astype(bool), data[e_c].astype(bool)
    band = _age_band(column_names, data)
    data = data.copy()
    for kind, mask in (("se", se & ~e), ("e", e & ~se)):
        for k in sorted(band[mask].unique()):
            entry = table.get((kind, int(k))) or table.get((kind, None))
            if entry is None:
                continue
            rows = mask & band.eq(k)
            data.loc[rows, status_c] = np.random.choice(entry[0], size=int(rows.sum()), p=entry[1])
    return data


_KINDS = (0, 1, 2)  # work kind: 0 not working, 1 self-employed, 2 employee


def learn_work_kind(column_names, data: pd.DataFrame) -> dict:
    """P(not working, self-employed, employee | age band) in the training data.

    Returns {band: array of the 3 probabilities}; band None holds all ages. A person with both flags (none in the
    training data) counts as self-employed.
    """
    se, e = data[column_names[0]].astype(bool), data[column_names[1]].astype(bool)
    kind = pd.Series(np.select([se, e], [1, 2], 0), index=data.index)
    band = _age_band(column_names, data)
    shares = lambda k: k.value_counts(normalize=True).reindex(_KINDS, fill_value=0).to_numpy(dtype=float)
    table = {None: shares(kind)}
    for b, k in kind.groupby(band):
        if b >= 0:
            table[int(b)] = shares(k)
    return table


def _stochastic_round(x: float) -> int:
    """x rounded down or up at random, with the expected value x (numpy's global random state)"""
    f = np.floor(x)
    return int(f + (np.random.random() < x - f))


def assign_work_kind(column_names, data: pd.DataFrame, table: dict) -> pd.DataFrame:
    """Set the employed / self-employed flags so that, in each age band of the batch, the shares of self-employed,
    employees and non-workers are those of the training data (learn_work_kind).

    ADDED 2026-12-07. CTGAN draws the flags and the job status almost independently of each other and of age in the
    wider models (mc3, mc4, c3+, a1+, m2-m4): e.g. m3 drew 1.5% self-employed (training 5.0%), and 57% of people
    aged 65+ had a work flag (training 2.9%). repair_job_codes takes the flags as the truth, so the cohort was short
    of self-employed (0.92 of the census) and of working-age employees. Here the model only ranks who works: in each
    age band the self-employed are the rows with the most evidence for it (self-employed flag + status 1, ties at
    random), then employees from the rest (employee flag + status 2). Counts are rounded at random, so the
    expected shares are exact for any batch size. The hours, pay and income columns need no change: transform()
    fills them with real values for everybody and the rule's reverse_transform zeroes the ones that don't apply.
    Uses numpy's global random state. See docs/employment_job_code_repair.md.
    """
    se_c, e_c, status_c = column_names[0], column_names[1], column_names[9]
    data = data.copy()
    status = pd.to_numeric(data[status_c], errors="coerce")
    jitter = lambda: np.random.random(len(data)) * 0.5
    score_se = pd.Series(data[se_c].astype(bool).to_numpy() + status.eq(_SE_STATUS).to_numpy() + jitter(), index=data.index)
    score_e = pd.Series(data[e_c].astype(bool).to_numpy() + status.eq(_E_STATUS).to_numpy() + jitter(), index=data.index)
    band = _age_band(column_names, data)
    new_se = pd.Series(False, index=data.index)
    new_e = pd.Series(False, index=data.index)
    for b in band.unique():
        p = table.get(int(b), table[None])
        rows = band.index[band.eq(b)]
        n_se, n_e = _stochastic_round(p[1] * len(rows)), _stochastic_round(p[2] * len(rows))
        pick_se = score_se[rows].sort_values(ascending=False, kind="stable").index[:n_se]
        rest = rows.difference(pick_se)
        pick_e = score_e[rest].sort_values(ascending=False, kind="stable").index[:n_e]
        new_se[pick_se] = True
        new_e[pick_e] = True
    data[se_c] = new_se.to_numpy()
    data[e_c] = new_e.to_numpy()
    return data


class EmploymentConstraint(SingleTableProgrammableConstraint):
    """Employment / self-employment / not working consistency for one adult (MetaEmployment logic).

    Parameters
    ----------
    column_names
        employment columns in TARGET_ORDER (with the adult's postfix); the last one,
        income_person_second_job, is optional
    increments
        {column: increment}. The columns this constraint transforms (minutes, pay, self-employment income)
        can't also get an sdv FixedIncrements constraint: transform() replaces structural zeros with
        median + 1, which FixedIncrements rejects on fit. They are rounded to their increment here instead.
    """

    # smallest positive value in the training data (adults_corrected.csv), by column prefix. Nobody works
    # 1-59 minutes a week; rounding up to one 15-minute increment instead created such workers, and
    # cleanSyntheticData.R drops every household containing one (0 < hours_week_e < 1). A class attribute, so
    # models saved before it was added use it too.
    MIN_POSITIVE = {"minutes_person_employment": 60}

    def __init__(self, column_names, increments=None):
        self.column_names = list(column_names)
        self.has_second_job = len(self.column_names) == len(TARGET_ORDER)
        _parameter_check(self.column_names, TARGET_ORDER if self.has_second_job else TARGET_ORDER[:-1])
        self.increments = dict(increments or {})

    @property
    def _rule(self):
        return MetaEmployment if self.has_second_job else MetaEmploymentNoSecondJob

    def is_valid(self, data):
        return self._rule.is_valid(self.column_names, data)

    def transform(self, data):
        return self._rule.transform(self.column_names, data)

    def fit(self, data, metadata):
        # 2026-11-29: learn the job status of workers by age band, see draw_worker_status
        self.worker_status = learn_worker_status(self.column_names, data)
        # 2026-12-07: who works, by age band, see assign_work_kind
        self.work_kind = learn_work_kind(self.column_names, data)

    def reverse_transform(self, data):
        # ADDED 2026-12-07: the flags are set to the training shares by age band before the job codes are repaired.
        # Models fitted before have no table and keep the model's flags (trained_v4 models were given the table by
        # add_work_kind_tables.py, from the same training data).
        if getattr(self, "work_kind", None):
            data = assign_work_kind(self.column_names, data, self.work_kind)
        data = repair_job_codes(self.column_names, data)
        # FIXED 2026-11-29: repair_job_codes gives every worker status 1/2. In training 2.0% of adults are workers
        # with another status (e.g. 18% of students work), which the cohort counts as "other student/unemployed".
        # Models fitted from now on draw workers' status from the training distribution for their kind and age
        # band. Models saved before have no table and keep status 1/2.
        if getattr(self, "worker_status", None):
            data = draw_worker_status(self.column_names, data, self.worker_status)
        data = self._rule.reverse_transform(self.column_names, data)
        # FIXED 2026-11-27: only the columns that decide employment status (an employee's minutes and pay must be
        # > 0) are kept off zero. The rule used to apply to every rounded column, so near-zero second-job and
        # self-employment income, which may be 0 for a worker, piled up at one increment (77% / 21% of positive
        # values, training 1% / 2%).
        _status_cols = set(self.column_names[2:4])
        for _c, _inc in self.increments.items():
            _x = data[_c]
            _r = (_x / _inc).round() * _inc
            if _c in _status_cols:
                # never round a positive amount down to zero, that would flip the person's employment status;
                # positive amounts are at least the smallest positive value in the training data
                _floor = max(_inc, next((_v for _p, _v in self.MIN_POSITIVE.items() if _c.startswith(_p)), _inc))
                _r = _r.mask(_x.gt(0) & _r.lt(_floor), _floor)
            data[_c] = _r
        return data

    def get_updated_metadata(self, metadata):
        return metadata
