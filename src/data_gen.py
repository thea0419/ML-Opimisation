"""Synthetic demand-history generator.

Produces a demand-lines table that mirrors, in generic form, the schema of a
cloud resource-demand planning dataset:

    region, az, service_type, resource_type, business_l1, unit,
    resource_quantity (target), week, plan_version

All names are invented generics (Region-A, AZ-1, compute, Business-1, ...).
No real company data or identifiers are used anywhere.

Series patterns intentionally include the hard cases a forecaster must handle:
  * upward / flat / downward trends
  * quarterly planning-cycle seasonality (ramp within quarter, quarter-end
    spike) plus annual seasonality
  * multiplicative noise
  * intermittent series (many zero weeks)
  * one-off project spikes (outliers)
  * cold-start series that begin mid-way through the history
  * multiple plan versions per period (v1, v2, final) so that
    dedupe-to-final-version is a real preprocessing step

Deterministic: fixed seed -> identical output on every run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
N_WEEKS = 156  # 3 years of weekly data
START = pd.Timestamp("2023-01-02")  # a Monday

REGIONS = ["Region-A", "Region-B", "Region-C", "Region-D"]
AZS = ["AZ-1", "AZ-2", "AZ-3"]
# service_type -> (unit, [resource types])
SERVICES = {
    "compute": ("cores", ["compute-small", "compute-medium", "compute-large"]),
    "object-storage": ("TB", ["storage-standard", "storage-archive"]),
    "block-storage": ("TB", ["storage-ssd", "storage-hdd"]),
}
BUSINESSES = ["Business-1", "Business-2", "Business-3", "Business-4"]


def _series_keys(rng: np.random.Generator, n_series: int) -> list[dict]:
    combos = []
    for region in REGIONS:
        for az in AZS:
            for svc, (unit, rtypes) in SERVICES.items():
                for rt in rtypes:
                    for biz in BUSINESSES:
                        combos.append(
                            dict(region=region, az=az, service_type=svc,
                                 resource_type=rt, business_l1=biz, unit=unit)
                        )
    idx = rng.choice(len(combos), size=min(n_series, len(combos)), replace=False)
    return [combos[i] for i in sorted(idx)]


def generate(n_series: int = 320, n_weeks: int = N_WEEKS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(START, periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks)
    week_of_quarter = (weeks.isocalendar().week.to_numpy() - 1) % 13 + 1

    rows = []
    for key in _series_keys(rng, n_series):
        base = float(rng.lognormal(mean=6.0, sigma=1.1))          # level
        trend = float(rng.normal(0.0015, 0.002))                   # weekly drift
        annual_amp = float(rng.uniform(0.05, 0.30))
        annual_phase = float(rng.uniform(0, 2 * np.pi))
        q_amp = float(rng.uniform(0.10, 0.45))                     # planning-cycle amp
        noise_sd = float(rng.uniform(0.08, 0.30))
        intermittent = rng.random() < 0.30
        p_demand = float(rng.uniform(0.25, 0.65)) if intermittent else 1.0
        cold_start = int(rng.integers(40, 100)) if rng.random() < 0.15 else 0

        annual = 1.0 + annual_amp * np.sin(2 * np.pi * t / 52.0 + annual_phase)
        # planning-cycle: ramp across the quarter, spike in final 2 weeks
        q_cycle = 1.0 + q_amp * (week_of_quarter - 1) / 12.0
        q_cycle = np.where(week_of_quarter >= 12, q_cycle * 1.35, q_cycle)
        level = base * (1.0 + trend) ** t * annual * q_cycle
        y = level * rng.lognormal(mean=0.0, sigma=noise_sd, size=n_weeks)

        if intermittent:
            occurs = rng.random(n_weeks) < p_demand
            y = np.where(occurs, y / max(p_demand, 0.05) * p_demand, 0.0)
            y = np.where(occurs, y, 0.0)
        # one-off project spikes
        n_spikes = int(rng.integers(0, 4))
        if n_spikes:
            spike_idx = rng.choice(n_weeks, size=n_spikes, replace=False)
            y[spike_idx] *= rng.uniform(2.5, 5.0, size=n_spikes)
        y = np.round(np.maximum(y, 0.0), 1)

        for i in range(cold_start, n_weeks):
            final_val = float(y[i])
            # plan versions: 1-3 versions per period, earlier ones are noisy
            n_versions = int(rng.integers(1, 4))
            for v in range(1, n_versions + 1):
                is_final = v == n_versions
                val = final_val if is_final else round(final_val * float(rng.uniform(0.75, 1.25)), 1)
                rows.append({**key, "week": weeks[i], "resource_quantity": val,
                             "plan_version": "final" if is_final else f"v{v}",
                             "version_seq": v})
    df = pd.DataFrame(rows)
    return df.sort_values(["region", "az", "service_type", "resource_type",
                             "business_l1", "week", "version_seq"]).reset_index(drop=True)


def main() -> None:
    df = generate()
    out = "outputs/raw_demand.csv"
    df.to_csv(out, index=False)
    n_series = df.groupby(["region", "az", "service_type", "resource_type",
                             "business_l1"]).ngroups
    print(f"wrote {out}: {len(df):,} rows, {n_series} series, "
          f"{df['week'].min().date()} .. {df['week'].max().date()}")


if __name__ == "__main__":
    main()
