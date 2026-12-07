"""Build the two HW4 tables offline. Requires numpy, pandas and pyarrow."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def standard(x):
    return np.clip((x - x.mean()) / max(x.std(), 1e-6), -3, 3)


def filing_profile(rows, date):
    # Only public registrations in the two years preceding this listing.
    age = (pd.Timestamp(date) - pd.to_datetime(rows.filing_date)).dt.days
    rows = rows[(age > 0) & (age <= 730)]
    if rows.empty:
        return np.zeros(4), set()
    name = rows.iloc[-1].company_name.lower()
    terms = {word for word in re.findall('[a-z]+', name)
             if len(word) >= 4 and word not in {'corp', 'group', 'holdings',
                 'holding', 'incorporated', 'limited', 'international'}}
    return np.array([2 * rows.form.str.startswith('F').any(),
                     np.log1p(len(rows)) / 0.8,
                     np.log1p(age.loc[rows.index].max()) / 1.3, 1.]), terms


def build(data, external, cutoff):
    companies = pd.read_csv(data / 'companies.csv').set_index('stock_id').sort_index()
    managers = pd.read_csv(data / 'manager_info.csv').manager_id.sort_values()
    filings = pd.read_csv(data / 'filings.csv').query('filing_date <= @cutoff')
    positions = pd.read_csv(data / 'holdings.csv').query('filing_date <= @cutoff')
    reg = pd.read_parquet(external).sort_values(['filing_date', 'accession'])
    m, s = len(managers), len(companies)
    exposure = np.zeros((m, s))
    weight = np.zeros((m, s))
    value = np.zeros(m)
    known = np.zeros(m)
    listing = companies.listing_date.fillna('1900-01-01')
    quarters = sorted(filings.quarter_end.unique())
    for k, q in enumerate(quarters):
        factor = 0.65 ** (len(quarters) - 1 - k)
        reported = managers.isin(filings.loc[filings.quarter_end == q, 'manager_id']).to_numpy()
        subset = positions[positions.quarter_end == q]
        matrix = subset.pivot(index='manager_id', columns='stock_id', values='value_usd')
        matrix = matrix.reindex(index=managers, columns=companies.index)
        eligible = reported[:, None] & (listing <= q).to_numpy()[None, :]
        exposure += factor * (matrix.notna().to_numpy() & eligible)
        weight += factor * eligible
        value += factor * np.log1p(matrix.fillna(0).sum(axis=1).to_numpy()) * reported
        known += factor * reported
    held = np.divide(exposure, weight, out=np.zeros_like(weight), where=weight > 0)
    observed = weight > 0
    popularity = held.sum(axis=0) / np.maximum(observed.sum(axis=0), 1)
    established = companies.status.eq('established').to_numpy()
    historical = (~established) & observed.any(axis=0)
    signal = (held - popularity) * observed / np.sqrt(popularity + 0.035)
    # Equalize the scale of the two cohorts without letting one rare holder dominate.
    signal[:, historical] *= 1.6
    left, singular, right = np.linalg.svd(signal, full_matrices=False)
    # Canonical signs make the coordinates reproducible across SVD implementations.
    signs = np.sign(right[:12, :][np.arange(12), np.argmax(abs(right[:12]), axis=1)])
    latent = unit(left[:, :12] * np.sqrt(singular[:12]) * signs)
    breadth = standard(held[:, established].sum(axis=1))
    size = standard(np.divide(value, known, out=np.zeros(m), where=known > 0))
    appetite = standard(np.log1p(held[:, historical].sum(axis=1)))
    traits = np.column_stack((latent, breadth / 3, size / 3, appetite / 3))
    # The final coordinate gives each investor exactly the same norm.
    investor = np.column_stack((traits, np.sqrt(np.maximum(0, 4.1 - (traits**2).sum(1)))))
    investor = unit(investor)
    ridge = np.linalg.solve(investor.T @ investor + 1.5 * np.eye(16), investor.T)
    profiles = {}
    for j in np.flatnonzero(~established):
        date = listing.iloc[j]
        # At historical origins, future IPOs are scored separately at their own
        # pre-listing information horizon; they never enter any fitted transform.
        profiles[j] = filing_profile(reg[reg.stock_id == companies.index[j]], date)
    warm = (ridge @ signal).T
    learned = np.flatnonzero(historical & (popularity > 0))
    stocks = np.zeros((s, 16))
    for j in range(s):
        if established[j]:
            stocks[j] = warm[j]
            continue
        x, words = profiles[j]
        candidates = learned[learned != j]
        prior = np.zeros(16)
        prior[12:15] = [0.30, 0.45, 1.35]
        if len(candidates):
            weights = []
            for other in candidates:
                y, tokens = profiles[other]
                overlap = len(words & tokens) / max(1, len(words | tokens))
                weights.append(np.exp(-0.5 * np.sum((x - y)**2)) * (1 + 8 * overlap))
            weights = np.array(weights)
            prior += 1.8 * (weights @ unit(warm[candidates])) / (weights.sum() + 1)
        count = held[:, j].sum()
        stocks[j] = count / (count + 4) * unit(warm[j]) + 4 / (count + 4) * unit(prior)
    return companies.index, managers, unit(stocks), investor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    stock_ids, manager_ids, stocks, investors = build(
        args.data, Path(__file__).with_name('external.parquet'), '2026-03-02')
    args.output.mkdir(parents=True, exist_ok=True)
    for name, ids, vectors in [('stocks', stock_ids, stocks), ('managers', manager_ids, investors)]:
        table = pd.DataFrame(vectors, index=ids, columns=[f'd{i}' for i in range(1, 17)])
        table.to_csv(args.output / f'{name}.csv', float_format='%.10f')


if __name__ == '__main__':
    main()
