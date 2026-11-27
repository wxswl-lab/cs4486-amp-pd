"""Final AMP-PD weighted SMAPE+1 model, patient-fold validation and Kaggle entry point."""
import argparse
import importlib
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["patient_id", "visit_month"]
PARTS = ["updrs_1", "updrs_2", "updrs_3", "updrs_4"]
HORIZONS = (0, 6, 12, 24)
SCHEDULE = np.array([0, 6, 12, 18, 24, 36, 48, 60, 72, 84])
VISIT_PENALTY = np.array([0.5, 4, 1.5, 4, 1.5, 1.5, 2, 1, 1, 1])
ID_PATTERN = r"^(\d+)_(\d+)_(updrs_[1-4])_plus_(0|6|12|24)_months$"


def visit_log(visits, proteins):
    sampled = proteins[KEYS].drop_duplicates().assign(sampled=True)
    result = visits[KEYS].drop_duplicates().merge(
        sampled, on=KEYS, how="outer", validate="one_to_one")
    result["sampled"] = result["sampled"].eq(True)
    return result


def calendar_matrix(visits, patients):
    matrix = np.zeros((len(patients), len(SCHEDULE)), dtype=np.int8)
    months = pd.Index(SCHEDULE).get_indexer(visits.visit_month)
    ids = patients.get_indexer(visits.patient_id)
    ok = (months >= 0) & (ids >= 0)
    matrix[ids[ok], months[ok]] = 1 + visits.sampled.to_numpy(dtype=np.int8)[ok]
    return matrix



class WeightedSMAPE:
    def __init__(self, clinical, visits):
        if clinical.duplicated(KEYS).any():
            raise ValueError("Expected one clinical row per patient and month.")
        patients = pd.Index(sorted(clinical.patient_id.unique()))
        self.reference = calendar_matrix(visits, patients)
        self.months = np.sort(clinical.visit_month.unique())
        row = patients.get_indexer(clinical.patient_id)
        col = pd.Index(self.months).get_indexer(clinical.visit_month)
        self.loss = {}
        self.cache = {}
        for part in PARTS:
            y = clinical[part].to_numpy(dtype=float)
            observed = np.isfinite(y)
            if not observed.any():
                raise ValueError("Missing training labels for " + part)
            candidates = np.arange(int(y[observed].max()) + 1)
            table = np.zeros((len(patients), len(self.months), len(candidates)))
            actual = y[observed, None]
            table[row[observed], col[observed]] = (
                200.0 * np.abs(actual - candidates) / (actual + candidates + 2.0))
            self.loss[part] = table

    def risks(self, part, target_month):
        key = (part, target_month)
        if key not in self.cache:
            distance = np.abs(self.months - target_month) / 12.0
            distance += 3.0 * (self.months % 12 != target_month % 12)
            self.cache[key] = np.exp(-(distance - distance.min())) @ self.loss[part]
        return self.cache[key]

    def weights(self, origin, histories, first_seen, sampled_only):
        visible = SCHEDULE <= origin
        reference = self.reference[:, visible]
        current = histories[:, visible]
        if sampled_only:
            same_month = SCHEDULE[visible] == origin
            mismatch = ((current[:, None, same_month] == 2)
                        != (reference[None, :, same_month] == 2))
            return np.exp(-0.5 * mismatch.sum(axis=2))
        mismatch = (current[:, None, :] > 0) != (reference[None, :, :] > 0)
        known = SCHEDULE[visible] >= first_seen[:, None]
        penalty = VISIT_PENALTY[visible] + 1.5 * (SCHEDULE[visible] == origin)
        distance = (mismatch * known[:, None, :] * penalty).sum(axis=2)
        return np.exp(-(distance - distance.min(axis=1, keepdims=True)))


def load_api(data_dir):
    sys.path.insert(0, str(Path(data_dir).resolve()))
    modules = ["amp_pd_peptide", "amp_pd_peptide_310"]
    if sys.version_info[:2] == (3, 10):
        modules.reverse()
    failures = []
    for name in modules:
        try:
            return importlib.import_module(name).make_env
        except (ImportError, OSError, AttributeError) as exc:
            failures.append(str(exc))
    raise RuntimeError("Use the competition-compatible Kaggle runtime. "
                       + " / ".join(failures))

def load_inputs(data_dir):
    directory = Path(data_dir)
    clinical = pd.read_csv(directory / "train_clinical_data.csv", usecols=KEYS + PARTS)
    proteins = pd.read_csv(directory / "train_proteins.csv", usecols=KEYS + ["UniProt", "NPX"])
    peptides = pd.read_csv(directory / "train_peptides.csv",
                          usecols=KEYS + ["Peptide", "PeptideAbundance"])
    return clinical, proteins, peptides


class MarkerAxis:
    def __init__(self, measurements, marker, value, groups):
        self.marker = marker
        self.value = value
        scheduled = measurements[measurements.visit_month.isin(SCHEDULE)]
        panel = self.panel(scheduled)
        self.columns = panel.columns[panel.notna().mean() > 0.80]
        self.enabled = bool(len(self.columns)) and groups.nunique() > 1
        if not self.enabled:
            return
        raw = panel[self.columns].to_numpy(dtype=float)
        self.center = np.nanmedian(raw, axis=0)
        centered, usable = self.center_visits(raw)
        if not usable.any():
            self.enabled = False
            return
        centered = centered[usable]
        self.scale = np.maximum(np.nanmedian(np.abs(centered), axis=0) * 1.4826, 0.15)
        z = self.standardize(centered)
        ids = panel.index.get_level_values("patient_id")[usable]
        weight = 1.0 / ids.map(ids.value_counts()).to_numpy(dtype=float)
        weight /= weight.sum()
        y = groups.loc[ids].to_numpy(dtype=float)
        self.mean = weight @ z
        z -= self.mean
        gram = (z.T * weight) @ z
        gram.flat[::len(gram) + 1] += 3.0
        self.coef = np.linalg.solve(gram, (z.T * weight) @ (y - weight @ y))

    def panel(self, frame):
        table = frame.pivot_table(index=KEYS, columns=self.marker, values=self.value,
                                  aggfunc="mean")
        return np.log1p(table.where(table >= 0))

    def center_visits(self, raw):
        z = raw - self.center
        usable = np.isfinite(z).mean(axis=1) >= 0.5
        z[usable] -= np.nanmedian(z[usable], axis=1, keepdims=True)
        return z, usable

    def standardize(self, z):
        return np.nan_to_num(np.clip(z / self.scale, -3, 3))

    def score(self, frame):
        if not self.enabled or frame.empty:
            return pd.DataFrame(columns=KEYS + ["evidence"])
        table = self.panel(frame).reindex(columns=self.columns)
        z, usable = self.center_visits(table.to_numpy(dtype=float))
        if not usable.any():
            return pd.DataFrame(columns=KEYS + ["evidence"])
        evidence = (self.standardize(z[usable]) - self.mean) @ self.coef
        return table.index[usable].to_frame(index=False).assign(evidence=evidence)

def source_visits(test, proteins):
    visits = visit_log(test, proteins)
    asked = test[KEYS].drop_duplicates().assign(requested=True)
    joined = visits.merge(asked, on=KEYS, how="left", validate="one_to_one")
    joined["requested"] = joined.requested.eq(True)
    return joined


class SourceForecast:
    def __init__(self, clinical, proteins, peptides):
        visits = visit_log(clinical, proteins)
        self.base = WeightedSMAPE(clinical, visits)
        patients = pd.Index(sorted(clinical.patient_id.unique()))
        median = np.log1p(clinical.updrs_3).groupby(clinical.patient_id).median().reindex(patients)
        self.groups = pd.Series(np.where(median < np.log1p(20), 1.0, -1.0), index=patients)
        self.groups = self.groups.where(median.notna(), 0.0)
        self.protein = MarkerAxis(proteins, "UniProt", "NPX", self.groups)
        self.peptide = MarkerAxis(peptides, "Peptide", "PeptideAbundance", self.groups)
        visits = clinical[KEYS].drop_duplicates().assign(sampled=False)
        clinical_present = calendar_matrix(visits, patients) > 0
        self.clinical_schedule = clinical_present
        self.assay_only = (self.base.reference == 2) & ~clinical_present
        self.label_counts = {}
        for part in PARTS[:2]:
            table = clinical.pivot(index="patient_id", columns="visit_month", values=part)
            self.label_counts[part] = table.reindex(index=patients, columns=self.base.months).notna().to_numpy()

    def measure(self, proteins, peptides):
        a = self.protein.score(proteins).rename(columns={"evidence": "protein"})
        b = self.peptide.score(peptides).rename(columns={"evidence": "peptide"})
        if a.empty and b.empty:
            return pd.DataFrame(columns=KEYS + ["protein", "peptide"])
        if a.empty:
            return b.assign(protein=np.nan)
        if b.empty:
            return a.assign(peptide=np.nan)
        return a.merge(b, on=KEYS, how="outer", validate="one_to_one")

    def decision(self, part, target_month, weights):
        risk = weights @ self.base.risks(part, target_month)
        if part not in self.label_counts:
            return risk.argmin(axis=1)
        distance = np.abs(self.base.months - target_month) / 12.0
        distance += 3.0 * (self.base.months % 12 != target_month % 12)
        mass = weights @ (self.label_counts[part] @ np.exp(-(distance - distance.min())))
        mean_risk = risk / mass[:, None]
        relative = mean_risk - mean_risk.min(axis=1, keepdims=True)
        votes = np.exp(-relative / 1.3)
        scores = np.arange(votes.shape[1])
        return np.rint((votes @ scores) / votes.sum(axis=1)).astype(int)

    def clinic_probability(self, month, asked, observed, sample_only):
        if month < 6 or sample_only:
            return 0.0
        months = [6, 18] if month >= 18 else [6]
        cols = pd.Index(SCHEDULE).get_indexer(months)
        target = asked[:, 0]
        train = self.clinical_schedule[:, 0]
        n = int(target.sum())
        if n == 0 or not (observed[target, cols[0]] > 0).any():
            return 0.0
        codes = 2 ** np.arange(len(cols))
        observed_codes = asked[target][:, cols] @ codes
        actual = np.bincount(observed_codes, minlength=2 ** len(cols)) / n
        profiles = []
        for hypothesis in (self.base.reference > 0, self.clinical_schedule):
            ref_codes = hypothesis[train][:, cols] @ codes
            counts = np.bincount(ref_codes, minlength=len(actual)).astype(float) + 0.5
            profiles.append(counts / counts.sum())
        clinic_fraction = np.array([0.0, 0.5, 1.0])
        rates = ((1.0 - clinic_fraction[:, None]) * profiles[0]
                 + clinic_fraction[:, None] * profiles[1])
        log_prob = np.log([0.7, 0.1, 0.2]) + min(n, 60) * (np.log(rates) @ actual)
        prob = np.exp(log_prob - log_prob.max())
        prob /= prob.sum()
        if prob[0] > 0.75:
            return 0.0
        return float(clinic_fraction @ prob)

    def predict(self, requests, visits, measurements):
        out = np.empty(len(requests), dtype=int)
        if requests.empty:
            return out
        patients = pd.Index(visits.patient_id.unique())
        records = calendar_matrix(visits, patients)
        requested = calendar_matrix(visits[visits.requested], patients) > 0
        first = visits.groupby("patient_id").visit_month.min().reindex(patients).to_numpy()
        first_unsampled = visits.loc[~visits.sampled, "visit_month"].min()
        panels = measurements[measurements.visit_month.isin(SCHEDULE)]
        for month, rows in requests.reset_index(drop=True).groupby("visit_month"):
            active = pd.Index(rows.patient_id.unique())
            idx = patients.get_indexer(active)
            if (idx < 0).any() or (first[idx] > month).any():
                raise ValueError("No visible visit for a requested patient.")
            sparse = pd.isna(first_unsampled) or month < first_unsampled
            visible = SCHEDULE <= month
            history = records[idx]
            direct = (history[:, visible] == 1).astype(float)
            assay_mismatch = direct @ self.assay_only[:, visible].T
            alpha = self.clinic_probability(month, requested, records, sparse)
            if not sparse and ((records[:, visible] > 0) & ~requested[:, visible]).any():
                alpha = 1.0
            if alpha:
                asked = requested[idx][:, visible]
                ref = self.clinical_schedule[:, visible]
                known = SCHEDULE[visible] >= first[idx, None]
                mismatch = (asked[:, None, :] != ref[None, :, :]) & known[:, None, :]
                penalty = VISIT_PENALTY[visible] + 1.5 * (SCHEDULE[visible] == month)
                clinic_distance = mismatch @ penalty
                union_mismatch = ((history[:, None, visible] > 0)
                                  != (self.base.reference[:, visible][None, :, :] > 0))
                union_distance = (union_mismatch & known[:, None, :]) @ penalty
                offset = np.minimum(clinic_distance.min(axis=1, keepdims=True),
                                    union_distance.min(axis=1, keepdims=True))
                clinic_weight = np.exp(offset - clinic_distance)
                union_weight = np.exp(offset - union_distance - 2.0 * assay_mismatch)
                w = (1.0 - alpha) * union_weight + alpha * clinic_weight
            else:
                w = self.base.weights(month, history, first[idx], sparse)
                w *= np.exp(-2.0 * assay_mismatch)
            past = panels[panels.visit_month <= month]
            if not past.empty:
                signals = past.groupby("patient_id")[["protein", "peptide"]].mean()
                signal = signals.reindex(active).fillna(0).to_numpy(dtype=float).mean(axis=1)
                w *= np.exp(np.clip(signal[:, None] * self.groups.to_numpy(), -1.5, 1.5))
            for (part, horizon), group in rows.groupby(["part", "horizon"]):
                scores = self.decision(part, month + horizon, w)
                out[group.index] = scores[active.get_indexer(group.patient_id)]
        return out

class SourceSubmission:
    def __init__(self, model):
        self.model = model
        self.visits = None
        self.measurements = None

    def predict_batch(self, test, peptides, proteins, template):
        current = source_visits(test, proteins)
        self.visits = (current if self.visits is None else
                       pd.concat([self.visits, current]).groupby(KEYS, as_index=False)[["sampled", "requested"]].max())
        panels = self.model.measure(proteins, peptides)
        if self.measurements is None or self.measurements.empty:
            self.measurements = panels
        elif not panels.empty:
            self.measurements = pd.concat([self.measurements, panels]).groupby(KEYS, as_index=False).last()
        req = template.prediction_id.str.extract(ID_PATTERN)
        if req.isna().any().any():
            raise ValueError("Unexpected prediction_id in template.")
        req.columns = KEYS + ["part", "horizon"]
        req[KEYS + ["horizon"]] = req[KEYS + ["horizon"]].astype(int)
        return template.assign(rating=self.model.predict(req, self.visits, self.measurements))


def submit_v6(data_dir):
    make_env = load_api(data_dir)
    predictor = SourceSubmission(SourceForecast(*load_inputs(data_dir)))
    env = make_env()
    for test, peptides, proteins, template in env.iter_test():
        env.predict(predictor.predict_batch(test, peptides, proteins, template))


def validation_requests(clinical, asked):
    origins = asked[KEYS]
    forecasts = pd.concat([origins.assign(horizon=h, target_month=origins.visit_month + h)
                           for h in HORIZONS], ignore_index=True)
    labels = clinical.rename(columns={"visit_month": "target_month"})
    scored = forecasts.merge(labels, on=["patient_id", "target_month"], validate="many_to_one")
    return scored.melt(id_vars=KEYS + ["horizon"], value_vars=PARTS,
                       var_name="part", value_name="y").dropna(subset=["y"])


SCENARIOS = ("union", "filtered", "separate", "half", "sparse")


def patient_folds(clinical, fold_file):
    patients = sorted(map(int, clinical.patient_id.unique()))
    if fold_file is None:
        random.Random(4486).shuffle(patients)
        folds = pd.Series([i % 5 + 1 for i in range(len(patients))],
                          index=pd.Index(patients, name="patient_id"), name="validation_fold")
    else:
        folds = pd.read_csv(fold_file).set_index("patient_id")["validation_fold"]
    if (not folds.index.is_unique or set(folds.index) != set(patients)
            or set(folds) != set(range(1, 6))):
        raise ValueError("The fold file must assign each training patient to exactly one of folds 1-5.")
    return folds.sort_index()


def scheduled_union(clinical, proteins):
    visits = visit_log(clinical, proteins)
    return visits.loc[visits.visit_month.isin(SCHEDULE)]


def replay_inputs(clinical, proteins, peptides, scenario):
    asked = clinical.loc[clinical.visit_month.isin(SCHEDULE), KEYS]
    if scenario in ("union", "half", "sparse"):
        union = scheduled_union(clinical, proteins)
        if scenario == "union":
            asked = union[KEYS]
        elif scenario == "half":
            mixed_ids = np.random.default_rng(123).permutation(clinical.patient_id.unique())[::2]
            asked = pd.concat([asked, union.loc[union.patient_id.isin(mixed_ids), KEYS]]).drop_duplicates()
        else:
            asked = union.loc[union.sampled, KEYS]
    if scenario == "separate":
        proteins = proteins.loc[proteins.visit_month.isin(SCHEDULE)]
        peptides = peptides.loc[peptides.visit_month.isin(SCHEDULE)]
    else:
        proteins = proteins.merge(asked, on=KEYS, validate="many_to_one")
        peptides = peptides.merge(asked, on=KEYS, validate="many_to_one")
    return asked, proteins, peptides


def score_forecasts(requests, ratings, scenario, fold):
    scores = requests[["part", "horizon"]].rename(columns={"part": "target"}).copy()
    scores["error"] = 200 * (requests.y - ratings).abs() / (requests.y + ratings + 2)
    return (scores.groupby(["target", "horizon"], as_index=False)
            .agg(n=("error", "size"), error=("error", "sum"))
            .assign(scenario=scenario, fold=fold, model="SMAPE+1"))


def run(data_dir, out, fold_file=None, scenario="union"):
    scenarios = SCENARIOS if scenario == "all" else (scenario,)
    if any(name not in SCENARIOS for name in scenarios):
        raise ValueError(f"Unknown input scenario: {scenario}")
    tables = load_inputs(data_dir)
    folds = patient_folds(tables[0], fold_file)
    details = []
    baseline_n, baseline_error = 0, 0.0
    for fold in range(1, 6):
        train = [t.loc[t.patient_id.map(folds).ne(fold)] for t in tables]
        valid = [t.loc[t.patient_id.map(folds).eq(fold)] for t in tables]
        model = SourceForecast(*train)
        clinical = valid[0]
        for name in scenarios:
            asked, proteins, peptides = replay_inputs(*valid, name)
            visits = source_visits(asked, proteins)
            markers = model.measure(proteins, peptides)
            q = validation_requests(clinical, asked).reset_index(drop=True)
            ratings = model.predict(q, visits, markers)
            detail = score_forecasts(q, ratings, name, fold)
            details.append(detail)
            print(f"{name}, fold {fold}: {len(q)} forecasts, SMAPE+1 {detail.error.sum() / len(q):.4f}",
                  flush=True)
            if name == "union":
                train_requests = validation_requests(train[0], scheduled_union(train[0], train[1]))
                medians = train_requests.groupby(["part", "horizon"]).y.median()
                predictions = medians.reindex(pd.MultiIndex.from_frame(q[["part", "horizon"]])).to_numpy()
                if not np.isfinite(predictions).all():
                    raise ValueError("The median baseline is missing a component-horizon group.")
                baseline_n += len(q)
                baseline_error += (200 * (q.y - predictions).abs() / (q.y + predictions + 2)).sum()

    all_details = pd.concat(details, ignore_index=True)
    by_fold = (all_details.groupby(["scenario", "fold"], sort=False, as_index=False)[["n", "error"]]
               .sum())
    by_fold["patients"] = by_fold.fold.map(folds.value_counts())
    by_fold["smape_plus_1"] = by_fold.error / by_fold.n
    final = by_fold.groupby("scenario", sort=False, as_index=False)[["n", "error"]].sum()
    final["smape_plus_1"] = final.pop("error") / final.n
    final.insert(0, "model", "SMAPE+1")
    comparison = final.copy()
    if baseline_n:
        median_row = pd.DataFrame([{"model": "Median baseline", "scenario": "union",
                                    "n": baseline_n, "smape_plus_1": baseline_error / baseline_n}])
        comparison = pd.concat([median_row, comparison], ignore_index=True)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    final.to_csv(out / "final_model_result.csv", index=False, float_format="%.6f", lineterminator="\n")
    comparison.to_csv(out / "cv_summary.csv", index=False, float_format="%.6f", lineterminator="\n")
    fold_scores = by_fold.set_index(["scenario", "fold"]).reindex(
        pd.MultiIndex.from_product([scenarios, range(1, 6)], names=["scenario", "fold"]))
    fold_scores[["patients", "n", "smape_plus_1"]].to_csv(out / "followup_cv_summary.csv", float_format="%.6f", lineterminator="\n")
    (all_details[["model", "scenario", "fold", "target", "horizon", "n", "error"]]
     .to_csv(out / "final_model_breakdown.csv", index=False, float_format="%.10f", lineterminator="\n"))
    folds.to_csv(out / "patient_folds.csv", lineterminator="\n")
    print(final.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return final


def main():
    parser = argparse.ArgumentParser(description="Evaluate the final SMAPE+1 model or run the Kaggle API.")
    parser.add_argument("data", type=Path, help="Official AMP-PD competition data directory")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().with_name("results"))
    local_folds = Path(__file__).resolve().with_name("patient_folds.csv")
    parser.add_argument("--folds", type=Path, default=local_folds if local_folds.is_file() else None,
                        help="Optional patient-fold CSV. The default reconstructs the seed-4486 split.")
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="union")
    parser.add_argument("--submit", action="store_true", help="Run in the competition-compatible Kaggle runtime.")
    args = parser.parse_args()
    if args.submit:
        submit_v6(args.data)
    else:
        run(args.data, args.out, args.folds, args.scenario)


if __name__ == "__main__":
    main()
