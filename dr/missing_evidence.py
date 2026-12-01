"""Supervised, detector-specific observation model; no image restoration or invented lesions."""
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

QUALITY_FEATURES = ("green_mean", "green_std", "laplacian_log_variance", "gradient_mean", "field_fraction")


def posterior_moments(observed, sensitivity, burden, false_positive_rate):
    k,q,lam,mu = np.broadcast_arrays(*[np.asarray(x,dtype=float) for x in
                                     (observed,sensitivity,burden,false_positive_rate)])
    if not all(np.isfinite(x).all() for x in (k,q,lam,mu)):
        raise ValueError("Observation model inputs must be finite")
    if (np.any(k<0) or np.any(k!=np.floor(k)) or np.any((q<0)|(q>1)) or
            np.any(lam<0) or np.any(mu<0)):
        raise ValueError("Invalid counts, detection probability or intensity")
    intensity = q*lam+mu
    if np.any((intensity==0)&(k>0)):
        raise ValueError("Positive observed count has zero likelihood under the supplied model")
    pi = np.divide(q*lam,intensity,out=np.zeros_like(intensity),where=intensity>0)
    missing = (1-q)*lam
    return dict(expected_count=k*pi+missing,expected_missing=missing,
                count_variance=k*pi*(1-pi)+missing)


def validate_table(table):
    required = {"patient","image","variant","lesion","split","annotated","detected","false_positives",
                *QUALITY_FEATURES}
    if required-set(table):
        raise ValueError(f"Missing observation columns: {sorted(required-set(table))}")
    if table.empty or table[list(required)].isna().any().any():
        raise ValueError("Empty observations or missing values")
    if not set(table.split).issubset({"fit","cal","test"}):
        raise ValueError("Observation roles must be fit/cal/test")
    for key in ("patient","image"):
        if table.groupby(key).split.nunique().max()>1:
            raise ValueError(f"{key} crosses observation roles")
    if table.duplicated(["image","variant","lesion"]).any():
        raise ValueError("Duplicate image/variant/lesion observation")
    nums = table[["annotated","detected","false_positives"]].to_numpy(float)
    if not np.isfinite(nums).all() or (nums<0).any() or (nums!=np.floor(nums)).any():
        raise ValueError("Expected nonnegative integer annotation/detection counts")
    if (table.detected>table.annotated).any():
        raise ValueError("Detected count exceeds reference count")
    if not np.isfinite(table[list(QUALITY_FEATURES)].to_numpy(float)).all():
        raise ValueError("Nonfinite quality features")


def image_weights(rows):
    # Each patient has equal total weight regardless of eye/view counts.
    return (1/rows.groupby("patient").patient.transform("size")).to_numpy(float)


def fit_binomial(x, hits, trials, weights):
    take = trials>0
    x,hits,trials,weights = x[take],hits[take],trials[take],weights[take]
    if not len(x):
        raise ValueError("Detectability needs annotated positive lesions in fit patients")
    fraction = hits/trials
    w = np.r_[weights*fraction,weights*(1-fraction)]
    xx = np.r_[x,x]
    yy = np.r_[np.ones(len(x)),np.zeros(len(x))]
    active = w>0
    if np.unique(yy[active]).size<2:
        return float((hits.sum()+.5)/(trials.sum()+1))
    model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=0))
    model.fit(xx[active],yy[active],logisticregression__sample_weight=w[active]*len(weights)/weights.sum())
    return model


def probability(model, x):
    return np.full(len(x),model) if np.isscalar(model) else model.predict_proba(x)[:,1]


class MissingEvidenceModel:
    """Image-level MVP: separate q by lesion, empirical count prior, quality-dependent FP rate.

    Poisson thinning is an assumption, not a calibrated clinical count guarantee.
    The count prior never consumes the observed count or test annotations.
    """
    def fit(self, fit, cal):
        self.models = {}
        if set(fit.patient)&set(cal.patient) or set(fit.image)&set(cal.image):
            raise ValueError("Fit and calibration patients/images overlap")
        for lesion, rows in fit.groupby("lesion",sort=True):
            x = rows[list(QUALITY_FEATURES)].to_numpy(float)
            w = image_weights(rows)
            q = fit_binomial(x,rows.detected.to_numpy(),rows.annotated.to_numpy(),w)
            fp = rows.false_positives.to_numpy(float)
            if np.all(fp==0):
                mu = 0.
            else:
                mu = make_pipeline(StandardScaler(),PoissonRegressor(alpha=1,max_iter=2000))
                mu.fit(x,fp,poissonregressor__sample_weight=w)
            burden = float(np.average(rows.annotated,weights=w))
            calibrated = None
            calibration = cal[(cal.lesion==lesion)&(cal.annotated>0)]
            if len(calibration):
                raw = probability(q,calibration[list(QUALITY_FEATURES)].to_numpy(float))
                calibrated = fit_binomial(logit(raw.clip(1e-6,1-1e-6))[:,None],
                    calibration.detected.to_numpy(),calibration.annotated.to_numpy(),image_weights(calibration))
            self.models[lesion] = dict(q=q,calibrator=calibrated,mu=mu,burden=burden)
        if not self.models:
            raise ValueError("No fitted lesion observation models")
        return self

    def predict(self, rows):
        result = rows[["patient","image","variant","lesion","split"]].copy()
        for name in ("q","burden_prior","fp_intensity","observed","expected_count","expected_missing","count_variance"):
            result[name] = np.nan
        for lesion, group in rows.groupby("lesion",sort=False):
            if lesion not in self.models:
                raise ValueError(f"No fit supervision for lesion {lesion}")
            state = self.models[lesion]
            x = group[list(QUALITY_FEATURES)].to_numpy(float)
            q = probability(state["q"],x)
            if state["calibrator"] is not None:
                q = probability(state["calibrator"],logit(q.clip(1e-6,1-1e-6))[:,None])
            mu = np.full(len(group),state["mu"]) if np.isscalar(state["mu"]) else state["mu"].predict(x)
            # Observed is a model output; labels must not be needed at inference.
            k = group.observed.to_numpy(float)
            moments = posterior_moments(k,q,state["burden"],mu)
            result.loc[group.index,"q"] = q
            result.loc[group.index,"burden_prior"] = state["burden"]
            result.loc[group.index,"fp_intensity"] = mu
            result.loc[group.index,"observed"] = k
            for name,value in moments.items():
                result.loc[group.index,name] = value
        return result
