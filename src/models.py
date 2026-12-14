"""Model and Resampling Pipeline Builder with extensible Plug-and-Play Registry."""

import logging
from typing import Dict, Any, Optional, Callable, Union
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import (
    RandomUnderSampler,
    NearMiss,
    TomekLinks,
    EditedNearestNeighbours,
)
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.ensemble import BalancedRandomForestClassifier

from sklearn.ensemble import RandomForestClassifier

from src.config import RANDOM_STATE, DEFAULT_SAMPLING_STRATEGY

logger = logging.getLogger(__name__)

# Registry dictionaries for plug-and-play extensions
RESAMPLER_REGISTRY: Dict[str, Callable[..., Any]] = {}
CLASSIFIER_REGISTRY: Dict[str, Callable[..., Any]] = {}


def register_resampler(name: str):
    """Decorator to register a new resampling technique."""
    def decorator(fn: Callable[..., Any]):
        RESAMPLER_REGISTRY[name.lower()] = fn
        return fn
    return decorator


def register_classifier(name: str):
    """Decorator to register a new classifier."""
    def decorator(fn: Callable[..., Any]):
        CLASSIFIER_REGISTRY[name.lower()] = fn
        return fn
    return decorator


# ---------------------------------------------------------
# Built-in Resamplers (Plug-and-Play)
# ---------------------------------------------------------

@register_resampler("none")
@register_resampler("baseline")
def get_baseline_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """No resampling applied (baseline)."""
    return None


@register_resampler("class_weight_balanced")
def get_class_weight_balanced_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Algorithm-level imbalance handling placeholder (no data-level resampling)."""
    return None


@register_resampler("balanced_rf")
def get_balanced_rf_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Ensemble-level imbalance handling placeholder (BalancedRandomForestClassifier)."""
    return None


@register_resampler("threshold_moving")
def get_threshold_moving_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Post-processing threshold tuning placeholder (no data-level resampling)."""
    return None


@register_resampler("rus")
@register_resampler("random_undersampling")
def get_random_undersampler(random_state: int = RANDOM_STATE, **kwargs):
    """Random Under-Sampling to balance class distribution."""
    return RandomUnderSampler(random_state=random_state, **kwargs)


@register_resampler("nearmiss")
def get_nearmiss_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """NearMiss under-sampling (v1 by default) selecting majority samples closest to minority."""
    kwargs.setdefault("version", 1)
    kwargs.setdefault("n_jobs", -1)
    return NearMiss(**kwargs)


@register_resampler("smote")
def get_smote_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Synthetic Minority Over-sampling Technique (SMOTE)."""
    return SMOTE(random_state=random_state, **kwargs)


@register_resampler("adasyn")
def get_adasyn_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Adaptive Synthetic (ADASYN) sampling focusing on harder minority examples."""
    if "k_neighbors" in kwargs and "n_neighbors" not in kwargs:
        kwargs["n_neighbors"] = kwargs.pop("k_neighbors")
    return ADASYN(random_state=random_state, **kwargs)


@register_resampler("borderline_smote")
def get_borderline_smote_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Borderline-SMOTE focusing on borderline minority samples."""
    return BorderlineSMOTE(random_state=random_state, **kwargs)


@register_resampler("smote_tomek")
def get_smote_tomek_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Hybrid combination of SMOTE oversampling and Tomek Links cleaning on all classes."""
    kwargs.setdefault("tomek", TomekLinks(sampling_strategy="all", n_jobs=-1))
    return SMOTETomek(random_state=random_state, **kwargs)


@register_resampler("smote_enn")
def get_smote_enn_resampler(random_state: int = RANDOM_STATE, **kwargs):
    """Hybrid combination of SMOTE oversampling and Edited Nearest Neighbours cleaning."""
    kwargs.setdefault("enn", EditedNearestNeighbours(sampling_strategy="all", n_jobs=-1))
    return SMOTEENN(random_state=random_state, **kwargs)


# ---------------------------------------------------------
# Built-in Fixed Classifier (Random Forest)
# ---------------------------------------------------------

@register_classifier("random_forest")
@register_classifier("rf")
def get_random_forest(random_state: int = RANDOM_STATE, **kwargs):
    """Fixed Random Forest Classifier."""
    params = {
        "n_estimators": 100,
        "max_depth": 14,
        "random_state": random_state,
        "n_jobs": -1,
    }
    params.update(kwargs)
    return RandomForestClassifier(**params)


# ---------------------------------------------------------
# Pipeline Factory
# ---------------------------------------------------------

def build_fraud_pipeline(
    resampler_name: str = "none",
    classifier_name: str = "random_forest",
    resampler_params: Optional[Dict[str, Any]] = None,
    classifier_params: Optional[Dict[str, Any]] = None,
    sampling_strategy: Optional[Union[float, str]] = DEFAULT_SAMPLING_STRATEGY,
    preprocessor: Optional[Any] = None,
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """Build an imblearn Pipeline coupling optional preprocessing, resampling, and classification.

    Resampling (and optional preprocessing) only triggers during fit() on train data,
    ensuring NO data leakage. During predict(), only transform + classifier inference run.
    """
    resampler_params = dict(resampler_params or {})
    classifier_params = dict(classifier_params or {})

    r_key = resampler_name.lower()
    c_key = classifier_name.lower()

    if r_key not in RESAMPLER_REGISTRY:
        raise ValueError(
            f"Unknown resampler: '{resampler_name}'. Available: {list(RESAMPLER_REGISTRY.keys())}"
        )
    if c_key not in CLASSIFIER_REGISTRY:
        raise ValueError(
            f"Unknown classifier: '{classifier_name}'. Available: {list(CLASSIFIER_REGISTRY.keys())}"
        )

    if r_key not in ("none", "baseline", "class_weight_balanced", "balanced_rf", "threshold_moving"):
        if sampling_strategy is not None and "sampling_strategy" not in resampler_params:
            resampler_params["sampling_strategy"] = sampling_strategy

    if r_key == "class_weight_balanced":
        if c_key in ("random_forest", "rf"):
            classifier_params.setdefault("class_weight", "balanced")

    resampler = RESAMPLER_REGISTRY[r_key](random_state=random_state, **resampler_params)
    if r_key == "balanced_rf":
        brf_params = {
            "n_estimators": 100,
            "max_depth": 14,
            "random_state": random_state,
            "n_jobs": -1,
        }
        brf_params.update(classifier_params)
        classifier = BalancedRandomForestClassifier(**brf_params)
    else:
        classifier = CLASSIFIER_REGISTRY[c_key](random_state=random_state, **classifier_params)

    steps = []
    if preprocessor is not None:
        steps.append(("preprocessor", preprocessor))
    if resampler is not None:
        steps.append(("resampler", resampler))
    steps.append(("classifier", classifier))

    return ImbPipeline(steps=steps)


def list_available_components():
    """Return available resamplers and classifiers in registry."""
    return {
        "resamplers": list(set(RESAMPLER_REGISTRY.keys())),
        "classifiers": list(set(CLASSIFIER_REGISTRY.keys())),
    }
