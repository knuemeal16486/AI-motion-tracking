#!/usr/bin/env python3
"""Can the recorded sound / cup motion predict the die? Compare every model against chance.

  python analyze.py                      # data/ , writes data/report.md
  python analyze.py --data data_synthetic --perm 200
  python analyze.py --power              # how many trials are needed

Tests
  1. Fairness    are result faces uniform? (chi-square)
  2. Start face  does a weak shake keep the face that was up before? (no ML, binomial)
  3. Prediction  cross-validated accuracy for face (chance 1/6) and axis 1-6/2-5/3-4 (chance 1/3),
                 per feature set, with a binomial test and a label-permutation test for the best.
"""
from __future__ import annotations

import argparse
import inspect
import math
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chisquare, norm
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DEFAULT_DATA, FACES, LEVELS, axis_of, is_labelled, list_trials, load_meta, opposite
from features import get_features

warnings.filterwarnings("ignore", category=UserWarning)

FEATURE_SETS = {
    "audio": ("audio_",),
    "imu": ("imu_",),
    "video": ("video_",),
    "audio+imu+video": ("audio_", "imu_", "video_", "meta_"),
    "start face only": ("start_",),
    "all + start face": ("audio_", "imu_", "video_", "meta_", "start_"),
}
# scikit-learn 1.10 renamed C to alpha (= 1 / C); support both.
_REG = {"alpha": 20.0} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 0.05}
MODELS = {
    "logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=3000, **_REG)),
    "forest": make_pipeline(SimpleImputer(strategy="median"),
                            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=0)),
}


def n_needed(p1: float, p0: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Trials to tell accuracy p1 from chance p0 (one-sided, normal approximation)."""
    za, zb = norm.ppf(1 - alpha), norm.ppf(power)
    n = ((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2
    return int(math.ceil(n))


def load_dataset(data: Path, refresh: bool):
    metas, feats = [], []
    for d in list_trials(data):
        meta = load_meta(d)
        if is_labelled(meta):
            metas.append(meta)
            feats.append(get_features(d, refresh))
    names = sorted({k for f in feats for k in f if not k.startswith("_")})
    X = np.array([[f.get(k, np.nan) for k in names] for f in feats], dtype=float)
    return metas, names, X


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


class Report:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, s: str = "") -> None:
        print(s)
        self.lines.append(s)


def evaluate(X, y, model, folds, repeats):
    accs, first = [], None
    for r in range(repeats):
        pred = cross_val_predict(clone(model), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=r))
        accs.append(float((pred == y).mean()))
        if first is None:
            first = pred
    return float(np.mean(accs)), float(np.std(accs)), first


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--perm", type=int, default=100, help="label permutations for the best model (0 = skip)")
    p.add_argument("--refresh", action="store_true", help="recompute cached features")
    p.add_argument("--power", action="store_true", help="only print the sample-size table")
    a = p.parse_args()
    out = Report()

    out("## 필요한 시행 횟수 (유의수준 5% 단측, 검정력 80%)")
    out("| 목표 정확도 | 눈금(우연 16.7%) | 축(우연 33.3%) |")
    out("|---|---|---|")
    for face_acc, axis_acc in [(0.20, 0.38), (0.25, 0.42), (0.33, 0.50)]:
        out(f"| {pct(face_acc)} / {pct(axis_acc)} | {n_needed(face_acc, 1 / 6)} | {n_needed(axis_acc, 1 / 3)} |")
    if a.power:
        return

    data = Path(a.data)
    metas, names, X = load_dataset(data, a.refresh)
    n = len(metas)
    out()
    out(f"# 주사위 컵 분석 — {data}")
    out(f"라벨이 있는 시행: **{n}회**")
    if n < 12:
        out("시행이 너무 적습니다. 최소 60회(눈금별 10회) 이상 모은 뒤 다시 실행하세요.")
        return
    y = np.array([m["result_face"] for m in metas])
    levels = np.array([m.get("level", "medium") for m in metas])
    starts = np.array([m.get("start_face") or 0 for m in metas])
    out("강도별: " + ", ".join(f"{lv} {int((levels == lv).sum())}" for lv in LEVELS))

    # 1. fairness ---------------------------------------------------------------
    counts = [int((y == f).sum()) for f in FACES]
    out()
    out("## 1. 주사위 공정성")
    out("| 눈금 | " + " | ".join(map(str, FACES)) + " |")
    out("|---|" + "---|" * 6)
    out("| 횟수 | " + " | ".join(map(str, counts)) + " |")
    out(f"카이제곱 p = {chisquare(counts).pvalue:.3f} (0.05 미만이면 주사위나 던지는 방식이 치우침)")

    # 2. start face ---------------------------------------------------------------
    out()
    out("## 2. 시작 눈금이 남는가 (ML 없이)")
    out("같은 눈금 우연 기대치 16.7%, 반대 눈금 16.7%")
    out("| 강도 | n | 결과=시작 | p | 결과=반대 | p |")
    out("|---|---|---|---|---|---|")
    for lv in LEVELS + ["전체"]:
        m = (starts > 0) & ((levels == lv) if lv != "전체" else True)
        k = int(m.sum())
        if k == 0:
            continue
        same = int((y[m] == starts[m]).sum())
        opp = int((y[m] == 7 - starts[m]).sum())
        out(f"| {lv} | {k} | {pct(same / k)} | {binomtest(same, k, 1 / 6, 'greater').pvalue:.3g} "
            f"| {pct(opp / k)} | {binomtest(opp, k, 1 / 6).pvalue:.3g} |")

    # 3. prediction -----------------------------------------------------------------
    folds = min(a.folds, min(Counter(y).values()))
    if folds < 2:
        out("\n눈금별 시행이 2회 미만인 눈금이 있어 예측 분석을 건너뜁니다.")
        _save(out, data)
        return
    targets = {"눈금 (6종)": (y, 1 / 6), "축 1-6/2-5/3-4 (3종)": (np.array([axis_of(v) for v in y]), 1 / 3)}
    best = None
    n_tests = 0
    for tname, (yt, chance) in targets.items():
        out()
        out(f"## 3. 예측: {tname} — 우연 {pct(chance)}, {folds}겹 교차검증 × {a.repeats}회")
        out("| 특징 묶음 | 모델 | 특징 수 | 정확도 (±sd) | 이항 p |")
        out("|---|---|---|---|---|")
        has = starts > 0
        if has.any():
            # Baseline without any model: "the face that was up before is still up".
            st = starts if tname.startswith("눈금") else np.array([axis_of(v) if v else 0 for v in starts])
            k = int((st[has] == yt[has]).sum())
            out(f"| 기준선: 시작 눈금 그대로 | - | - | {pct(k / has.sum())} | "
                f"{binomtest(k, int(has.sum()), chance, 'greater').pvalue:.3g} |")
        for sname, prefixes in FEATURE_SETS.items():
            cols = [i for i, k in enumerate(names) if k.startswith(prefixes) and not np.isnan(X[:, i]).all()]
            if not cols:
                continue
            if sname.startswith(("all + start", "start")) and not (starts > 0).any():
                continue
            for mname, model in MODELS.items():
                acc, sd, pred = evaluate(X[:, cols], yt, model, folds, a.repeats)
                k = int((pred == yt).sum())
                pv = binomtest(k, n, chance, "greater").pvalue
                n_tests += 1
                out(f"| {sname} | {mname} | {len(cols)} | {pct(acc)} (±{pct(sd)}) | {pv:.3g} |")
                if "start" not in sname and (best is None or acc - chance > best[0]):
                    best = (acc - chance, tname, yt, chance, sname, mname, cols, pred)

    if best:
        _, tname, yt, chance, sname, mname, cols, pred = best
        out()
        out(f"## 4. 가장 좋은 조합 (시작 눈금 제외): {tname} / {sname} / {mname}")
        out(f"여러 조합을 시험했으므로({n_tests}개) 이항 p는 낙관적입니다. 판단은 아래 순열 검정 p로 하세요.")
        if a.perm:
            score, _, pv = permutation_test_score(
                clone(MODELS[mname]), X[:, cols], yt, cv=StratifiedKFold(folds, shuffle=True, random_state=0),
                n_permutations=a.perm, scoring="accuracy", random_state=0, n_jobs=-1)
            out(f"순열 검정: 정확도 {pct(score)}, p = {pv:.3g} ({a.perm}회 라벨 섞기)")
        out("| 강도 | n | 정확도 | 이항 p |")
        out("|---|---|---|---|")
        for lv in LEVELS:
            m = levels == lv
            if m.sum():
                k = int((pred[m] == yt[m]).sum())
                out(f"| {lv} | {int(m.sum())} | {pct(k / m.sum())} | {binomtest(k, int(m.sum()), chance, 'greater').pvalue:.3g} |")
        labels = sorted(set(yt))
        out()
        out("혼동 행렬 (행 = 실제, 열 = 예측)")
        out("| | " + " | ".join(map(str, labels)) + " |")
        out("|---|" + "---|" * len(labels))
        for t in labels:
            out(f"| **{t}** | " + " | ".join(str(int(((yt == t) & (pred == q)).sum())) for q in labels) + " |")
    _save(out, data)


def _save(out: Report, data: Path) -> None:
    path = data / "report.md"
    path.write_text("\n".join(out.lines) + "\n", encoding="utf-8")
    print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
