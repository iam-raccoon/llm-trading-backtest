# -*- coding: utf-8 -*-
"""v38 — 실적 발표 회피 규칙. 실거래 NOW: 실적 6일 전 매수 → 발표 다음 날 하루 −26.9% → −31% 청산.

━━━ 실적일 ━━━
8-K 실적 항목(Item 2.02)의 접수 시각 → '첫 거래 가능 시가' 기준으로 알게 되는 시점(판단일)을 정한다(v34 와 같음).
판단일 i 에 아는 마지막 실적일 E 로 다음 실적을 E + 91일로 예측한다(실측 간격 중앙값 91일, 80~100일 71~75%).
  A: v35 공시 목록(2015-06~2021-05, 전 공시) / B: v34 공시(2021-06~2024-12, 전 공시)

━━━ 규칙 (값 고정) ━━━
  E1 실적 전 매수 회피: 판단일 날짜가 [예측일 − 21일, 예측일 + 14일] 안이면 신규 매수 안 함
     (실제 실적이 나와 마지막 실적일이 갱신되면 예측일이 91일 뒤로 넘어가 자동 해제)
  E2 실적 전 청산: 보유 종목의 판단일 날짜가 [예측일 − 3일, 예측일 + 14일] 안이면 다음 시가 매도
  E3 E1 + E2
  우리 봇(분기 재선택 WF, 슬롯 10, 비용 0.20%)에 덧붙이고, 학습 창 선택에도 같은 규칙을 적용한다.

━━━ 구간 ━━━  A 2016-05~2021-03 / B 2022-09~2024-12. 봉인 구간 미사용.

━━━ 사전 판정 기준 (결과 보기 전, 2026-11-05 커밋으로 고정) ━━━
  A·B 둘 다 Sharpe ≥ 우리 봇 + 0.20, MDD 5%p 이내 → '실전 후보'(사용자 승인 후 반영). 그 외 기각.

━━━ 결과 (2026-11-05) — 전부 기각 ━━━
            A 2016~2021: SR / 누적 / MDD        B 2022~2024: SR / 누적 / MDD
  우리 봇   0.62 / +70.0 / −49.5                1.43 / +99.7 / −15.1
  E1        0.49 / +48.0 / −45.5                0.85 / +44.7 / −17.9   ← 두 구간 모두 악화
  E2        0.82 / +119.1 / −33.2               1.17 / +84.9 / −19.7
  E3        0.46 / +42.1 / −43.8                0.80 / +39.8 / −17.5
실적 발표는 큰 폭락(NOW)도 만들지만 돌파 추세의 큰 상승도 만든다. 실적 전 매수를 피하면 승자를 더 많이 놓친다.

사용: python3 v38_earnings.py
"""
import itertools
import json

import numpy as np
import pandas as pd

import v28_walkforward as v28
import v34_8k_tone as v34
import v35_8k_replicate as v35
from v26_us_holdout import build as build_b

MARGIN, MDD_TOL = 0.20, 5.0
SRC = {"A": "/home/user/llm-trading-backtest/cache/v35_8k/meta.jsonl",
       "B": "/home/user/llm-trading-backtest/cache/v34_8k/scores.jsonl"}


def earnings_masks(ind, path):
    idx, codes = ind["cl"].index, ind["codes"]
    ev = pd.DataFrame(json.loads(l) for l in open(path))
    ev = ev[ev["items"].fillna("").str.contains("2.02") & ev["ticker"].isin(codes)].copy()
    acc = pd.to_datetime(ev["accepted"], utc=True, errors="coerce")
    acc = acc.fillna(pd.to_datetime(ev["date"]).dt.tz_localize("UTC") + pd.Timedelta(hours=21))
    et = acc.dt.tz_convert("America/New_York")
    day = et.dt.tz_localize(None).dt.normalize()
    before = (et.dt.hour * 60 + et.dt.minute) < 9 * 60 + 30
    p = np.where(before.values, idx.searchsorted(day.values, side="left"),
                 idx.searchsorted(day.values, side="right"))
    ev["dec"] = p - 1
    ev["eday"] = day.values
    ev = ev[(ev["dec"] >= 0) & (ev["dec"] < len(idx))]
    T, N = len(idx), len(codes)
    last = np.full((T, N), np.datetime64("NaT"), dtype="datetime64[D]")
    col = {c: k for k, c in enumerate(codes)}
    for tk, g in ev.sort_values("dec").groupby("ticker"):
        j = col[tk]
        cur = np.datetime64("NaT")
        k = 0
        rows = list(zip(g["dec"].values, g["eday"].values.astype("datetime64[D]")))
        for i in range(T):
            while k < len(rows) and rows[k][0] <= i:
                cur = rows[k][1]
                k += 1
            last[i, j] = cur
    pred = last + np.timedelta64(91, "D")
    today = idx.values.astype("datetime64[D]")[:, None]
    has = ~np.isnat(last)
    lo1, hi = pred - np.timedelta64(21, "D"), pred + np.timedelta64(14, "D")
    e1 = has & (today >= lo1) & (today <= hi)
    e2 = has & (today >= pred - np.timedelta64(3, "D")) & (today <= hi)
    return e1, e2, ev


def main():
    v28.COST = 0.20
    combos = [dict(zip(v28.GRID, v)) for v in itertools.product(*v28.GRID.values())]
    wins = {"A": (v35.build(), v35.START, v35.END), "B": (build_b(), "2021-09-01", "2024-12-31")}
    res = {}
    for w, (ind, st, en) in wins.items():
        v28.WF_START, v28.WF_END = st, en
        idx = ind["cl"].index
        e1, e2, ev = earnings_masks(ind, SRC[w])
        i0 = idx.searchsorted(pd.Timestamp(st)) + v28.TRAIN
        print(f"\n[v38] {w} 구간: 실적 공시 {len(ev)}건, 매수 회피 창 비율 {e1[i0:].mean() * 100:.0f}% (종목-일)")
        res[w] = {"우리 봇": v34.walkforward(ind, combos, idx),
                  "E1 매수 회피": v34.walkforward(ind, combos, idx, veto=e1),
                  "E2 실적 전 청산": v34.walkforward(ind, combos, idx, force=e2),
                  "E3 둘 다": v34.walkforward(ind, combos, idx, veto=e1, force=e2)}
        print(f"   {'':<14}{'누적%':>8}{'Sharpe':>8}{'MDD%':>8}{'거래':>6}")
        for k, s in res[w].items():
            print(f"   {k:<14}{s['tot']:>8.1f}{s['sr']:>8.2f}{s['mdd']:>8.1f}{s['n']:>6}")
    print("\n  ── 사전 기준 (A·B 둘 다 SR +0.20 이상, MDD 5%p 이내) ──")
    for k in ("E1 매수 회피", "E2 실적 전 청산", "E3 둘 다"):
        ok = all(res[w][k]["sr"] >= res[w]["우리 봇"]["sr"] + MARGIN
                 and res[w][k]["mdd"] >= res[w]["우리 봇"]["mdd"] - MDD_TOL for w in res)
        det = " / ".join(f"{w} {res[w][k]['sr']:.2f}({res[w][k]['mdd']:.0f}%) vs {res[w]['우리 봇']['sr']:.2f}"
                         f"({res[w]['우리 봇']['mdd']:.0f}%)" for w in res)
        print(f"   {k:<14}{'실전 후보' if ok else '기각':<8}{det}")


if __name__ == "__main__":
    main()
