# -*- coding: utf-8 -*-
"""v39 — 레버리지 없는 지수 ETF 전략 2종 vs 그냥 보유. (레버리지 ETF 는 2026 예탁금 규제로 제외)

━━━ 전략 (값 고정, 문헌 그대로) ━━━
  T  200일선 타이밍: 종가 > SMA200 이면 다음 날 시가부터 보유, 아니면 현금(이자 0%).
  R  코너스 RSI2 (Connors & Alvarez 2009): 종가 > SMA200 이고 RSI(2) < 10 이면 다음 시가 매수,
     보유 중 종가 > SMA5 이면 다음 시가 매도. 원전은 종가 체결이지만 우리 봇은 하루 한 번 시가 실행이라 시가로 둔다.
  대상: SPY, QQQ. 배당 반영(수정주가 비율로 시가도 보정). 비용 편도 0.1%. 지표는 수정 종가로.

━━━ 구간 ━━━  전체 2005~2024, 앞 2005~2014, 뒤 2015~2024 (2025~ 미사용)

━━━ 사전 판정 기준 (결과 보기 전, 2026-11-05 커밋으로 고정) ━━━
  같은 ETF 그냥 보유 대비, **세 구간 모두**에서 (1) Sharpe ≥ 보유 Sharpe 그리고 (2) MDD 가 10%p 이상 얕음
  → '보유보다 나은 후보'(페이퍼 먼저). 그 외 → 기각(지수 그냥 보유가 답).

━━━ 결과 (2026-11-05, 기준 커밋 c976937 이후) — 전부 기각 ━━━
  2005~2024 연수익 / Sharpe / MDD:
    SPY 보유 10.3% / 0.61 / −55.2   T 6.8% / 0.62 / −24.9   R 1.6% / 0.28 / −15.5
    QQQ 보유 14.5% / 0.74 / −53.4   T 9.7% / 0.68 / −27.1   R 2.0% / 0.29 / −14.2
  200일선 타이밍은 낙폭을 절반으로 줄이지만 연 3.5~5%p 덜 번다(현금 이자 0% 가정, 실제론 조금 덜 차이).
  RSI2 는 시가 체결로는 효과 없음(원전은 종가 체결). 수익이 목적이면 지수 보유가 답.

사용: python3 v39_etf_timing.py
"""
import pickle

import numpy as np
import pandas as pd

COST = 0.001
PERIODS = {"전체 2005~24": ("2005-01-01", "2024-12-31"),
           "앞 2005~14": ("2005-01-01", "2014-12-31"),
           "뒤 2015~24": ("2015-01-01", "2024-12-31")}


def rsi(c, n=2):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def positions(c, kind):
    """종가 t 에 정한 다음 날 보유 여부(0/1)."""
    s200 = c.rolling(200).mean()
    if kind == "T":
        return (c > s200).astype(int).where(s200.notna(), 0)
    r2, s5 = rsi(c), c.rolling(5).mean()
    pos, out = 0, []
    for i in range(len(c)):
        if pos == 0 and c.iloc[i] > s200.iloc[i] and r2.iloc[i] < 10:
            pos = 1
        elif pos == 1 and c.iloc[i] > s5.iloc[i]:
            pos = 0
        out.append(pos)
    return pd.Series(out, index=c.index)


def daily_returns(d, pos):
    """시가 체결: 진입일은 시가→종가, 청산일은 전일종가→시가, 보유일은 종가→종가."""
    adj = d["Adj Close"] / d["Close"]
    O, C = d["Open"] * adj, d["Adj Close"]
    prev = pos.shift(1).fillna(0)                   # 오늘 시가에 적용되는 결정(어제 종가)
    prev2 = pos.shift(2).fillna(0)                  # 어제 시가까지의 보유
    r = pd.Series(0.0, index=C.index)
    hold = (prev == 1) & (prev2 == 1)
    enter = (prev == 1) & (prev2 == 0)
    exit_ = (prev == 0) & (prev2 == 1)
    r[hold] = (C / C.shift(1) - 1)[hold]
    r[enter] = (C / O - 1)[enter] - COST
    r[exit_] = (O / C.shift(1) - 1)[exit_] - COST
    return r


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return {"cagr": (eq.iloc[-1] ** (1 / yrs) - 1) * 100,
            "sr": float(r.mean() / r.std() * np.sqrt(252)) if r.std() else 0.0,
            "mdd": float((eq / eq.cummax() - 1).min()) * 100}


def main():
    data = pickle.load(open("cache/v39_etf.pkl", "rb"))
    verdict = {}
    for sym, d in data.items():
        c = d["Adj Close"]
        bh = c.pct_change().fillna(0)
        strat = {"보유": bh,
                 "T 200일선": daily_returns(d, positions(c, "T")),
                 "R RSI2": daily_returns(d, positions(c, "R"))}
        tim = {k: positions(c, k[0]) for k in ("T", "R")}
        print(f"\n[v39] {sym}")
        print(f"   {'':<12}{'구간':<14}{'연수익%':>8}{'Sharpe':>8}{'MDD%':>8}{'보유비중%':>9}")
        res = {}
        for pn, (a, b) in PERIODS.items():
            for k, r in strat.items():
                s = stats(r[a:b])
                res[(k, pn)] = s
                inm = 100.0 if k == "보유" else float(tim[k[0]][a:b].mean() * 100)
                print(f"   {k:<12}{pn:<14}{s['cagr']:>8.1f}{s['sr']:>8.2f}{s['mdd']:>8.1f}{inm:>9.0f}")
        for k in ("T 200일선", "R RSI2"):
            ok = all(res[(k, p)]["sr"] >= res[("보유", p)]["sr"]
                     and res[(k, p)]["mdd"] >= res[("보유", p)]["mdd"] + 10 for p in PERIODS)
            verdict[f"{sym} {k}"] = ok
    print("\n  ── 사전 기준 (세 구간 모두 SR ≥ 보유, MDD 10%p 이상 얕음) ──")
    for k, ok in verdict.items():
        print(f"   {k:<16}{'보유보다 나은 후보' if ok else '기각'}")


if __name__ == "__main__":
    main()
