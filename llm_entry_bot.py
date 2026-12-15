# -*- coding: utf-8 -*-
"""2R 실험 A: 진입만 LLM, 청산은 규칙봇 기준치 그대로 (판단력 vs 규율 분리).
청산 = rule_engine.RuleBot 과 같은 순서(익절 +3% / 손절 -4% / 72시간 / 추세붕괴 5연속).
진입 = llm_engine.ask_llm(v3 프롬프트 그대로) 의 buy 결정만 사용, sell 결정은 무시.
"""
import config
from rule_engine import analyze
from llm_engine import ask_llm


class LLMEntryBot:
    def __init__(self, paper):
        self.paper = paper
        self.decision_log = []

    def _rule_exit(self, ts, snapshot):
        p = self.paper
        for ticker in list(p.positions.keys()):
            if ticker not in snapshot:
                continue
            pos = p.positions[ticker]
            price = snapshot[ticker]["current_price"]
            profit = price / pos["buy_price"] - 1
            hold_h = (ts - pos["buy_time"]).total_seconds() / 3600
            if profit >= config.TAKE_PROFIT:
                p.sell(ticker, price, ts, "익절"); continue
            if profit <= config.STOP_LOSS:
                p.sell(ticker, price, ts, "손절"); continue
            if hold_h >= config.MAX_HOLD_HOURS:
                if profit > config.MAX_HOLD_MIN_PROFIT:
                    p.sell(ticker, price, ts, "시간만료"); continue
                else:
                    pos["buy_time"] = ts
            if analyze(snapshot[ticker])["trend"] == "하락":
                pos["trend_break"] += 1
                if pos["trend_break"] >= config.TREND_BREAK_LIMIT:
                    p.sell(ticker, price, ts, "추세붕괴"); continue
            else:
                pos["trend_break"] = 0

    def step(self, ts, snapshot):
        p = self.paper
        self._rule_exit(ts, snapshot)
        if p.n_positions() >= config.MAX_POSITION:
            return  # 슬롯이 꽉 차면 LLM 을 부를 필요 없음
        try:
            decisions = ask_llm(p, snapshot, ts)
        except Exception as e:
            print(f"[llm-entry] 호출 실패 {ts}: {e}")
            return
        for d in decisions:
            if not isinstance(d, dict) or d.get("action") != "buy":
                continue
            if p.n_positions() >= config.MAX_POSITION:
                break
            t = d.get("ticker")
            if t not in snapshot or p.has(t):
                continue
            p.buy(t, snapshot[t]["current_price"], ts,
                  reason="LLM매수:" + str(d.get("reason", ""))[:40])
        self.decision_log.append({"ts": str(ts), "decisions": decisions})
