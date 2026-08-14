"""
Paper trading engine.

Applies the SAME cost model as the backtester — if paper results look better
than backtest results, the cost model is wrong, not the strategy.

Every state change is appended to an immutable audit log.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ..config.settings import InstrumentSpec, MarketType
from ..risk.engine import net_exposure


@dataclass
class PaperPosition:
    id: str
    symbol: str
    direction: str
    size: float
    entry_price: float
    stop: float
    tp1: Optional[float]
    tp2: Optional[float]
    opened_at: datetime
    risk_amount: float
    costs: float = 0.0
    signal_id: Optional[str] = None

    def unrealized(self, price: float, spec: InstrumentSpec) -> float:
        mult = self.size if spec.market == MarketType.CRYPTO else self.size * spec.contract_size
        sign = 1 if self.direction == "long" else -1
        return (price - self.entry_price) * sign * mult - self.costs


@dataclass
class AuditEntry:
    ts: datetime
    action: str
    detail: Dict


class PaperBroker:
    def __init__(self, starting_balance: float = 10_000.0, currency: str = "USD"):
        self.starting_balance = starting_balance
        self.balance = starting_balance
        self.peak_equity = starting_balance
        self.positions: Dict[str, PaperPosition] = {}
        self.closed: List[Dict] = []
        self.audit: List[AuditEntry] = []
        self.currency = currency

    # ------------------------------------------------------------------ audit
    def _log(self, action: str, **detail):
        self.audit.append(AuditEntry(datetime.now(timezone.utc), action, detail))

    # ------------------------------------------------------------------ state
    def equity(self, prices: Dict[str, float], specs: Dict[str, InstrumentSpec]) -> float:
        eq = self.balance
        for p in self.positions.values():
            px = prices.get(p.symbol)
            if px is not None:
                eq += p.unrealized(px, specs[p.symbol])
        self.peak_equity = max(self.peak_equity, eq)
        return eq

    def exposure(self) -> Dict[str, float]:
        return net_exposure([{"symbol": p.symbol, "direction": p.direction,
                              "risk_amount": p.risk_amount} for p in self.positions.values()])

    # ------------------------------------------------------------------ orders
    def open(self, spec: InstrumentSpec, direction: str, size: float, price: float,
             stop: float, tp1: float, tp2: float, risk_amount: float,
             signal_id: Optional[str] = None) -> PaperPosition:
        half_spread = spec.typical_spread_points * spec.tick_size / 2
        slip = spec.slippage_points * spec.tick_size
        fill = price + (half_spread + slip) if direction == "long" else price - (half_spread + slip)
        mult = size if spec.market == MarketType.CRYPTO else size * spec.contract_size
        cost = (half_spread + slip) * mult
        cost += (fill * size * spec.taker_fee_bps / 10_000) if spec.market == MarketType.CRYPTO \
            else size * spec.commission_per_lot

        pos = PaperPosition(id=str(uuid.uuid4())[:8], symbol=spec.symbol, direction=direction,
                            size=size, entry_price=fill, stop=stop, tp1=tp1, tp2=tp2,
                            opened_at=datetime.now(timezone.utc), risk_amount=risk_amount,
                            costs=cost, signal_id=signal_id)
        self.positions[pos.id] = pos
        self._log("OPEN", id=pos.id, symbol=spec.symbol, direction=direction, size=size,
                  requested_price=price, fill=fill, cost=cost, stop=stop, signal_id=signal_id)
        return pos

    def close(self, pos_id: str, price: float, spec: InstrumentSpec, reason: str = "manual") -> Dict:
        pos = self.positions.pop(pos_id)
        half_spread = spec.typical_spread_points * spec.tick_size / 2
        slip = spec.slippage_points * spec.tick_size
        fill = price - (half_spread + slip) if pos.direction == "long" else price + (half_spread + slip)
        mult = pos.size if spec.market == MarketType.CRYPTO else pos.size * spec.contract_size
        exit_cost = (half_spread + slip) * mult
        exit_cost += (fill * pos.size * spec.taker_fee_bps / 10_000) if spec.market == MarketType.CRYPTO \
            else pos.size * spec.commission_per_lot
        sign = 1 if pos.direction == "long" else -1
        gross = (fill - pos.entry_price) * sign * mult
        net = gross - pos.costs - exit_cost
        self.balance += net
        rec = {"id": pos.id, "symbol": pos.symbol, "direction": pos.direction, "size": pos.size,
               "entry": pos.entry_price, "exit": fill, "gross_pnl": round(gross, 2),
               "costs": round(pos.costs + exit_cost, 2), "net_pnl": round(net, 2),
               "r_multiple": round(net / pos.risk_amount, 3) if pos.risk_amount else 0.0,
               "reason": reason, "opened_at": pos.opened_at.isoformat(),
               "closed_at": datetime.now(timezone.utc).isoformat()}
        self.closed.append(rec)
        self._log("CLOSE", **rec)
        return rec

    def check_exits(self, prices: Dict[str, float], specs: Dict[str, InstrumentSpec]) -> List[Dict]:
        """Stops are checked first — the same pessimistic assumption the backtester uses."""
        out = []
        for pid, p in list(self.positions.items()):
            px = prices.get(p.symbol)
            if px is None:
                continue
            hit_stop = px <= p.stop if p.direction == "long" else px >= p.stop
            hit_tp = (p.tp2 is not None) and (px >= p.tp2 if p.direction == "long" else px <= p.tp2)
            if hit_stop:
                out.append(self.close(pid, p.stop, specs[p.symbol], "stop_loss"))
            elif hit_tp:
                out.append(self.close(pid, p.tp2, specs[p.symbol], "take_profit"))
        return out

    def report(self) -> Dict:
        pnls = [c["net_pnl"] for c in self.closed]
        wins = [p for p in pnls if p > 0]
        return {
            "starting_balance": self.starting_balance,
            "balance": round(self.balance, 2),
            "closed_trades": len(self.closed),
            "open_positions": len(self.positions),
            "total_pnl": round(self.balance - self.starting_balance, 2),
            "win_rate_pct": round(len(wins) / len(pnls) * 100, 2) if pnls else None,
            "total_costs": round(sum(c["costs"] for c in self.closed), 2),
            "audit_entries": len(self.audit),
            "note": "Paper results exclude real fill risk, requotes and liquidity gaps. "
                    "They are a process check, not proof of profitability.",
        }
