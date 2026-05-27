class AnalysisAgent:
    def analyse(self, stock_data):
        latest = stock_data["latest"]
        fundamentals = stock_data["fundamentals"]
        prices = stock_data["prices"]

        technical = self.technical_signal(latest)
        fundamental = self.fundamental_signal(fundamentals)
        risk = self.risk_signal(latest, prices, technical["signal"])

        return {"technical": technical, "fundamental": fundamental, "risk": risk}

    def technical_signal(self, latest):
        score = 0
        reasons = []

        if latest["ma20"] > latest["ma50"]:
            score += 1
            reasons.append("MA20 is above MA50, which suggests a positive trend.")
        else:
            score -= 1
            reasons.append("MA20 is below MA50, which suggests a weak trend.")

        if 30 <= latest["rsi14"] <= 70:
            score += 1
            reasons.append("RSI is in a normal range.")
        elif latest["rsi14"] > 70:
            score -= 1
            reasons.append("RSI is above 70, which may indicate overbought conditions.")
        else:
            score -= 1
            reasons.append("RSI is below 30, which may indicate weakness or oversold conditions.")
        
        if score >= 2:
            signal = "Positive"
        elif score <= -2:
            signal = "Negative"
        else:
            signal = "Neutral"
        
        return {"signal": signal, "score": score, "reasons": reasons}

    def fundamental_signal(self, f):
        score = 0
        reasons = []

        if f["pe_ratio"] <= 20:
            score += 1
            reasons.append("P/E ratio is reasonable.")
        elif f["pe_ratio"] > 30:
            score -= 1
            reasons.append("P/E ratio is high.")

        if f["roe"] >= 12:
            score += 1
            reasons.append("ROE is strong.")
        elif f["roe"] < 8:
            score -= 1
            reasons.append("ROE is weak.")

        if f["debt_ratio"] <= 60:
            score += 1
            reasons.append("Debt ratio is manageable.")
        elif f["debt_ratio"] > 85:
            score -= 1
            reasons.append("Debt ratio is high.")

        if f["dividend_yield"] >= 3:
            score += 1
            reasons.append("Dividend yield is attractive.")
        
        if score >= 2:
            signal = "Positive"
        elif score <= -1:
            signal = "Negative"
        else:
            signal = "Neutral"
        
        return {"signal": signal, "score": score, "reasons": reasons}

    def risk_signal(self, latest, prices, technical_signal):
        close = float(latest["close"])
        atr = float(latest["atr14"])
        recent_support = float(prices.tail(20)["low"].min())

        atr_stop = close - (2 * atr)
        stop_loss = max(min(atr_stop, close * 0.95), recent_support * 0.98)
        stop_loss = round(stop_loss, 2)

        volatility = atr / close if close else 0
        
        if volatility > 0.035 and technical_signal == "Negative":
            risk_level = "High"
        elif volatility > 0.02 or technical_signal == "Negative":
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return {
            "current_price": round(close, 2),
            "atr14": round(atr, 2),
            "stop_loss": stop_loss,
            "risk_level": risk_level,
            "explanation": "Stop loss is based on recent volatility using 2 x Average True Range (ATR) and recent support.",
        }
